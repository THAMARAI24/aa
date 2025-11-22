# face_recog.py  (DROP-IN replace)
import os
import time
import cv2
import numpy as np
import json
import requests
import threading
import queue
import shutil
from datetime import datetime
from dotenv import load_dotenv
from deepface import DeepFace
import pyttsx3

# ---------------------------
# SETTINGS
# ---------------------------
FACE_DB = "face_db"
UNKNOWN_BATCH_DIR = "unknown_batches"
os.makedirs(UNKNOWN_BATCH_DIR, exist_ok=True)

MODEL_NAME = "VGG-Face"           # keep same as your DB
DETECTOR_BACKEND = "opencv"
FACE_WIDTH_THRESHOLD = 140        # px for ~50 cm
HOLD_SECONDS = 3                  # must hold this long
CAPTURE_COUNT = 5                 # # images to capture for unknown
CAPTURE_INTERVAL = 0.35           # s between captures (small movement gives angle variety)
EMBEDDING_DISTANCE_THRESHOLD = 0.55

# ---------------------------
# TELEGRAM (.env)
# ---------------------------
load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")
CHAT_ID = os.getenv("CHAT_ID")
USE_TELEGRAM = bool(BOT_TOKEN and CHAT_ID)
TG_BASE = f"https://api.telegram.org/bot{BOT_TOKEN}" if BOT_TOKEN else None

# ---------------------------
# TTS: non-blocking worker using queue
# ---------------------------
tts_queue = queue.Queue()

def tts_worker(q: queue.Queue):
    engine = pyttsx3.init()
    engine.setProperty("rate", 130)
    engine.setProperty("volume", 0.95)
    voices = engine.getProperty("voices")
    if len(voices) > 1:
        engine.setProperty("voice", voices[1].id)
    while True:
        text = q.get()
        if text is None:
            break
        try:
            engine.say(text)
            engine.runAndWait()
            # small pause between repeated utterances (repeat once)
            time.sleep(1.2)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("[TTS] error:", e)
        q.task_done()

# start tts thread
_tts_thread = threading.Thread(target=tts_worker, args=(tts_queue,), daemon=True)
_tts_thread.start()

def speak(text):
    """Queue text for background TTS (non-blocking)."""
    try:
        tts_queue.put_nowait(text)
    except queue.Full:
        print("[TTS] queue full, skipping.")

# ---------------------------
# Utility: send telegram album robustly
# ---------------------------
def send_unknown_batch(folder_path):
    """Send all images inside folder_path as a media group to Telegram."""
    if not USE_TELEGRAM:
        print("[TG] Telegram not configured, skipping send.")
        return False

    folder_path = os.path.abspath(folder_path)
    images = sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    if not images:
        print("[TG] No images found to send.")
        return False

    url = f"{TG_BASE}/sendMediaGroup"

    # Build media array and file mapping
    media = []
    files = {}
    file_keys = []
    for idx, img_path in enumerate(images):
        key = f"photo{idx}"
        # Telegram expects 'attach://filekey' and files keyed in multipart by that name
        media.append({"type": "photo", "media": f"attach://{key}"})
        files[key] = open(img_path, "rb")
        file_keys.append(key)

    payload = {
        "chat_id": CHAT_ID,
        "media": json.dumps(media)  # must be JSON string
    }

    try:
        resp = requests.post(url, data=payload, files=files, timeout=30)
        text = resp.text
        print("[TG] sendMediaGroup response:", text)
        success = resp.status_code == 200
    except Exception as e:
        print("[TG] sendMediaGroup error:", e)
        success = False
    finally:
        # close file handles
        for f in files.values():
            try:
                f.close()
            except:
                pass
    return success

def send_caption(text):
    if not USE_TELEGRAM:
        print("[TG] caption (skipped):", text)
        return False
    try:
        url = f"{TG_BASE}/sendMessage"
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=15)
        print("[TG] sendMessage status", r.status_code)
        return r.status_code == 200
    except Exception as e:
        print("[TG] sendMessage error:", e)
        return False

# ---------------------------
# Load known embeddings once
# ---------------------------
known_embeddings = []  # list of (label, embedding)

def load_known_embeddings():
    known_embeddings.clear()
    print("[INFO] Loading embeddings from face_db...")
    count = 0
    people = sorted([d for d in os.listdir(FACE_DB) if os.path.isdir(os.path.join(FACE_DB, d))])
    for person in people:
        person_folder = os.path.join(FACE_DB, person)
        for fname in sorted(os.listdir(person_folder)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(person_folder, fname)
            try:
                rep = DeepFace.represent(img_path=path, model_name=MODEL_NAME,
                                         detector_backend=DETECTOR_BACKEND, enforce_detection=False)
                # handle different rep return shapes
                if isinstance(rep, list) and len(rep)>0 and isinstance(rep[0], dict) and "embedding" in rep[0]:
                    emb = np.array(rep[0]["embedding"])
                elif isinstance(rep, dict) and "embedding" in rep:
                    emb = np.array(rep["embedding"])
                else:
                    emb = np.array(rep)
                known_embeddings.append((person, emb))
                count += 1
            except Exception as e:
                print("[WARN] embed fail:", path, e)
    print(f"[INFO] Loaded embeddings for {len(set([n for n,_ in known_embeddings]))} people, total images: {count}")

def add_embeddings_for_folder(person_label, folder_path):
    added = 0
    for fname in sorted(os.listdir(folder_path)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        path = os.path.join(folder_path, fname)
        try:
            rep = DeepFace.represent(img_path=path, model_name=MODEL_NAME,
                                     detector_backend=DETECTOR_BACKEND, enforce_detection=False)
            if isinstance(rep, list) and len(rep)>0 and isinstance(rep[0], dict) and "embedding" in rep[0]:
                emb = np.array(rep[0]["embedding"])
            elif isinstance(rep, dict) and "embedding" in rep:
                emb = np.array(rep["embedding"])
            else:
                emb = np.array(rep)
            known_embeddings.append((person_label, emb))
            added += 1
        except Exception as e:
            print("[WARN] add embedding failed:", path, e)
    print(f"[INFO] Added {added} embeddings for {person_label}")
    return added

# ---------------------------
# Matching (cosine-distance)
# ---------------------------
def find_best_match(embedding):
    best_name = None
    best_dist = None
    for name, emb in known_embeddings:
        try:
            a = embedding / np.linalg.norm(embedding)
            b = emb / np.linalg.norm(emb)
            cosine = 1.0 - np.dot(a, b)
        except Exception:
            cosine = np.linalg.norm(embedding - emb)
        if best_dist is None or cosine < best_dist:
            best_dist = cosine
            best_name = name
    return best_name, best_dist

# ---------------------------
# Camera main loop
# ---------------------------
def camera_loop():
    load_known_embeddings()
    print("[INFO] Opening camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open camera.")
        return

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    state_identity = None       # string: name or "Unknown"
    state_start = None
    state_alerted = False       # whether we already acted for this stable identity

    unknown_batch = None        # folder path for the current unknown capture
    unknown_count = 0

    print("[INFO] Ready — come within ~50cm and hold for 3s.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))

            if len(faces) == 0:
                # reset
                state_identity = None
                state_start = None
                state_alerted = False
                unknown_batch = None
                unknown_count = 0
            else:
                faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
                (x,y,w,h) = faces[0]
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

                is_close = (w >= FACE_WIDTH_THRESHOLD)
                if is_close:
                    cv2.putText(frame, "Close", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                else:
                    cv2.putText(frame, "Too far", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,165,255), 2)

                if is_close:
                    # crop with padding
                    pad = int(0.25*w)
                    x1 = max(0, x-pad); y1 = max(0, y-pad)
                    x2 = min(frame.shape[1], x+w+pad); y2 = min(frame.shape[0], y+h+pad)
                    face_img = frame[y1:y2, x1:x2]

                    # get embedding (DeepFace)
                    embedding = None
                    try:
                        rep = DeepFace.represent(img_path=face_img, model_name=MODEL_NAME,
                                                 detector_backend=DETECTOR_BACKEND, enforce_detection=False)
                        if isinstance(rep, list) and len(rep)>0 and isinstance(rep[0], dict) and "embedding" in rep[0]:
                            embedding = np.array(rep[0]["embedding"])
                        elif isinstance(rep, dict) and "embedding" in rep:
                            embedding = np.array(rep["embedding"])
                        else:
                            embedding = np.array(rep)
                    except Exception as e:
                        # representation failed — continue (we'll treat as unknown)
                        print("[WARN] represent failed:", e)
                        embedding = None

                    if embedding is not None and known_embeddings:
                        best_name, best_dist = find_best_match(embedding)
                        if best_dist is not None and best_dist <= EMBEDDING_DISTANCE_THRESHOLD:
                            detected_name = best_name
                        else:
                            detected_name = "Unknown"
                    else:
                        detected_name = "Unknown"

                    # stable detection logic
                    if state_identity != detected_name:
                        state_identity = detected_name
                        state_start = time.time()
                        state_alerted = False
                        # reset unknown capture if identity changed
                        unknown_batch = None
                        unknown_count = 0
                    else:
                        elapsed = time.time() - (state_start if state_start else 0)
                        # only act after hold seconds AND not already acted
                        if elapsed >= HOLD_SECONDS and not state_alerted:
                            # Known person path
                            if detected_name != "Unknown":
                                # speak calming phrase for known person
                                speak(f"This is your Amma.")
                                print("[ACTION] Recognized:", detected_name)
                            # Unknown person path
                            else:
                                # calming phrase for unknown
                                speak("Someone unfamiliar is near you. I will let your caregiver know.")
                                print("[ACTION] Unknown detected — start capture")

                                # create a new batch folder for this unknown if not already created
                                if unknown_batch is None:
                                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                                    unknown_batch = os.path.join(UNKNOWN_BATCH_DIR, f"visitor_{ts}")
                                    os.makedirs(unknown_batch, exist_ok=True)
                                    unknown_count = 0
                                    print("[INFO] created unknown batch:", unknown_batch)

                            state_alerted = True

                    # After alert, capture CAPTURE_COUNT frames for unknown
                    if state_alerted and state_identity == "Unknown" and unknown_batch is not None:
                        if unknown_count < CAPTURE_COUNT:
                            # capture current frame (face-centered)
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                            fname = f"{timestamp}.jpg"
                            fpath = os.path.join(unknown_batch, fname)
                            # save face crop for clarity (faster to send and smaller)
                            cv2.imwrite(fpath, face_img)
                            unknown_count += 1
                            print(f"[CAPTURE] {unknown_count}/{CAPTURE_COUNT} saved -> {fpath}")
                            time.sleep(CAPTURE_INTERVAL)  # allow slight movement between captures
                        # when done capturing, send batch once
                        if unknown_count >= CAPTURE_COUNT:
                            # send album to telegram
                            caption = (f"Unknown detected near patient.\n"
                                       f"batch_id: {os.path.basename(unknown_batch)}\n"
                                       f"To save: reply in bot chat with:\n"
                                       f"/save {os.path.basename(unknown_batch)} Name Relation\n\n"
                                       f"Or: /save Name Relation (uses latest batch)")
                            # try sending caption first then album
                            send_caption(caption)
                            ok = send_unknown_batch(unknown_batch)
                            if ok:
                                print("[TG] Unknown batch sent.")
                            else:
                                print("[TG] Failed to send batch.")
                            # optionally keep batch for manual review (do not delete)
                            unknown_count = CAPTURE_COUNT + 1  # avoid re-sending

                else:
                    # too far - reset stable state
                    state_identity = None
                    state_start = None
                    state_alerted = False
                    unknown_batch = None
                    unknown_count = 0

            # show frame (optional)
            cv2.imshow("Memory Pendant - DeepFace", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        # stop tts thread gracefully
        try:
            tts_queue.put_nowait(None)
        except:
            pass

if __name__ == "__main__":
    camera_loop()