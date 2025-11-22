import os
import shutil
import time
import requests
from dotenv import load_dotenv

load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")
CHAT_ID = os.getenv("CHAT_ID")

FACE_DB = "face_db"
UNKNOWN_DIR = "unknown_batches"

API_URL = f"https://api.telegram.org/bot{BOT_TOKEN}"

def get_updates(offset=None):
    url = API_URL + "/getUpdates"
    params = {"timeout": 30, "offset": offset}
    r = requests.get(url, params=params, timeout=40)
    return r.json()

def send_message(text):
    url = API_URL + "/sendMessage"
    requests.post(url, data={"chat_id": CHAT_ID, "text": text})

def save_person(batch_id, name, relation):
    batch_path = os.path.join(UNKNOWN_DIR, batch_id)
    if not os.path.isdir(batch_path):
        return False, "Batch folder not found."

    person_folder = os.path.join(FACE_DB, name)
    os.makedirs(person_folder, exist_ok=True)

    # Copy all images
    for img in os.listdir(batch_path):
        src = os.path.join(batch_path, img)
        dst = os.path.join(person_folder, f"{name}_{img}")
        shutil.copy(src, dst)

    return True, f"Saved {name} ({relation}) with {len(os.listdir(batch_path))} images."

def main():
    print("[TELEGRAM] Handler started. Listening for /save commands...")
    last_update = None

    while True:
        data = get_updates(last_update)
        if "result" in data:
            for update in data["result"]:
                last_update = update["update_id"] + 1

                if "message" not in update:
                    continue

                msg = update["message"]
                text = msg.get("text", "")

                if not text.startswith("/save"):
                    continue

                parts = text.split()

                if len(parts) == 4:
                    # /save batchID Name Relation
                    _, batch_id, name, relation = parts
                elif len(parts) == 3:
                    # /save Name Relation (use latest batch)
                    _, name, relation = parts
                    # find last unknown batch
                    batches = sorted(os.listdir(UNKNOWN_DIR))
                    batch_id = batches[-1]
                else:
                    send_message("❌ Wrong format. Use:\n/save batchID Name Relation")
                    continue

                success, msg = save_person(batch_id, name, relation)
                send_message("✅ " + msg if success else "❌ " + msg)

        time.sleep(1)

if __name__ == "__main__":
    main()