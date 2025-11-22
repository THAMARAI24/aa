import requests
import time
from geopy.geocoders import Nominatim
from datetime import datetime
from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()

# Telegram keys
BOT_TOKEN = os.getenv("BOT_TOKEN")
CHAT_ID = os.getenv("CHAT_ID")

# -----------------------------
# Function: Send message to Telegram
# -----------------------------
def send_to_telegram(msg):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    data = {"chat_id": CHAT_ID, "text": msg}
    requests.post(url, data=data)

# -----------------------------
# Step 1: Get Latitude/Longitude ( fast )
# -----------------------------
def get_fast_location():
    try:
        res = requests.get("http://ip-api.com/json/").json()
        return res["lat"], res["lon"]
    except:
        return None, None

# -----------------------------
# Step 2: Convert Coordinates -> Full Address ( accurate )
# -----------------------------
geolocator = Nominatim(user_agent="memory_pendant")

def get_address(lat, lon):
    try:
        location = geolocator.reverse(f"{lat}, {lon}", language="en")
        return location.address
    except:
        return "Address not found"

# -----------------------------
# LIVE TRACKING LOOP
# -----------------------------
print("[INFO] GPS Tracking Started...")

last_location = None

while True:

    lat, lon = get_fast_location()

    if lat is None:
        print("[ERROR] Cannot get location!")
        time.sleep(10)
        continue

    # Get actual street/area/city name
    address = get_address(lat, lon)

    if address != last_location:
        # NEW location detected – send to Telegram
        msg = f"📍 Patient Location Updated!\n\n{address}\n\n⏱ {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}"
        send_to_telegram(msg)

        print("Sent:", address)
        last_location = address

    else:
        print("No movement detected.")

    time.sleep(30)  # check every 30 seconds
