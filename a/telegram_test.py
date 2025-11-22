import os
import requests
from dotenv import load_dotenv

load_dotenv()

BOT = os.getenv("BOT_TOKEN")
CHAT = os.getenv("CHAT_ID")

url = f"https://api.telegram.org/bot{BOT}/sendMessage"
data = {"chat_id": CHAT, "text": "Test message from memory pendant!"}

res = requests.post(url, data=data)
print(res.text)
