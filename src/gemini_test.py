import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# Find the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env from project folder
env_path = BASE_DIR / ".env"
load_dotenv(env_path)

# Read API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("ERROR: GEMINI_API_KEY not found")
    print("Looking for .env at:")
    print(env_path)
    exit()

print("API key loaded successfully!")

# Create Gemini client
client = genai.Client(api_key=api_key)

# Test Gemini
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain in one sentence what a movie recommendation system is."
)

print("\n========== GEMINI RESPONSE ==========")
print(response.text)