import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY")
MODEL_NAME = "gemini-3.5-flash-lite"


def require_keys():
    missing = [name for name, val in {
        "GOOGLE_API_KEY": GOOGLE_API_KEY,
        "ADZUNA_APP_ID": ADZUNA_APP_ID,
        "ADZUNA_APP_KEY": ADZUNA_APP_KEY,
    }.items() if not val]
    if missing:
        raise RuntimeError(f"Missing in .env: {', '.join(missing)}. Copy .env.example to .env and fill them in.")