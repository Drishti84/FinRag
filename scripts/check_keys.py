"""Day 1 sanity check: are the API keys valid, and which models can we use?

Run:  python scripts/check_keys.py
"""
import os

import requests
from dotenv import load_dotenv

load_dotenv()  # reads .env into os.environ


def check_groq() -> None:
    r = requests.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
        timeout=30,
    )
    print(f"Groq: HTTP {r.status_code}")
    if r.ok:
        ids = sorted(m["id"] for m in r.json()["data"])
        print("  chat models:", [m for m in ids if "whisper" not in m and "tts" not in m])


def check_gemini() -> None:
    r = requests.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        params={"key": os.environ["GOOGLE_API_KEY"]},
        timeout=30,
    )
    print(f"Gemini: HTTP {r.status_code}")
    if r.ok:
        ids = [m["name"].removeprefix("models/") for m in r.json()["models"]
               if "generateContent" in m.get("supportedGenerationMethods", [])]
        print("  text models:", [m for m in ids if "flash" in m])
    else:
        print("  ", r.text[:300])


def check_hf() -> None:
    r = requests.get(
        "https://huggingface.co/api/whoami-v2",
        headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"},
        timeout=30,
    )
    print(f"Hugging Face: HTTP {r.status_code}")
    if r.ok:
        role = r.json().get("auth", {}).get("accessToken", {}).get("role")
        print("  token role:", role)


if __name__ == "__main__":
    check_groq()
    check_gemini()
    check_hf()
