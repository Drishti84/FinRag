"""Single place for every tunable setting and path.

Changing a model or chunk size should mean editing this file only.
"""
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# --- paths ---------------------------------------------------------------
DATA_DIR = ROOT / "data"
RAW_PDF_DIR = DATA_DIR / "raw"            # downloaded PDFs (git-ignored)
QUESTIONS_DIR = DATA_DIR / "questions"    # dev/test question files (committed)
INDEX_DIR = DATA_DIR / "index"            # Chroma vector store (git-ignored)
RESULTS_DIR = ROOT / "results"

# --- dataset -------------------------------------------------------------
FINANCEBENCH_HF_ID = "PatronusAI/financebench"
PDF_URL_TEMPLATE = "https://github.com/patronus-ai/financebench/raw/main/pdfs/{doc_name}.pdf"
MIN_QUESTIONS_PER_DOC = 2   # keep only docs with at least this many questions
DEV_SIZE = 20               # questions we may look at while tuning
SEED = 42

# --- models (checked available on free tiers, 2026-12-16) ----------------
GENERATOR_MODEL = "openai/gpt-oss-120b"     # Groq
JUDGE_MODEL = "gemini-3.5-flash"            # Google AI Studio
JUDGE_FALLBACK_MODEL = "gemini-3.5-flash-lite"
