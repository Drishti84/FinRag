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
PARSED_DIR = DATA_DIR / "processed"       # cached markdown per page (git-ignored)
QUESTIONS_DIR = DATA_DIR / "questions"    # dev/test question files (committed)
INDEX_DIR = DATA_DIR / "index"            # Chroma vector store (git-ignored)
RESULTS_DIR = ROOT / "results"

# --- dataset -------------------------------------------------------------
FINANCEBENCH_HF_ID = "PatronusAI/financebench"
PDF_URL_TEMPLATE = "https://github.com/patronus-ai/financebench/raw/main/pdfs/{doc_name}.pdf"
MIN_QUESTIONS_PER_DOC = 2   # keep only docs with at least this many questions
DEV_SIZE = 20               # questions we may look at while tuning
SEED = 42

# --- parsing -------------------------------------------------------------
# "markdown": pymupdf4llm, keeps table rows intact (~0.7 s/page, cached once)
# "plain":    PyMuPDF get_text(), fast but tables lose their structure
PARSER = "markdown"

# --- chunking ------------------------------------------------------------
# Measured in the embedding model's own tokens. bge-small reads at most 512
# tokens including 2 special tokens ([CLS], [SEP]); anything longer is
# silently cut off, so chunks must stay under 510.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 64
MIN_CHUNK_CHARS = 50   # drop fragments like a lone "Table of Contents" line

# --- vector store ----------------------------------------------------------
COLLECTION = "finrag_v3"   # default index: v2 chunks + contextual headers (results/*_d15_*)

# Retrieval. Chosen on the dev set (results/*_dev_d9_*): dense + a company/year
# filter extracted from the question scored hit@5 55%, vs 45% unfiltered.
# Hybrid (BM25 + dense, RRF) scored lower in every variant (35-45%): question
# wording ("capital expenditure") differs from filing wording ("purchases of
# property, plant and equipment"), so keyword search was too weak to help.
RETRIEVAL_MODE = "dense"
AUTO_FILTER = True
# Rerank the top RERANK_CANDIDATES with a cross-encoder (0 = off). Dev: hit@3
# 40% -> 60%, MRR 32.7 -> 46.2 (results/*_dev_d10_rr30mini_dense_auto).
# Full-page context (--pages) was tried and not adopted: same correct count,
# 45% slower, and extra text pulled in distractor numbers.
RERANK_CANDIDATES = 30
# Also search with an LLM rewrite of the question in filing vocabulary
# (multi-query + RRF). Test hit@5: 33.3% -> 38.5% alone, 50.0% with headers.
QUERY_REWRITE = True

# Chunking experiments. Each lives in its own Chroma collection so runs can
# be compared side by side with evals.run_eval --collection <name>.
INDEX_VARIANTS = {
    "finrag":    {"chunk_size": 500, "chunk_overlap": 64, "merge_under": 0},    # baseline
    "finrag_v2": {"chunk_size": 400, "chunk_overlap": 64, "merge_under": 100},  # merge heading fragments
    "finrag_v3": {"chunk_size": 400, "chunk_overlap": 64, "merge_under": 100,   # + contextual headers
                  "headers": True},
}

# --- embeddings ----------------------------------------------------------
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # 384-dim, ~33M params, runs on CPU

# --- models (checked available on free tiers, 2026-12-16) ----------------
GENERATOR_MODEL = "openai/gpt-oss-120b"     # Groq
# Judge: flash-lite, not flash. On the free tier, gemini-3.5-flash queued for
# 55-255 s per call even with thinking off (tested 2026-12-17); flash-lite
# answers in ~7 s. Judge quality is checked against human labels (Day 8).
JUDGE_MODEL = "gemini-3.5-flash-lite"       # Google AI Studio
