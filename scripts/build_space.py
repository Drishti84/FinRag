"""Assemble a self-contained folder for a Hugging Face Docker Space.

Run:  python scripts/build_space.py        -> build/space/

What goes in (and why):
  app.py, pages/, src/finrag/, evals/{__init__,datasets}.py   the app's code
  data/questions/        doc catalogue shown in the sidebar
  results/               the evaluation dashboard reads these
  data/index/            ONLY the finrag_v3 collection (~half the size of ours)
  data/cache/            LLM answer cache: example questions answer instantly
                         and cost no API calls (contains prompts/answers, no keys)
  Dockerfile, requirements.txt, README.md (Space card)

What stays out: .env (keys go in Space secrets), raw PDFs, parsed pages,
the unused finrag collection.
"""
import shutil
import sys
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "space"   # outside OneDrive avoids file locks
COLLECTION = "finrag_v3"

REQUIREMENTS = """\
# torch (CPU build) is installed separately in the Dockerfile
altair==6.4.0
chromadb==1.5.9
langchain==1.7.0
langchain-chroma==1.2.0
langchain-core==1.9.5
langchain-groq==1.2.1
langchain-huggingface==1.3.0
langchain-text-splitters==1.2.0
numpy==2.5.5
pandas==3.1.2
python-dotenv==1.2.4
sentence-transformers==6.3.0
streamlit==1.68.0
transformers==5.27.1
"""

# HF Spaces run containers as uid 1000; model weights are downloaded at BUILD
# time so a cold start doesn't wait on ~220 MB of downloads.
DOCKERFILE = """\
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \\
    PATH=/home/user/.local/bin:$PATH \\
    PYTHONPATH=/home/user/app/src:/home/user/app \\
    HF_HOME=/home/user/.cache/huggingface \\
    TOKENIZERS_PARALLELISM=false
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \\
 && pip install --no-cache-dir --user -r requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \\
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY --chown=user . .

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", \\
     "--server.headless=true", "--browser.gatherUsageStats=false", \\
     "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
"""

README = """\
---
title: FinRAG
emoji: 📊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
short_description: Cited Q&A over SEC filings, with a full evaluation dashboard
---

# FinRAG

Ask questions about 32 real SEC filings (10-K, 10-Q, 8-K, earnings reports) from
21 companies. Answers cite the pages they come from, and the app says so when the
filings don't contain the answer.

The **Evaluation** page shows how each design choice was measured on
[FinanceBench](https://github.com/patronus-ai/financebench): retrieval hit rates,
answer correctness, faithfulness, and dev-vs-test results.

Pipeline: company/year filter extracted from the question → dense search
(bge-small, Chroma) → cross-encoder reranking (MiniLM) → answer with citations
(gpt-oss-120b on Groq).
"""


def copy(src: str, dst: str | None = None) -> None:
    s, d = ROOT / src, OUT / (dst or src)
    d.parent.mkdir(parents=True, exist_ok=True)
    if s.is_dir():
        shutil.copytree(s, d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
    else:
        shutil.copy2(s, d)


def slim_index() -> int:
    """Copy one Chroma collection, embeddings included (no re-embedding)."""
    src = chromadb.PersistentClient(str(ROOT / "data" / "index")).get_collection(COLLECTION)
    dst = chromadb.PersistentClient(str(OUT / "data" / "index")).create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"})
    n, batch = src.count(), 1000
    for off in range(0, n, batch):
        part = src.get(include=["embeddings", "documents", "metadatas"], limit=batch, offset=off)
        dst.add(ids=part["ids"], embeddings=part["embeddings"],
                documents=part["documents"], metadatas=part["metadatas"])
    assert dst.count() == n, (dst.count(), n)
    return n


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for p in ("app.py", "pages", "src/finrag", "data/questions", "results",
              "evals/__init__.py", "evals/datasets.py", "data/cache/llm_cache.sqlite"):
        copy(p)
    n = slim_index()
    (OUT / "requirements.txt").write_text(REQUIREMENTS)
    (OUT / "Dockerfile").write_text(DOCKERFILE)
    (OUT / "README.md").write_text(README, encoding="utf-8")

    leaked = [p for p in OUT.rglob("*") if p.name == ".env"]
    if leaked:
        sys.exit(f"refusing: secrets file in build: {leaked}")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"built {OUT} ({size:.0f} MB, {n} chunks in {COLLECTION})")


if __name__ == "__main__":
    main()
