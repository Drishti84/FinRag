"""Day 3: look inside chunking and embeddings.

Run:  python scripts/day3_explore.py

Part A  chunk every page, print size statistics
Part B  embed three sentences, compute cosine similarity by hand
Part C  a retriever in ~10 lines of numpy over one filing
"""
import time
from collections import Counter

import numpy as np

from evals.datasets import read_jsonl
from finrag import config
from finrag.embeddings import get_embeddings
from finrag.ingest import get_splitter, load_all, load_pdf, split_documents


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# --- Part A: chunking ------------------------------------------------------
rule("A. Chunking all 4,306 pages")
pages = load_all()
t = time.perf_counter()
chunks = split_documents(pages)
print(f"{len(pages)} pages -> {len(chunks)} chunks in {time.perf_counter() - t:.0f}s")

tok = get_splitter()._length_function  # counts tokens with bge's tokenizer
lengths = np.array([tok(c.page_content) for c in chunks])
print(f"tokens per chunk: median {np.median(lengths):.0f}, p90 {np.percentile(lengths, 90):.0f}, "
      f"max {lengths.max()}, over 510 (would be truncated): {(lengths > 510).sum()}")
print(f"chunks under 50 tokens (tiny fragments): {(lengths < 50).sum()}")


cpp = Counter((c.metadata["doc_name"], c.metadata["page"]) for c in chunks)
print(f"chunks per page: mean {np.mean(list(cpp.values())):.1f}, max {max(cpp.values())}")

capex = [c for c in chunks if c.metadata["doc_name"] == "3M_2018_10K" and c.metadata["page"] == 59]
print(f"\n3M 2018 10-K, page 59 (cash-flow statement) became {len(capex)} chunks.")
for c in capex:
    first = c.page_content.strip().splitlines()[0][:90]
    has = "(1,577)" in c.page_content
    print(f"  chunk {c.metadata['chunk']}: {tok(c.page_content)} tokens, starts '{first}'"
          f"{'   <-- has the capex row' if has else ''}")


# --- Part B: embeddings and cosine similarity by hand ----------------------
rule("B. Embeddings: text -> vector, similarity = angle between vectors")
emb = get_embeddings()
sentences = [
    "Purchases of property, plant and equipment were $1,577 million.",
    "Capital expenditure for the year was about 1.6 billion dollars.",
    "The company's headquarters are located in St. Paul, Minnesota.",
]
V = np.array(emb.embed_documents(sentences))
print(f"each sentence -> vector of {V.shape[1]} numbers; first 5 of #1: {np.round(V[0, :5], 3)}")
print(f"vector lengths (normalized): {np.round(np.linalg.norm(V, axis=1), 3)}")


def cosine(a, b):
    """cos(angle) = (a . b) / (|a| * |b|)."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


print(f"\ncos(capex wording 1, capex wording 2) = {cosine(V[0], V[1]):.3f}   same meaning, different words")
print(f"cos(capex wording 1, headquarters)    = {cosine(V[0], V[2]):.3f}   unrelated")
print(f"plain dot product of #1 and #2         = {V[0] @ V[1]:.3f}   equal to cosine, because lengths are 1")


# --- Part C: a retriever in numpy -----------------------------------------
rule("C. A retriever in numpy over one filing (3M 2018 10-K)")
doc_chunks = split_documents(load_pdf("3M_2018_10K"))
t = time.perf_counter()
M = np.array(emb.embed_documents([c.page_content for c in doc_chunks]))
secs = time.perf_counter() - t
print(f"embedded {len(doc_chunks)} chunks in {secs:.0f}s ({len(doc_chunks) / secs:.0f} chunks/s) "
      f"-> all {len(chunks)} chunks would take ~{len(chunks) / (len(doc_chunks) / secs) / 60:.0f} min")
print(f"matrix: {M.shape[0]} chunks x {M.shape[1]} dims = {M.nbytes / 1e6:.1f} MB")

questions = [q for q in read_jsonl(config.QUESTIONS_DIR / "dev.jsonl")
             + read_jsonl(config.QUESTIONS_DIR / "test.jsonl")
             if q["doc_name"] == "3M_2018_10K"]

for q in questions:
    qv = np.array(emb.embed_query(q["question"]))
    scores = M @ qv                       # one dot product per chunk: brute-force search
    top = np.argsort(-scores)[:5]         # indexes of the 5 highest scores
    gold = {e["page"] for e in q["evidence"]}
    print(f"\nQ: {q['question'][:110]}")
    print(f"gold page(s): {sorted(gold)}   gold answer: {q['answer'][:60]}")
    for rank, i in enumerate(top, 1):
        p = doc_chunks[i].metadata["page"]
        print(f"  #{rank}  score {scores[i]:.3f}  page {p}{'   <-- GOLD' if p in gold else ''}")
