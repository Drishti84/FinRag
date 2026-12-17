"""Day 4: query the Chroma index.

Run after `python -m finrag.index`:  python scripts/day4_explore.py

Part A  what got stored for one chunk
Part B  search all 32 filings vs. search one filing (metadata filter)
Part C  HNSW (Chroma) vs. brute-force numpy: speed and agreement
"""
import time

import numpy as np

from evals.datasets import read_jsonl
from finrag import config
from finrag.embeddings import get_embeddings
from finrag.index import get_vectorstore

vs = get_vectorstore()
col = vs._collection  # the raw chromadb collection underneath LangChain


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# --- Part A ----------------------------------------------------------------
rule("A. What Chroma stores per chunk")
print(f"chunks in index: {col.count()}   distance: {col.metadata}")
rec = col.get(ids=["3M_2018_10K:p59:c2"], include=["documents", "metadatas", "embeddings"])
print("id:       ", rec["ids"][0])
print("metadata: ", rec["metadatas"][0])
print("text:     ", " ".join(rec["documents"][0].split())[:160], "...")
print("vector:   ", np.round(rec["embeddings"][0][:6], 3), f"... ({len(rec['embeddings'][0])} dims)")


# --- Part B ----------------------------------------------------------------
rule("B. Search everything vs. filter to the right filing")
questions = read_jsonl(config.QUESTIONS_DIR / "dev.jsonl")
for q in questions[:4]:
    gold = {e["page"] for e in q["evidence"]}
    print(f"\nQ: {q['question'][:100]}")
    print(f"   gold: {q['doc_name']} page(s) {sorted(gold)}")
    for label, flt in [("all filings ", None), ("filtered    ", {"doc_name": q["doc_name"]})]:
        hits = vs.similarity_search_with_score(q["question"], k=5, filter=flt)
        marks = []
        for doc, dist in hits:
            m = doc.metadata
            ok = m["doc_name"] == q["doc_name"] and m["page"] in gold
            marks.append(f"{m['doc_name'][:14]}:p{m['page']}{'*' if ok else ''}")
        print(f"   {label}: {', '.join(marks)}")
print("\n(* = gold page)  Unfiltered search can return the right topic from the WRONG company.")


# --- Part C ----------------------------------------------------------------
rule("C. HNSW (approximate) vs. brute force (exact)")
everything = col.get(include=["embeddings"])
M = np.array(everything["embeddings"])
ids = everything["ids"]
print(f"matrix for brute force: {M.shape[0]} x {M.shape[1]} = {M.nbytes / 1e6:.0f} MB")

emb = get_embeddings()
qvecs = [np.array(emb.embed_query(q["question"])) for q in questions]

t = time.perf_counter()
brute = [set(np.array(ids)[np.argsort(-(M @ qv))[:10]]) for qv in qvecs]
t_brute = (time.perf_counter() - t) / len(qvecs) * 1000

t = time.perf_counter()
hnsw = [set(col.query(query_embeddings=[qv.tolist()], n_results=10)["ids"][0]) for qv in qvecs]
t_hnsw = (time.perf_counter() - t) / len(qvecs) * 1000

recall = np.mean([len(b & h) / 10 for b, h in zip(brute, hnsw)])
print(f"brute force: {t_brute:.1f} ms/query   HNSW: {t_hnsw:.1f} ms/query")
print(f"HNSW found {recall:.0%} of the true top-10 (exact = 100%)")
print("At 11k vectors both are fast; at 10M brute force would be ~1000x slower, HNSW barely changes.")
