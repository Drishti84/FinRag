"""Day 5: end-to-end answers on dev questions.

Run:  python scripts/day5_demo.py [n_questions]

For each question: answer with no filter, then with a filter to the right
filing, and show the gold answer, retrieved pages, latency and token use.
"""
import sys
import time

from langchain_core.callbacks import get_usage_metadata_callback

from evals.datasets import read_jsonl
from finrag import config
from finrag.generate import NOT_FOUND
from finrag.pipeline import build_chain

n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
questions = read_jsonl(config.QUESTIONS_DIR / "dev.jsonl")[:n]

for q in questions:
    gold_pages = {e["page"] for e in q["evidence"]}
    print("=" * 78)
    print(f"Q: {q['question']}")
    print(f"GOLD: {q['answer'][:200]}")
    print(f"      ({q['doc_name']}, page(s) {sorted(p + 1 for p in gold_pages)})")

    for label, flt in [("NO FILTER", None), ("FILTERED ", {"doc_name": q["doc_name"]})]:
        chain = build_chain(filter=flt)
        t = time.perf_counter()
        with get_usage_metadata_callback() as usage:
            out = chain.invoke({"question": q["question"]})
        secs = time.perf_counter() - t
        tokens = sum(u.get("total_tokens", 0) for u in usage.usage_metadata.values())

        retrieved = [(d.metadata["doc_name"], d.metadata["page"]) for d in out["docs"]]
        hit = any(doc == q["doc_name"] and p in gold_pages for doc, p in retrieved)
        pages = ", ".join(f"{'*' if (doc == q['doc_name'] and p in gold_pages) else ''}"
                          f"{doc.split('_')[0][:8]}:{p + 1}" for doc, p in retrieved)
        print(f"\n  [{label}] {secs:.1f}s, {tokens} tokens, gold page retrieved: {'YES' if hit else 'no'}")
        print(f"   retrieved: {pages}")
        ans = " ".join(out["answer"].split())
        print(f"   answer: {'(abstained) ' if NOT_FOUND in ans else ''}{ans[:400]}")
print("=" * 78)
print("* = gold page. Pages shown 1-based, as a person reading the PDF would count.")
