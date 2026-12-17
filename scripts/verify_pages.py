"""Is FinanceBench's evidence_page_num 0-based or 1-based?

For every evidence snippet, find the PDF page whose text overlaps it most,
then compare that page index with the dataset's page number.
If they mostly agree at offset 0, the dataset is 0-based like PyMuPDF.

Run:  python scripts/verify_pages.py
"""
import re
from collections import Counter

from evals.datasets import read_jsonl
from finrag import config
from finrag.ingest import load_pdf


def tokens(text: str) -> set[str]:
    """Lowercased words and numbers; good enough to fingerprint a page."""
    return set(re.findall(r"[a-z]+|\d[\d,.]*", text.lower()))


def best_page(evidence: str, pages: list[str]) -> tuple[int, float]:
    ev = tokens(evidence)
    scores = [len(ev & tokens(p)) / max(len(ev), 1) for p in pages]
    best = max(range(len(pages)), key=scores.__getitem__)
    return best, scores[best]


if __name__ == "__main__":
    questions = read_jsonl(config.QUESTIONS_DIR / "dev.jsonl") + \
                read_jsonl(config.QUESTIONS_DIR / "test.jsonl")
    cache: dict[str, list[str]] = {}
    offsets = Counter()
    misses = []

    for q in questions:
        if q["doc_name"] not in cache:
            cache[q["doc_name"]] = [d.page_content for d in load_pdf(q["doc_name"])]
        pages = cache[q["doc_name"]]
        for ev in q["evidence"]:
            found, score = best_page(ev["text"], pages)
            offset = found - ev["page"]
            offsets[offset] += 1
            if offset != 0:
                misses.append((q["doc_name"], ev["page"], found, round(score, 2)))

    total = sum(offsets.values())
    print(f"{total} evidence snippets checked")
    print("best-matching page minus dataset page:")
    for off, n in offsets.most_common():
        print(f"  offset {off:+d}: {n} ({n / total:.0%})")
    if misses:
        print("\nmismatches (doc, dataset page, best page, overlap):")
        for m in misses[:15]:
            print("  ", m)
