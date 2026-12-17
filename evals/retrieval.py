"""Retrieval metrics: did we fetch the evidence page, and how high did it rank?

A retrieved chunk counts as RELEVANT if it comes from the question's filing
and sits on a relevant page. Relevant pages = FinanceBench's gold evidence
pages, plus any other page of the same filing that repeats the evidence
almost word for word (e.g. AMD prints one segment table on pages 47 and 67).
Without that, finding the duplicate would be scored as a miss.

Metrics, per question, over the ranked top-k list:
- hit@k:          1 if any of the first k chunks is relevant, else 0
- MRR:            1 / rank of the first relevant chunk (0 if none in top-k).
                  Rank 1 -> 1.0, rank 2 -> 0.5, rank 5 -> 0.2. Rewards ranking
                  the evidence HIGH, which matters because the LLM sees top-5.
- page_recall@k:  share of the relevant evidence pages found in the top k
                  (questions with 2-3 evidence pages need all of them).
Averaged over questions, each becomes a percentage.
"""
import json
import re
from functools import lru_cache

from finrag import config

DUPLICATE_OVERLAP = 0.9   # a page "repeats" the evidence if it holds >=90% of its words


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+|\d[\d,.]*", text.lower()))


@lru_cache(maxsize=64)
def _page_tokens(doc_name: str) -> dict[int, set[str]]:
    with open(config.PARSED_DIR / f"{doc_name}.jsonl", encoding="utf-8") as f:
        return {r["page"]: _tokens(r["text"]) for r in map(json.loads, f)}


def relevant_pages(q: dict) -> list[set[int]]:
    """One set of acceptable pages per evidence item: its gold page + duplicates."""
    pages = _page_tokens(q["doc_name"])
    out = []
    for ev in q["evidence"]:
        ev_tok = _tokens(ev["text"])
        dups = {p for p, toks in pages.items()
                if ev_tok and len(ev_tok & toks) / len(ev_tok) >= DUPLICATE_OVERLAP}
        out.append({ev["page"]} | dups)
    return out


def score_question(q: dict, retrieved: list[tuple[str, int]], ks=(1, 3, 5, 10)) -> dict:
    """retrieved = ranked [(doc_name, page), ...]."""
    groups = relevant_pages(q)
    all_relevant = set().union(*groups)
    is_rel = [doc == q["doc_name"] and page in all_relevant for doc, page in retrieved]

    first = next((i for i, r in enumerate(is_rel, 1) if r), None)
    scores = {"first_relevant_rank": first, "mrr": 1 / first if first else 0.0}
    for k in ks:
        top = [(d, p) for d, p in retrieved[:k] if d == q["doc_name"]]
        scores[f"hit@{k}"] = float(any(is_rel[:k]))
        scores[f"page_recall@{k}"] = sum(
            any(p in g for _, p in top) for g in groups) / len(groups)
    return scores
