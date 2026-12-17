"""Run a retrieval eval and save it to results/<run_id>/.

    python -m evals.run_eval --name baseline
    python -m evals.run_eval --name filtered --filter doc
    python -m evals.run_eval --name v2 --collection finrag_v2

Each run writes:
    config.json         every setting that produced the numbers
    per_question.jsonl  what was retrieved for each question, and its scores
    summary.json        averages, overall and per question type
so any number in the README can be traced back to the exact run.
"""
import argparse
import json
import time
from collections import defaultdict
from datetime import datetime

from evals.datasets import read_jsonl
from evals.retrieval import relevant_pages, score_question
from finrag import config
from finrag.index import get_vectorstore

K = 10
METRICS = ["hit@1", "hit@3", "hit@5", "hit@10", "mrr", "page_recall@5"]


def build_filter(kind: str, q: dict) -> dict | None:
    if kind == "none":
        return None
    if kind == "doc":       # oracle: we already know which filing the question is about
        return {"doc_name": q["doc_name"]}
    if kind == "company":   # realistic: company name is usually in the question
        return {"company": q["company"]}
    raise ValueError(kind)


def summarize(rows: list[dict]) -> dict:
    def avg(rs):
        return {m: round(100 * sum(r["scores"][m] for r in rs) / len(rs), 1) for m in METRICS} | {"n": len(rs)}
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    return {"overall": avg(rows), "by_question_type": {t: avg(rs) for t, rs in sorted(by_type.items())}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--collection", default=config.COLLECTION)
    ap.add_argument("--filter", default="none", choices=["none", "doc", "company"])
    args = ap.parse_args()

    questions = read_jsonl(config.QUESTIONS_DIR / f"{args.split}.jsonl")
    vs = get_vectorstore(args.collection)

    rows, t0 = [], time.perf_counter()
    for q in questions:
        hits = vs.similarity_search_with_score(q["question"], k=K, filter=build_filter(args.filter, q))
        retrieved = [(d.metadata["doc_name"], d.metadata["page"]) for d, _ in hits]
        rows.append({
            "id": q["id"], "question_type": q["question_type"], "question": q["question"],
            "doc_name": q["doc_name"], "relevant_pages": [sorted(g) for g in relevant_pages(q)],
            "retrieved": [{"doc": d.metadata["doc_name"], "page": d.metadata["page"],
                           "chunk": d.metadata["chunk"], "distance": round(s, 4)} for d, s in hits],
            "scores": score_question(q, retrieved),
        })
    secs = time.perf_counter() - t0

    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{args.split}_{args.name}"
    out = config.RESULTS_DIR / run_id
    out.mkdir(parents=True)
    run_config = vars(args) | {"k": K, "embed_model": config.EMBED_MODEL,
                               "n_questions": len(questions), "seconds": round(secs, 1)}
    (out / "config.json").write_text(json.dumps(run_config, indent=2))
    with open(out / "per_question.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{run_id}  ({len(questions)} questions, {secs:.0f}s)")
    print(f"{'':22}" + "".join(f"{m:>15}" for m in METRICS))
    print(f"{'OVERALL':22}" + "".join(f"{summary['overall'][m]:>14}%" for m in METRICS))
    for t, s in summary["by_question_type"].items():
        print(f"{t + f' (n={s[chr(110)]})':22}" + "".join(f"{s[m]:>14}%" for m in METRICS))
    print(f"\nsaved to results/{run_id}/")


if __name__ == "__main__":
    main()
