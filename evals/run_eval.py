"""Run a retrieval eval and save it to results/<run_id>/.

    python -m evals.run_eval --name baseline
    python -m evals.run_eval --name filtered --filter doc
    python -m evals.run_eval --name v2 --collection finrag_v2
    python -m evals.run_eval --name v2_answers --answers   # + generate and judge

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
from finrag.retrieve import expand_to_pages, rerank, rerank_fused, search

K = 10
ANSWER_K = 5   # the LLM sees the top 5 chunks
METRICS = ["hit@1", "hit@3", "hit@5", "hit@10", "mrr", "page_recall@5"]
VERDICTS = ["correct", "partially_correct", "incorrect", "abstained"]


def build_filter(kind: str, q: dict) -> dict | None:
    from finrag.query_filters import build_where
    if kind == "none":
        return None
    if kind == "doc":           # oracle: told which filing the question is about
        return {"doc_name": q["doc_name"]}
    if kind == "company":       # oracle: told the company
        return {"company": q["company"]}
    if kind == "auto_company":  # realistic: company extracted from the question text
        return build_where(q["question"], use_year=False)
    if kind == "auto":          # realistic: company + year extracted from the question
        return build_where(q["question"], use_year=True)
    raise ValueError(kind)


def summarize(rows: list[dict]) -> dict:
    def avg(rs):
        s = {m: round(100 * sum(r["scores"][m] for r in rs) / len(rs), 1) for m in METRICS} | {"n": len(rs)}
        if "judgement" in rs[0]:
            for v in VERDICTS:
                s[v] = round(100 * sum(r["judgement"]["verdict"] == v for r in rs) / len(rs), 1)
        answered = [r for r in rs if r.get("faithfulness")]
        if answered:
            # faithfulness: mean share of supported claims over answered questions
            # unsupported_rate: share of answers with at least one unsupported claim
            s["faithfulness"] = round(100 * sum(r["faithfulness"]["score"] for r in answered) / len(answered), 1)
            s["unsupported_rate"] = round(100 * sum(r["faithfulness"]["score"] < 1 for r in answered) / len(answered), 1)
            s["n_answered"] = len(answered)
        return s
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    return {"overall": avg(rows), "by_question_type": {t: avg(rs) for t, rs in sorted(by_type.items())}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--collection", default=config.COLLECTION)
    ap.add_argument("--filter", default="none",
                    choices=["none", "doc", "company", "auto_company", "auto"])
    ap.add_argument("--mode", default="dense", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--rerank", type=int, default=0, metavar="N",
                    help="retrieve N candidates and rerank them with a cross-encoder")
    ap.add_argument("--pages", type=int, default=0, metavar="N",
                    help="give the LLM the full pages of the top hits (up to N pages) instead of chunks")
    ap.add_argument("--rerank-mode", default="pure", choices=["pure", "fused"],
                    help="pure: cross-encoder order; fused: RRF of retrieval and cross-encoder order")
    ap.add_argument("--rewrite", action="store_true",
                    help="also search with an LLM rewrite of the question (multi-query + RRF)")
    ap.add_argument("--answers", action="store_true", help="also generate answers and judge them")
    args = ap.parse_args()

    questions = read_jsonl(config.QUESTIONS_DIR / f"{args.split}.jsonl")
    if args.rewrite:
        from finrag.llm_cache import enable_cache
        from finrag.query_rewrite import rewrite
        enable_cache()
    if args.answers:
        from evals.judges import judge_correctness, judge_faithfulness
        from finrag.generate import format_context
        from finrag.llm_cache import enable_cache
        from finrag.pipeline import build_answer_chain
        cache = enable_cache()
        answer_chain = build_answer_chain()

    rows, t0 = [], time.perf_counter()
    for i, q in enumerate(questions, 1):
        also = (rewrite(q["question"]),) if args.rewrite else ()
        hits = search(q["question"], k=max(K, args.rerank), mode=args.mode,
                      where=build_filter(args.filter, q), collection=args.collection, also=also)
        if args.rerank:
            hits = (rerank_fused if args.rerank_mode == "fused" else rerank)(q["question"], hits, K)
        retrieved = [(d.metadata["doc_name"], d.metadata["page"]) for d, _ in hits]
        row = {
            "id": q["id"], "question_type": q["question_type"], "question": q["question"],
            "doc_name": q["doc_name"], "relevant_pages": [sorted(g) for g in relevant_pages(q)],
            "retrieved": [{"doc": d.metadata["doc_name"], "page": d.metadata["page"],
                           "chunk": d.metadata["chunk"], "score": round(s, 4)} for d, s in hits],
            "scores": score_question(q, retrieved),
        }
        if args.answers:
            docs = expand_to_pages(hits, args.pages) if args.pages else [d for d, _ in hits[:ANSWER_K]]
            row["gold_answer"] = q["answer"]
            row["answer"] = answer_chain.invoke({"question": q["question"], "docs": docs})
            row["judgement"] = judge_correctness(q, row["answer"])
            row["faithfulness"] = judge_faithfulness(format_context(docs), row["answer"])
            f = row["faithfulness"]
            faith = f"faith {f['n_supported']}/{f['n_claims']}" if f else "faith -"
            print(f"  [{i}/{len(questions)}] {row['judgement']['verdict']:18} {faith:12} "
                  f"({row['judgement']['method']})  {q['question'][:55]}", flush=True)
        rows.append(row)
    secs = time.perf_counter() - t0

    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{args.split}_{args.name}"
    out = config.RESULTS_DIR / run_id
    out.mkdir(parents=True)
    run_config = vars(args) | {"k": K, "embed_model": config.EMBED_MODEL,
                               "n_questions": len(questions), "seconds": round(secs, 1)}
    if args.answers:
        run_config |= {"answer_k": ANSWER_K, "generator": config.GENERATOR_MODEL,
                       "judge": config.JUDGE_MODEL, "cache_hits": cache.hits,
                       "cache_misses": cache.misses}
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
    if args.answers:
        print(f"\n{'ANSWERS':22}" + "".join(f"{v:>19}" for v in VERDICTS))
        print(f"{'OVERALL':22}" + "".join(f"{summary['overall'][v]:>18}%" for v in VERDICTS))
        for t, s in summary["by_question_type"].items():
            print(f"{t + f' (n={s[chr(110)]})':22}" + "".join(f"{s[v]:>18}%" for v in VERDICTS))
        o = summary["overall"]
        if "faithfulness" in o:
            print(f"\nFAITHFULNESS over {o['n_answered']} answered questions: "
                  f"{o['faithfulness']}% of claims supported; "
                  f"{o['unsupported_rate']}% of answers contain an unsupported claim")
        print(f"\nLLM cache: {cache.hits} hits, {cache.misses} misses (misses = paid API calls)")
    print(f"\nsaved to results/{run_id}/")


if __name__ == "__main__":
    main()
