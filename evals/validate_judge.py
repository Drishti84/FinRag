"""How often does the correctness judge agree with reference grades?

Run:  python -m evals.validate_judge [run_dir_suffix]

Reads evals/labels/judge_validation.json and the judge's verdicts from the
latest results/*_<suffix> run, then reports agreement overall and by who
made the reference grade (a human, or Claude standing in for one).
"""
import glob
import json
import sys
from pathlib import Path

from finrag import config

suffix = sys.argv[1] if len(sys.argv) > 1 else "dev_v2_answers_faith"
run_dir = sorted(glob.glob(str(config.RESULTS_DIR / f"*_{suffix}")))[-1]
judged = {r["id"]: r["judgement"] for r in
          map(json.loads, open(Path(run_dir) / "per_question.jsonl", encoding="utf-8"))}
labels = json.load(open(Path(__file__).parent / "labels" / "judge_validation.json",
                        encoding="utf-8"))["labels"]

print(f"judge run: {Path(run_dir).name}\n")
print(f"{'topic':38} {'reference':18} {'judge':18} {'by':7} agree")
rows = []
for lab in labels:
    j = judged[lab["id"]]
    agree = j["verdict"] == lab["label"]
    rows.append((lab["labeler"], agree))
    print(f"{lab['topic'][:37]:38} {lab['label']:18} {j['verdict']:18} {lab['labeler']:7} "
          f"{'yes' if agree else 'NO  <-- ' + j['method']}")

def rate(rs):
    return f"{sum(a for _, a in rs)}/{len(rs)} ({100 * sum(a for _, a in rs) / len(rs):.0f}%)"

print(f"\nagreement overall:        {rate(rows)}")
for who in ("human", "claude"):
    sub = [r for r in rows if r[0] == who]
    if sub:
        print(f"  graded by {who:7}:       {rate(sub)}")
