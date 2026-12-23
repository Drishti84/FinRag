"""Evaluation dashboard: every experiment run in results/, as charts and tables.

Streamlit turns each file in pages/ into a page in the sidebar navigation.
Nothing here calls an LLM: it only reads results/*/summary.json and
per_question.jsonl written by evals/run_eval.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # deployed without `pip install -e .`
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from finrag import config

st.set_page_config(page_title="FinRAG: evaluation", page_icon="📈", layout="wide")

# Colours: default validated palette (slots 1-2) for series; the fixed status
# palette for answer verdicts, which are states, each always shown with its label.
BLUE, ORANGE, TEXT2 = "#257de0", "#f47230", "#666666"
VERDICT_COLORS = {"Correct": "#0aac23", "Partially correct": "#fbb315",
                  "Incorrect": "#dc3c3d", "Abstained": "#bdbdbd"}

# Curated experiment list: run name -> (step label, what changed). Order = story.
RETRIEVAL_STEPS = [
    ("dev_baseline",                "1. Baseline",            "Dense search, 500-token chunks"),
    ("dev_v2_merge",                "2. Smaller chunks",      "400-token chunks, tiny fragments merged"),
    ("dev_d9_hybrid_auto_fyfix",    "3. Hybrid search",       "BM25 + dense fused with RRF (not adopted)"),
    ("dev_d9_dense_auto",           "4. Company/year filter", "Filter extracted from the question"),
    ("dev_d10_rr30mini_dense_auto", "5. Reranker",            "Cross-encoder re-scores the top 30"),
    ("dev_d15_rewrite",             "6. Query rewriting",     "Also search with an LLM rewrite in filing vocabulary"),
    ("dev_d15_headers",             "7. Contextual headers",  "Company, filing and section prepended to each chunk"),
    ("dev_d15_headers_rewrite",     "8. Headers + rewriting", "Both together (final)"),
]
TEST_STEPS = [
    ("test_baseline_v1", "1. Baseline"),
    ("test_v2_dense",    "2. Smaller chunks"),
    ("test_final",       "5. Reranker"),
    ("test_d15_rewrite", "6. Query rewriting"),
    ("test_d15_headers", "7. Contextual headers"),
    ("test_d15_headers_rewrite", "8. Headers + rewriting"),
]
ANSWER_RUNS = [
    ("dev_v2_answers_faith",        "Smaller chunks"),
    ("dev_d9_dense_auto_answers",   "+ filter"),
    ("dev_d10_rr30_answers",        "+ reranker (final)"),
    ("dev_d10_rr30_pages3_answers", "+ full pages (not adopted)"),
    ("test_final",                  "Reranker, test set"),
    ("test_d15_headers_rewrite_answers", "+ headers + rewriting, test set (final)"),
]


@st.cache_data
def load_runs() -> dict[str, dict]:
    """Latest run per name (folders are <timestamp>_<split>_<name>; sort = time)."""
    runs = {}
    for d in sorted(Path(config.RESULTS_DIR).glob("*_*")):
        if not (d / "summary.json").exists():
            continue
        name = d.name.split("_", 1)[1]
        runs[name] = {"dir": d, "summary": json.loads((d / "summary.json").read_text()),
                      "config": json.loads((d / "config.json").read_text())}
    return runs


@st.cache_data
def load_questions(run_dir: str) -> pd.DataFrame:
    rows = [json.loads(l) for l in open(Path(run_dir) / "per_question.jsonl", encoding="utf-8")]
    return pd.DataFrame([{
        "question": r["question"], "type": r["question_type"], "filing": r["doc_name"],
        "first relevant rank": r["scores"]["first_relevant_rank"],
        "verdict": r.get("judgement", {}).get("verdict"),
        "faithfulness": (r["faithfulness"] or {}).get("score") if "faithfulness" in r else None,
        "answer": r.get("answer"), "gold answer": r.get("gold_answer"),
    } for r in rows])


runs = load_runs()
st.title("📈 How well does FinRAG work?")
st.write("Every number below comes from an automated evaluation on "
         "[FinanceBench](https://github.com/patronus-ai/financebench) questions with known answers. "
         "Choices were made on a **20-question dev set**; the **78-question test set** was held back "
         "to check that the improvements are real, not tuned to the dev questions.")

# --- headline tiles -----------------------------------------------------------
final_dev = runs.get("dev_d10_rr30_answers", {}).get("summary", {}).get("overall")
final_test = (runs.get("test_d15_headers_rewrite_answers") or runs.get("test_final", {})).get("summary", {}).get("overall")
headline, label = (final_test, "test set, 78 questions") if final_test else (final_dev, "dev set, 20 questions")
if headline:
    st.subheader(f"Final pipeline ({label})")
    c = st.columns(4)
    c[0].metric("Evidence in top 5", f"{headline['hit@5']:.0f}%",
                help="hit@5: the gold evidence page is among the 5 passages given to the LLM")
    c[1].metric("Correct", f"{headline['correct']:.0f}%",
                help="Judged against the gold answer (exact number match, else an LLM judge)")
    c[2].metric("Wrong", f"{headline['incorrect']:.0f}%",
                help="Confidently wrong. The rest are partial answers or 'not found'")
    c[3].metric("Grounded claims", f"{headline['faithfulness']:.0f}%",
                help="Faithfulness: each answer split into claims, each checked against the retrieved text")
    if not final_test:
        st.caption("Test-set run pending (free-tier daily token limit); showing dev numbers.")

# --- retrieval experiments ----------------------------------------------------
st.divider()
st.subheader("Retrieval: what each change did")
metric = st.radio("Metric", ["hit@5", "hit@3", "hit@1", "mrr"], horizontal=True,
                  help="hit@k: % of questions with the evidence in the top k. MRR: average of 1/rank.")

dev = pd.DataFrame([{"step": lbl, "change": what, "value": runs[n]["summary"]["overall"][metric]}
                    for n, lbl, what in RETRIEVAL_STEPS if n in runs])
bars = alt.Chart(dev).mark_bar(color=BLUE, cornerRadiusEnd=4, height=22).encode(
    x=alt.X("value:Q", title=f"{metric} (%), dev set", scale=alt.Scale(domain=[0, 100])),
    y=alt.Y("step:N", title=None, sort=None, axis=alt.Axis(labelLimit=240)),
    tooltip=[alt.Tooltip("step:N", title="Step"), alt.Tooltip("change:N", title="Change"),
             alt.Tooltip("value:Q", title=metric, format=".1f")],
)
labels = bars.mark_text(align="left", dx=6, color=TEXT2).encode(text=alt.Text("value:Q", format=".0f"))
st.altair_chart((bars + labels).properties(height=alt.Step(32)), width="stretch")
st.caption("Hybrid search scored below plain vector search, so it was not adopted: questions say "
           "\"capital expenditure\" where filings say \"purchases of property, plant and equipment\".")

st.markdown("**Did it hold up on unseen questions?** Dev vs test, same metric")
both = []
for n_test, lbl in TEST_STEPS:
    n_dev = {"1. Baseline": "dev_baseline", "2. Smaller chunks": "dev_v2_merge",
             "5. Reranker": "dev_d10_rr30mini_dense_auto", "6. Query rewriting": "dev_d15_rewrite",
             "7. Contextual headers": "dev_d15_headers", "8. Headers + rewriting": "dev_d15_headers_rewrite"}[lbl]
    for split, n in (("Dev (20 q)", n_dev), ("Test (78 q)", n_test)):
        if n in runs:
            both.append({"step": lbl, "split": split, "value": runs[n]["summary"]["overall"][metric]})
both = pd.DataFrame(both)
split_scale = alt.Scale(domain=["Dev (20 q)", "Test (78 q)"], range=[BLUE, ORANGE])
grouped = alt.Chart(both).mark_bar(cornerRadiusEnd=4, height=16, stroke="white", strokeWidth=2).encode(
    x=alt.X("value:Q", title=f"{metric} (%)", scale=alt.Scale(domain=[0, 100])),
    y=alt.Y("step:N", title=None, sort=None, axis=alt.Axis(labelLimit=240)),
    yOffset=alt.YOffset("split:N", scale=alt.Scale(domain=["Dev (20 q)", "Test (78 q)"])),
    color=alt.Color("split:N", scale=split_scale, legend=alt.Legend(title=None, orient="top")),
    tooltip=["step:N", "split:N", alt.Tooltip("value:Q", title=metric, format=".1f")],
)
glabels = grouped.mark_text(align="left", dx=6).encode(text=alt.Text("value:Q", format=".0f"), color=alt.value(TEXT2))
st.altair_chart((grouped + glabels).properties(height=alt.Step(40)), width="stretch")
if "test_final" not in runs:
    st.caption("Final pipeline on the test set: run pending.")
st.caption("Smaller chunks looked better on dev but slightly worse on test. A 20-question dev set "
           "rewards lucky changes; the held-out test set is what catches it.")

# --- answer quality ---------------------------------------------------------------
st.divider()
st.subheader("Answers: correct, wrong, or declined")
ans = []
for n, lbl in ANSWER_RUNS:
    if n not in runs:
        continue
    s = runs[n]["summary"]["overall"]
    for key, name in (("correct", "Correct"), ("partially_correct", "Partially correct"),
                      ("incorrect", "Incorrect"), ("abstained", "Abstained")):
        ans.append({"run": lbl, "verdict": name, "pct": s[key], "order": list(VERDICT_COLORS).index(name)})
ans = pd.DataFrame(ans)
stack = alt.Chart(ans).mark_bar(stroke="white", strokeWidth=2).encode(
    x=alt.X("pct:Q", title="% of questions", stack="normalize", axis=alt.Axis(format="%")),
    y=alt.Y("run:N", title=None, sort=None, axis=alt.Axis(labelLimit=240)),
    color=alt.Color("verdict:N", scale=alt.Scale(domain=list(VERDICT_COLORS), range=list(VERDICT_COLORS.values())),
                    legend=alt.Legend(title=None, orient="top")),
    order=alt.Order("order:Q"),
    tooltip=["run:N", "verdict:N", alt.Tooltip("pct:Q", title="% of questions", format=".0f")],
)
st.altair_chart(stack.properties(height=alt.Step(36)), width="stretch")
st.caption("\"Abstained\" means the model said the filings don't contain the answer. That is the "
           "designed behaviour when retrieval misses: a wrong number in finance is worse than no number.")

faith = pd.DataFrame([{"Run": lbl,
                       "Claims backed by sources": f"{runs[n]['summary']['overall'].get('faithfulness', float('nan')):.1f}%",
                       "Answers with an unsupported claim": f"{runs[n]['summary']['overall'].get('unsupported_rate', float('nan')):.1f}%",
                       "Answered (not abstained)": runs[n]["summary"]["overall"].get("n_answered")}
                      for n, lbl in ANSWER_RUNS if n in runs and "faithfulness" in runs[n]["summary"]["overall"]])
st.markdown("**Faithfulness** (are answers grounded in the retrieved text?)")
st.dataframe(faith, hide_index=True, width="stretch")

# --- per-question drill-down ------------------------------------------------------
st.divider()
st.subheader("Question by question")
answer_runs = {lbl: n for n, lbl in ANSWER_RUNS if n in runs}
pick = st.selectbox("Run", list(answer_runs))
qs = load_questions(str(runs[answer_runs[pick]]["dir"]))
verdicts = st.multiselect("Verdict", sorted(qs["verdict"].dropna().unique()), placeholder="All verdicts")
if verdicts:
    qs = qs[qs["verdict"].isin(verdicts)]
st.dataframe(qs, hide_index=True, width="stretch",
             column_config={"question": st.column_config.TextColumn(width="large"),
                            "answer": st.column_config.TextColumn(width="large"),
                            "faithfulness": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

with st.expander("All experiment runs (raw)"):
    st.dataframe(pd.DataFrame([{"run": n, **{k: v for k, v in r["summary"]["overall"].items()}}
                               for n, r in runs.items()]), hide_index=True, width="stretch")
