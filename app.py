"""FinRAG chat UI.

Run:  streamlit run app.py

Streamlit re-runs this whole script top to bottom on every interaction
(each click, each message). Two things make that workable:
  - st.session_state keeps the chat history between re-runs;
  - st.cache_resource loads heavy objects (embedding model, reranker, index)
    once per server process instead of on every re-run.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # deployed without `pip install -e .`
import time
from collections import defaultdict

import streamlit as st

from finrag import config
from finrag.assets import ensure_assets
from finrag.generate import NOT_FOUND, source_label
from finrag.ingest import doc_catalog
from finrag.llm_cache import enable_cache
from finrag.pipeline import TOP_K, build_answer_chain
from finrag.query_rewrite import rewrite
from finrag.query_filters import build_where, extract_company, extract_year
from finrag.retrieve import get_corpus, get_reranker, rerank, search

st.set_page_config(page_title="FinRAG", page_icon="📊", layout="wide")

EXAMPLES = [
    "What was Boeing's total revenue in FY2022, and which segment contributed the most?",
    "How much cash did Johnson & Johnson realise from the separation of Kenvue, as of August 30, 2023?",
    "As of May 26, 2023, how much may PepsiCo borrow under its unsecured revolving credit agreements?",
    "Which region had the highest EBITDAR contribution for MGM during FY2022?",
]


@st.cache_resource(show_spinner="Loading models and index (first run only)...")
def load():
    ensure_assets()              # deployed: download index + cache on first start
    get_corpus()                 # Chroma collection + id map, in memory
    get_reranker()               # cross-encoder weights
    search("warm-up", k=1)       # loads the embedding model
    cache = enable_cache()       # repeated questions cost no API calls
    return build_answer_chain(), cache


def clean_citations(text: str) -> str:
    """The model sometimes writes 【2†L4-L9】 instead of [2]; show one style."""
    return re.sub(r"【(\d+)[^】]*】", r"[\1]", text)


def passage_labels(hits) -> list[dict]:
    """Label sources; several passages from one page get "passage 1, 2, ..."."""
    labels = [source_label(d) for d, _ in hits]
    seen: dict[str, int] = {}
    out = []
    for (d, score), label in zip(hits, labels):
        if labels.count(label) > 1:
            seen[label] = seen.get(label, 0) + 1
            label = f"{label}, passage {seen[label]}"
        out.append({"label": label, "score": score, "text": d.page_content})
    return out


def answer(question: str, use_rerank: bool) -> dict:
    """Run the pipeline step by step so each step can be shown in the UI."""
    chain, cache = load()
    steps = {}
    with st.status("Thinking...", expanded=False) as status:
        t = time.perf_counter()
        where = build_where(question) if config.AUTO_FILTER else None
        steps["filter"] = {"company": extract_company(question), "year": extract_year(question)}
        status.write(f"Filter: company = {steps['filter']['company'] or 'any'}, "
                     f"fiscal year = {steps['filter']['year'] or 'any'}")

        also = ()
        steps["rewrite"] = None
        if config.QUERY_REWRITE:
            try:
                steps["rewrite"] = rewrite(question)
                also = (steps["rewrite"],)
                status.write(f"Rewritten for search: *{steps['rewrite']}*")
            except Exception:   # rewriting is an extra; search with the question alone
                status.write("Rewrite unavailable; searching with the question as asked")
        n = config.RERANK_CANDIDATES if use_rerank else TOP_K
        hits = search(question, k=max(n, TOP_K), mode=config.RETRIEVAL_MODE, where=where, also=also)
        status.write(f"Vector search: {len(hits)} candidate chunks")
        if use_rerank:
            hits = rerank(question, hits, TOP_K)
            status.write(f"Reranked with a cross-encoder, kept the top {TOP_K}")
        hits = hits[:TOP_K]
        steps["retrieve_s"] = time.perf_counter() - t

        t = time.perf_counter()
        status.write(f"Generating with {config.GENERATOR_MODEL}...")
        hits_before = cache.hits
        text = chain.invoke({"question": question, "docs": [d for d, _ in hits]})
        steps["cached"] = cache.hits > hits_before
        steps["generate_s"] = time.perf_counter() - t
        status.update(label=f"Done in {steps['retrieve_s'] + steps['generate_s']:.1f}s", state="complete")

    return {
        "answer": clean_citations(text),
        "abstained": text.strip().startswith(NOT_FOUND[:40]),
        "sources": passage_labels(hits),
        "steps": steps,
    }


def show_answer(msg: dict, show_details: bool) -> None:
    if msg["abstained"]:
        st.info("The retrieved passages don't contain the answer, so FinRAG declines rather "
                "than guess. Try naming the company and fiscal year.")
    st.markdown(msg["answer"])
    st.caption("Sources")
    for i, src in enumerate(msg["sources"], 1):
        with st.expander(f"[{i}] {src['label']}"):
            st.markdown(src["text"])
    if show_details:
        s = msg["steps"]
        if s.get("rewrite"):
            st.caption(f"Searched as: {s['rewrite']}")
        st.caption(f"Filter: {s['filter']['company'] or 'any company'}, FY {s['filter']['year'] or 'any'}  ·  "
                   f"retrieval {s['retrieve_s']:.1f}s  ·  generation {s['generate_s']:.1f}s"
                   f"{' (cached)' if s.get('cached') else ''}  ·  relevance: {', '.join(f'{x['score']:.2f}' for x in msg['sources'])}")


# --- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.title("📊 FinRAG")
    st.write("Ask questions about real SEC filings (10-Ks, 10-Qs, 8-Ks, earnings reports). "
             "Every answer cites the pages it came from, and FinRAG says so when the "
             "filings don't contain the answer.")

    use_rerank = st.toggle("Rerank with cross-encoder", value=config.RERANK_CANDIDATES > 0,
                           help="Retrieve 30 chunks, re-score each against the question, keep the best 5. "
                                "Slower (~4s) but more accurate.")
    show_details = st.toggle("Show retrieval details", value=False)

    st.subheader("Try an example")
    for ex in EXAMPLES:
        if st.button(ex, width="stretch"):
            st.session_state.pending = ex

    st.subheader("Filings in the index")
    by_company = defaultdict(list)
    for doc, meta in doc_catalog().items():
        by_company[meta["company"]].append(f"{meta['doc_type'].upper()} {meta['doc_period']}")
    with st.expander(f"{len(doc_catalog())} filings, {len(by_company)} companies"):
        for company in sorted(by_company):
            st.markdown(f"**{company}**: {', '.join(sorted(set(by_company[company])))}")

    if st.button("Clear chat"):
        st.session_state.messages = []

# --- chat ------------------------------------------------------------------
st.header("Ask about a company's filings")
st.caption("Name the company and fiscal year for best results, e.g. \"3M's capital expenditure in FY2018\".")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            show_answer(m, show_details)

question = st.chat_input("Ask a question about a filing...") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            msg = answer(question, use_rerank) | {"role": "assistant"}
            show_answer(msg, show_details)
            st.session_state.messages.append(msg)
        except Exception as e:  # rate limits on the free tier are the usual cause
            if "rate limit" in str(e).lower() or "429" in str(e):
                st.error("The free LLM quota is used up for now. Please try again in a few minutes.")
            else:
                st.error(f"Something went wrong: {e}")
