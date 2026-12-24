# FinRAG

**Question answering over SEC filings, with citations, an "I don't know" option, and an evaluation harness that measures every design choice.**

**Live demo:** https://finrag-wbg3tckas57ytnickhpvas.streamlit.app/
(the first question after a cold start takes 1–3 minutes while the index downloads)

Ask about 32 real filings (10-K, 10-Q, 8-K, earnings reports) from 21 companies, such as *"How much may PepsiCo borrow under its revolving credit agreements as of May 26, 2023?"* Every answer cites the pages it came from. When the retrieved text doesn't contain the answer, FinRAG says so instead of guessing. The app's **Evaluation** page shows the numbers below as interactive charts.

## Results

Measured on [FinanceBench](https://github.com/patronus-ai/financebench) questions with known answers and evidence pages. Design choices were made on a **20-question dev set**. The **78-question test set** was held back until the end.

**Final pipeline, test set (78 unseen questions):**

| | Baseline | Reranker (v1) | Final: + headers + query rewriting |
|---|---|---|---|
| Evidence page in the top 5 passages (hit@5) | 24.4% | 33.3% | **50.0%** |
| Evidence page in the top 10 (hit@10) | 32.1% | 44.9% | **64.1%** |
| MRR | 20.7 | 27.0 | **33.6** |
| Answers correct | | 33.3% | **44.9%** |
| Answers wrong | | 9.0% | 14.1% |
| Declined ("filings don't contain the answer") | | 51.3% | 37.2% |
| Claims supported by the retrieved text (faithfulness) | | 96.3% | 94.8% |

Net effect of contextual headers and query rewriting: 9 more correct answers, 4 more wrong ones and 11 fewer declines. Finding more evidence makes the model answer more often, and not every new answer is right.

**What each change did (hit@5, dev set of 20 and test set of 78):**

| Step | Dev hit@5 | Test hit@5 | Kept? |
|---|---|---|---|
| Baseline: dense search, 500-token chunks | 35% | 24.4% | |
| Smaller chunks + merge heading fragments | 45% | 21.8% | yes, but see below |
| Hybrid search (BM25 + dense, reciprocal rank fusion) | 40% | | **no** |
| Company/year filter extracted from the question | 55% | | yes |
| Cross-encoder reranker over the top 30 | 60% | 33.3% | yes |
| Query rewriting (multi-query: question + LLM rewrite, fused with RRF) | 60% | 38.5% | yes |
| Contextual chunk headers (company, filing, section prepended) | 65% | 47.4% | yes |
| Headers + query rewriting | 65% | **50.0%** | yes (final) |

### What didn't work (and why)

- **Hybrid search lowered retrieval.** Questions say "capital expenditure"; filings say "purchases of property, plant and equipment". BM25 alone found the evidence for only 20–35% of questions, and fusing it in pulled good dense results down. Hybrid search helps when queries use the documents' own words. Here they rarely do.
- **Full-page context didn't improve answers.** Giving the LLM whole pages instead of chunks ("small-to-big") gave the same number of correct answers, ran 45% slower, and introduced distractor numbers. In one case it reported $9.9B (including an optional facility increase) instead of $8.4B.
- **The chunking gain didn't generalize.** Smaller chunks raised dev hit@5 from 35% to 45% but *lowered* test hit@5 from 24.4% to 21.8%. A 20-question dev set rewards lucky changes, and the held-out test set caught it.
- **Fusing the reranker with the retrieval order didn't improve answers.** The small reranker under-rates Markdown tables (for "3M capex FY2018" it pushed the cash-flow statement from rank 11 to 23), so I tried fusing its order with the retrieval order. Test hit@5 rose from 50.0% to 53.8%, but correct answers stayed at 44.9% and wrong answers rose from 14.1% to 17.9%. Not adopted; it's still available as `--rerank-mode fused`.
- **A larger reranker was impractical.** `bge-reranker-base` took 33 s per question and 2.5 GB RAM on a laptop CPU. `ms-marco-MiniLM-L-6` takes 4 s and still raised dev MRR from 32.7 to 46.2.

### Reading the numbers

- **More than a third of questions are declined, by design.** In finance a wrong number is worse than no number, so the prompt tells the model to decline when the sources don't support an answer. Most declines are retrieval misses: the right passage wasn't found.
- **Retrieval is the bottleneck.** When the evidence page is in the top 5, answers are mostly right. The one confidently wrong dev answer (Pfizer, $175M vs $77.78M) was *faithful to the wrong passage*: correct arithmetic on the wrong evidence. That's why faithfulness and correctness are measured separately.
- **Small samples.** 20 dev and 78 test questions give wide error bars. Treat differences of a few points as noise.
- **The test set is no longer untouched.** It was held back until the reranker step. The later experiments (headers, query rewriting, fused reranking) were also checked on it, and a change was kept only if dev agreed. A fresh question set would give the cleanest final number.

## How it works

```mermaid
flowchart LR
    Q[Question] --> F[Extract company + fiscal year<br/>rule-based]
    Q --> W[Rewrite in filing vocabulary<br/>gpt-oss-20b]
    F --> S[Dense search: question + rewrite<br/>bge-small + Chroma HNSW<br/>fused with RRF, top 30, filtered]
    W --> S
    S --> R[Cross-encoder rerank<br/>MiniLM-L6 → top 5]
    R --> G[Answer with citations<br/>gpt-oss-120b on Groq]
    G --> A[Cited answer<br/>or 'not found']

    subgraph Indexing [Indexing, offline]
        P[32 PDFs] --> M[PyMuPDF4LLM<br/>tables kept as Markdown]
        M --> C[400-token chunks<br/>tiny fragments merged<br/>+ company / filing / section header]
        C --> E[Embed + store<br/>12,208 chunks]
    end
    E -.-> S
```

- **Parsing:** PyMuPDF4LLM turns pages into Markdown, so financial tables keep their rows and column headers (about half the pages in a sample of filings contain tables).
- **Chunking:** 400-token chunks, measured with the embedding model's own tokenizer. Fragments under 100 tokens, typically headings orphaned from their tables, are merged into the next chunk.
- **Contextual headers:** each chunk starts with `[3M | 10-K | FY2018 | Consolidated Statement of Cash Flows]`: the company, filing and the nearest section heading (carried over from earlier pages, since statements continue across pages). A table row like `|Purchases of PP&E|(1,577)|` otherwise looks like every other cash-flow row in 32 filings. This was the largest single gain (test hit@5 33% → 47%).
- **Query rewriting:** a small LLM restates the question in the filing's words ("capex" → "Consolidated Statements of Cash Flows: Purchases of property, plant and equipment"). The rewrite is searched *alongside* the original question and the two result lists are fused, so a bad rewrite can't remove what the question alone would find.
- **Metadata filter:** the company and fiscal year are pulled out of the question with rules (company 96/98, year 88/98 correct). The year filter also accepts the year before, because forward-looking questions are answered by the previous year's filing.
- **Reranking:** retrieve wide with a fast bi-encoder, then re-score 30 candidates with a cross-encoder that reads the question and passage together.
- **Generation:** numbered sources, mandatory `[n]` citations, formulas shown for computed figures, and an exact "not found" reply when the answer isn't there.

## Evaluation harness

`python -m evals.run_eval --name my_run [--split test] [--filter auto] [--rerank 30] [--answers]`

| Layer | Metric | How |
|---|---|---|
| Retrieval | hit@k, MRR, page recall | Gold evidence pages, plus near-duplicate pages (≥90% token overlap) so a table repeated on another page still counts |
| Correctness | correct / partial / wrong / declined | Deterministic number matching (1% tolerance, unit scaling) first; Gemini judge otherwise; declines detected by rule |
| Faithfulness | % of claims supported | The answer is split into atomic claims and each is checked against the retrieved text, including arithmetic |
| Judge check | agreement with reference grades | 8 of 9 on hand-graded answers. The one miss: the judge was lenient on an incomplete list |

Every run saves its config, per-question results and summary to `results/`, and the dashboard reads them directly. LLM calls go through a SQLite cache, so re-running an experiment only pays for new calls.

## Run it locally

```bash
git clone https://github.com/Drishti84/FinRag.git && cd FinRag
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env                                  # add GROQ_API_KEY (and GOOGLE_API_KEY for the judges)
streamlit run app.py                                  # downloads the prebuilt index on first start
```

To rebuild everything from the PDFs: `python scripts/download_pdfs.py`, then `python -m finrag.ingest` (parsing, about 35 min on CPU), then `python -m finrag.index finrag_v2`.

## Repository layout

```
app.py, pages/            Streamlit chat UI and evaluation dashboard
src/finrag/               ingest (parse, chunk) · index (Chroma) · retrieve (dense, BM25, RRF, rerank)
                          query_filters · generate (prompt) · pipeline (LangChain LCEL) · llm_cache
evals/                    datasets (dev/test split) · retrieval metrics · judges · run_eval · validate_judge
results/                  every experiment run: config, per-question results, summary
scripts/                  data download, exploration notebooks-as-scripts, deploy build
```

## Stack

LangChain (LCEL) · ChromaDB · sentence-transformers (bge-small-en-v1.5, ms-marco-MiniLM-L-6-v2) · PyMuPDF4LLM · Groq (gpt-oss-120b) · Gemini (judge) · Streamlit + Altair · deployed on Streamlit Community Cloud, with the index hosted as a Hugging Face dataset. Runs entirely on free tiers and a laptop CPU.

## Limitations

- Covers 32 filings (the FinanceBench documents with at least 2 questions), not arbitrary uploads.
- Questions that need numbers from two different statements (e.g. the balance sheet *and* the income statement) often fail, because both pages must make the top 5.
- The live demo shares one free Groq quota (about 70 new questions per day). Example questions are cached and always work.

Data: [FinanceBench](https://github.com/patronus-ai/financebench) (Islam et al., 2023).
