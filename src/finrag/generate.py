"""Query pipeline, generation half: the prompt and the LLM.

The prompt does four jobs:
1. Grounding:   answer ONLY from the numbered sources below.
2. Citations:   cite sources as [1], [2] so every claim is traceable.
3. Abstention:  say so when the sources don't contain the answer,
                instead of guessing (anti-hallucination).
4. Arithmetic:  show the working for computed figures (ratios, growth).
"""
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from finrag import config

NOT_FOUND = "The provided filings do not contain enough information to answer this."

SYSTEM = f"""You are a financial analyst assistant answering questions about SEC filings.

Rules:
- Use ONLY the numbered sources provided. Do not use outside knowledge.
- Cite every fact with its source number in square brackets, e.g. [2].
- Tables are in markdown; read the column headers to match each number to its year.
- If a figure must be computed (ratio, margin, growth), show the inputs and the formula.
- If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise: lead with the answer, then a short justification."""

HUMAN = """Sources:
{context}

Question: {question}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])


def source_label(doc: Document) -> str:
    """Human-readable citation. Pages are stored 0-based; people count from 1."""
    m = doc.metadata
    return f"{m['company']} {m['doc_type'].upper()} {m['doc_period']}, page {m['page'] + 1}"


def format_context(docs: list[Document]) -> str:
    """Number each chunk so the model can cite it as [n]."""
    return "\n\n".join(
        f"[{i}] ({source_label(d)})\n{d.page_content.strip()}"
        for i, d in enumerate(docs, 1)
    )


@lru_cache
def get_llm() -> ChatGroq:
    # temperature=0: the most likely token every time, so runs are as
    # repeatable as the API allows. Evals need that.
    return ChatGroq(model=config.GENERATOR_MODEL, temperature=0, max_retries=3, timeout=90)
