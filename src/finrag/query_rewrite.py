"""Query rewriting: restate a question in the filing's own vocabulary.

Questions and filings use different words: "capex" vs "Purchases of property,
plant and equipment", "DPO" vs "Accounts payable" + "Cost of sales". Embeddings
bridge some of that gap. A small LLM that knows how financial statements are
laid out bridges more: it names the statement and the line items to look for.

    rewrite("What is 3M's FY2018 capex?")
    -> "3M FY2018 Consolidated Statement of Cash Flows, investing activities:
        Purchases of property, plant and equipment (PP&E)"

The rewrite is ADDED to the search (multi-query + RRF), never a replacement,
so a poor rewrite can't remove what the original question would have found.
"""
from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

REWRITE_MODEL = "openai/gpt-oss-20b"   # Groq; its own daily quota, separate from the generator's

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You rewrite questions about a company's SEC filing (10-K, 10-Q, 8-K, earnings release) "
     "into a search query that matches the filing's own wording.\n"
     "- Name the statement or section that holds the answer, e.g. Consolidated Statements of "
     "Cash Flows, Consolidated Balance Sheets, Consolidated Statements of Income, segment "
     "information, Legal Proceedings, Risk Factors, Management's Discussion and Analysis.\n"
     "- Use line items as filings print them, e.g. capex -> 'Purchases of property, plant and "
     "equipment'; DPO -> 'Accounts payable' and 'Cost of sales'; fixed assets -> 'Property, "
     "plant and equipment, net'; revenue -> 'Net sales' or 'Total revenues'.\n"
     "- If a ratio needs figures from several statements, name each statement and line item.\n"
     "- Keep the company name and fiscal year.\n"
     "Reply with the query only: one line, at most 40 words."),
    ("human", "{question}"),
])


@lru_cache
def get_rewriter():
    from langchain_groq import ChatGroq
    llm = ChatGroq(model=REWRITE_MODEL, temperature=0, max_retries=3, timeout=60,
                   reasoning_effort="low")
    return PROMPT | llm | StrOutputParser()


def rewrite(question: str) -> str:
    return " ".join(get_rewriter().invoke({"question": question}).split())
