"""Answer correctness: does our answer match FinanceBench's gold answer?

Three steps, cheapest first:
1. Abstention:   our answer is the exact "not found" sentence -> "abstained".
                 No judge call needed.
2. Number check: if the gold answer is a short number (e.g. "$1577.00",
                 "0.96", "8.70%"), look for a matching number in our answer
                 within 1% (also accepting thousand/million rescaling).
                 Deterministic, free, never "persuaded" by fluent text.
3. LLM judge:    everything else (and numbers step 2 couldn't confirm) goes
                 to Gemini with a rubric, returning a structured verdict.

Why the judge is a DIFFERENT model family (Gemini) from the generator
(gpt-oss on Groq): LLMs tend to rate text like their own more highly
("self-preference bias").
"""
import re
from functools import lru_cache
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from finrag import config
from finrag.generate import NOT_FOUND

Verdict = Literal["correct", "partially_correct", "incorrect", "abstained"]


# --- step 2: deterministic number match -----------------------------------

NUM = re.compile(r"\(?-?\$?\d[\d,]*\.?\d*\)?%?")


def parse_numbers(text: str) -> list[float]:
    text = re.sub(r"\[\d+\]", " ", text)  # citation markers like [2] are not figures
    out = []
    for m in NUM.findall(text):
        neg = m.startswith("(") and m.endswith(")") or m.lstrip("(").startswith("-")
        digits = re.sub(r"[^\d.]", "", m)
        if digits.count(".") > 1 or not re.search(r"\d", digits):
            continue
        v = float(digits.rstrip("."))
        out.append(-v if neg else v)
    return out


def gold_is_numeric(gold: str) -> bool:
    """Short answers that are basically a number, e.g. '$1577.00' or '0.96'."""
    return bool(parse_numbers(gold)) and len(gold.split()) <= 4


def numbers_match(gold: str, answer: str, tol: float = 0.01) -> bool:
    g = parse_numbers(gold)[0]
    for a in parse_numbers(answer):
        for scale in (1, 1e3, 1e-3, 1e6, 1e-6, 100, 0.01):  # $1.577B vs $1,577M; 0.25 vs 25%
            v = a * scale
            if g == 0 and v == 0 or g != 0 and abs(v - g) / abs(g) <= tol:
                return True
            if abs(abs(v) - abs(g)) / max(abs(g), 1e-9) <= tol:  # sign shown as "(1,577)"
                return True
    return False


# --- step 3: LLM judge ------------------------------------------------------

class Judgement(BaseModel):
    reasoning: str = Field(description="One or two sentences comparing the answer to the gold answer.")
    verdict: Literal["correct", "partially_correct", "incorrect"]


JUDGE_SYSTEM = """You grade answers to questions about company financial filings.
Compare the CANDIDATE answer with the GOLD answer written by a financial expert.

Rubric:
- correct: the candidate reaches the same conclusion / figure as the gold answer.
  Numbers may differ by rounding (about 1%) or units ($1.58B vs $1,577M). Extra
  correct detail is fine. Wording does not matter.
- partially_correct: the main point is right but a required part is missing or a
  secondary figure is wrong (e.g. names 2 of 3 drivers, or right figure, wrong year label).
- incorrect: wrong figure or conclusion, contradicts the gold answer, or answers a
  different question.
Judge ONLY against the gold answer and justification; do not use outside knowledge.
Write the reasoning first, then the verdict."""

JUDGE_HUMAN = """QUESTION:
{question}

GOLD ANSWER:
{gold}

GOLD JUSTIFICATION (how the expert got there):
{justification}

CANDIDATE ANSWER:
{answer}"""

JUDGE_PROMPT = ChatPromptTemplate.from_messages([("system", JUDGE_SYSTEM), ("human", JUDGE_HUMAN)])


@lru_cache
def get_judge():
    llm = ChatGoogleGenerativeAI(model=config.JUDGE_MODEL, max_retries=3)
    # with_structured_output: the model must return JSON matching Judgement,
    # parsed into the pydantic object. No regex on free text.
    return JUDGE_PROMPT | llm.with_structured_output(Judgement)


def judge_correctness(q: dict, answer: str) -> dict:
    if NOT_FOUND.lower() in answer.lower():
        return {"verdict": "abstained", "method": "rule", "reasoning": "Model abstained."}

    numeric = gold_is_numeric(q["answer"])
    if numeric and numbers_match(q["answer"], answer):
        return {"verdict": "correct", "method": "number_match",
                "reasoning": f"Gold number {q['answer']} found in answer."}

    j = get_judge().invoke({"question": q["question"], "gold": q["answer"],
                            "justification": q.get("justification") or "(none)",
                            "answer": answer})
    return {"verdict": j.verdict, "method": "llm_judge", "reasoning": j.reasoning}
