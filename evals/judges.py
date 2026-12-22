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
    llm = ChatGoogleGenerativeAI(model=config.JUDGE_MODEL, max_retries=3, timeout=90)
    # with_structured_output: the model must return JSON matching Judgement,
    # parsed into the pydantic object. No regex on free text.
    return JUDGE_PROMPT | llm.with_structured_output(Judgement)


# --- faithfulness: is every claim backed by the retrieved sources? --------
#
# Correctness compares the answer with the GOLD answer.
# Faithfulness compares the answer with the CONTEXT the model was given.
# They are independent:
#   faithful + correct     good retrieval, good generation
#   faithful + incorrect   retrieval fed wrong evidence; model used it honestly
#   unfaithful + correct   model used outside knowledge (lucky, not grounded)
#   unfaithful + incorrect hallucination
# Method (the same idea RAGAS uses): split the answer into atomic claims, then
# check each claim against the sources. Score = supported / total claims.

class Claim(BaseModel):
    claim: str = Field(description="One atomic factual statement from the answer.")
    status: Literal["supported", "not_supported"] = Field(
        description="supported = stated in, or correctly computed from, the sources.")
    source: int | None = Field(default=None, description="Source number that supports it, if any.")


class FaithfulnessResult(BaseModel):
    claims: list[Claim]


FAITH_SYSTEM = """You check whether an answer is grounded in its sources.

1. Split the ANSWER into atomic factual claims: each figure, fact or conclusion is
   one claim. Skip citations, hedges and restatements of the question.
2. For each claim decide:
   - supported: the sources state it, or it follows by correct arithmetic from
     figures in the sources (check the arithmetic yourself).
   - not_supported: absent from the sources, contradicts them, or the arithmetic
     is wrong.
Use ONLY the sources, never your own knowledge, even if the claim is true."""

FAITH_HUMAN = """SOURCES:
{context}

ANSWER:
{answer}"""

FAITH_PROMPT = ChatPromptTemplate.from_messages([("system", FAITH_SYSTEM), ("human", FAITH_HUMAN)])


@lru_cache
def get_faithfulness_judge():
    llm = ChatGoogleGenerativeAI(model=config.JUDGE_MODEL, max_retries=3, timeout=90)
    return FAITH_PROMPT | llm.with_structured_output(FaithfulnessResult)


def judge_faithfulness(context: str, answer: str) -> dict | None:
    """None for abstentions: an answer with no claims has nothing to check."""
    if NOT_FOUND.lower() in answer.lower():
        return None
    result = get_faithfulness_judge().invoke({"context": context, "answer": answer})
    claims = [c.model_dump() for c in result.claims]
    supported = sum(c["status"] == "supported" for c in claims)
    return {"score": supported / len(claims) if claims else 1.0,
            "n_claims": len(claims), "n_supported": supported, "claims": claims}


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
