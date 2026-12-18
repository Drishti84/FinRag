"""Work out which filing a question is about: company + fiscal year.

Rule-based on purpose: free, instant, deterministic and easy to debug.
An LLM could do this too ("extract the company"), but it costs a call per
question and can fail in ways that are harder to test.

    extract_company("Roughly how many times has JnJ sold its inventory?")
        -> "Johnson & Johnson"
    extract_year("What drove gross margin change as of FY2022 for JnJ?")
        -> 2022
"""
import re

# Canonical company name (as stored in chunk metadata) -> ways people write it.
ALIASES = {
    "3M": [r"3m"],
    "AES Corporation": [r"aes"],
    "AMD": [r"amd", r"advanced micro devices"],
    "Activision Blizzard": [r"activision"],
    "Adobe": [r"adobe"],
    "Amazon": [r"amazon"],
    "Amcor": [r"amcor"],
    "American Express": [r"american express", r"amex"],
    "Best Buy": [r"best buy"],
    "Block": [r"Block(?:'s)?\b", r"square"],   # "block" is a common word: match the capitalised name only
    "Boeing": [r"boeing"],
    "CVS Health": [r"cvs"],
    "Corning": [r"corning"],
    "General Mills": [r"general mills"],
    "JPMorgan": [r"jpmorgan", r"jp morgan", r"jpm"],
    "Johnson & Johnson": [r"johnson\s*(?:&|and)\s*johnson", r"jnj", r"j&j"],
    "MGM Resorts": [r"mgm"],
    "PepsiCo": [r"pepsico", r"pepsi"],
    "Pfizer": [r"pfizer"],
    "Ulta Beauty": [r"ulta"],
    "Verizon": [r"verizon"],
}

_PATTERNS = []
for company, aliases in ALIASES.items():
    for a in aliases:
        case_sensitive = company == "Block" and a.startswith("Block")
        _PATTERNS.append((company, re.compile(rf"\b{a}\b" if not a.endswith(r"\b") else rf"\b{a}",
                                              0 if case_sensitive else re.IGNORECASE)))


def extract_company(question: str) -> str | None:
    """First company mentioned, or None (then we don't filter by company)."""
    hits = [(m.start(), c) for c, p in _PATTERNS for m in [p.search(question)] if m]
    return min(hits)[1] if hits else None


def extract_year(question: str) -> int | None:
    """The latest fiscal year the question asks about.

    'FY2022', 'FY22', 'FY 2021', 'FY2023Q1' count first; plain years like '2024'
    only if no FY-year appears, because 'As of FY2021, how much will they pay
    in 2024?' is answered by the FY2021 filing, not a 2024 one.
    """
    fy = [int(y) if len(y) == 4 else 2000 + int(y)
          for y in re.findall(r"\bFY\s?'?(\d{4}|\d{2})(?!\d)", question, re.IGNORECASE)]
    if fy:
        return max(fy)
    plain = [int(y) for y in re.findall(r"\b(20\d{2})\b", question)]
    return max(plain) if plain else None


def build_where(question: str, use_year: bool = True) -> dict | None:
    """A Chroma metadata filter from the question, or None if nothing was found.

    The year filter accepts the named year OR the year before: forward-looking
    questions ("What is Boeing forecasting for FY2023?") are answered by the
    previous year's filing. A too-strict filter silently removes the right
    filing, which guarantees a miss, so we err on the side of keeping it.
    """
    company = extract_company(question)
    year = extract_year(question) if use_year else None
    parts = ([{"company": company}] if company else []) + \
            ([{"doc_period": {"$in": [year, year - 1]}}] if year else [])
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else {"$and": parts}
