"""FinanceBench loading, subset selection and the dev/test split.

Run once on Day 1:  python -m evals.datasets
It writes data/questions/dev.jsonl and data/questions/test.jsonl.
"""
import json

import pandas as pd

from finrag import config


def load_financebench() -> pd.DataFrame:
    """All 150 FinanceBench questions as a DataFrame."""
    from datasets import load_dataset  # lazy: only needed to build the question sets
    return load_dataset(config.FINANCEBENCH_HF_ID, split="train").to_pandas()


def select_subset(df: pd.DataFrame, min_q: int = config.MIN_QUESTIONS_PER_DOC) -> pd.DataFrame:
    """Keep questions whose document has at least `min_q` questions.

    Indexing a 100-page PDF for one question is poor value; docs with
    several questions give more eval signal per page indexed.
    """
    counts = df["doc_name"].value_counts()
    keep = counts[counts >= min_q].index
    return df[df["doc_name"].isin(keep)].reset_index(drop=True)


def split_dev_test(df: pd.DataFrame, dev_size: int = config.DEV_SIZE,
                   seed: int = config.SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split: dev keeps the same mix of question types as test.

    Dev = questions we look at while tuning. Test = touched only to report
    final numbers, so we can't overfit to it.
    """
    frac = dev_size / len(df)
    dev = (df.groupby("question_type", group_keys=False)
             .sample(frac=frac, random_state=seed))
    test = df.drop(dev.index)
    return dev.reset_index(drop=True), test.reset_index(drop=True)


def to_record(row: pd.Series) -> dict:
    """Slim a FinanceBench row down to what our evals need."""
    return {
        "id": row["financebench_id"],
        "company": row["company"],
        "doc_name": row["doc_name"],
        "doc_type": row["doc_type"],
        "doc_period": int(row["doc_period"]),
        "question_type": row["question_type"],
        "question_reasoning": row["question_reasoning"],
        "question": row["question"],
        "answer": row["answer"],
        "justification": row["justification"],
        "evidence": [
            {"page": int(e["evidence_page_num"]), "text": e["evidence_text"]}
            for e in row["evidence"]
        ],
    }


def write_jsonl(df: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            f.write(json.dumps(to_record(row), ensure_ascii=False) + "\n")


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def subset_doc_names() -> list[str]:
    """Documents we need to download and index."""
    names = set()
    for split in ("dev", "test"):
        names |= {q["doc_name"] for q in read_jsonl(config.QUESTIONS_DIR / f"{split}.jsonl")}
    return sorted(names)


if __name__ == "__main__":
    full = load_financebench()
    sub = select_subset(full)
    dev, test = split_dev_test(sub)
    write_jsonl(dev, config.QUESTIONS_DIR / "dev.jsonl")
    write_jsonl(test, config.QUESTIONS_DIR / "test.jsonl")

    print(f"Full: {len(full)} questions, {full.doc_name.nunique()} docs")
    print(f"Subset: {len(sub)} questions, {sub.doc_name.nunique()} docs, "
          f"{sub.company.nunique()} companies")
    print(f"Dev: {len(dev)}  Test: {len(test)}")
    print("\nQuestion types (dev / test):")
    print(pd.concat([dev.question_type.value_counts().rename("dev"),
                     test.question_type.value_counts().rename("test")], axis=1))
