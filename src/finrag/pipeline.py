"""The full query pipeline as one LangChain LCEL chain.

    question
      -> retriever (Chroma, top-k)          -> docs
      -> format_context(docs)               -> numbered sources text
      -> PROMPT.format(context, question)   -> chat messages
      -> LLM (Groq)                         -> AIMessage
      -> StrOutputParser                    -> answer string

LCEL ("LangChain Expression Language") joins steps with `|`: the output of
the left step is the input of the right one. Every step is a "Runnable",
so the whole chain has the same .invoke() / .batch() / .stream() methods
as each part.

Run:  python -m finrag.pipeline "What was 3M's capital expenditure in FY2018?"
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from finrag import config
from finrag.generate import PROMPT, format_context, get_llm, source_label
from finrag.index import get_vectorstore

TOP_K = 5


def get_retriever(k: int = TOP_K, filter: dict | None = None):
    """Chroma wrapped as a Runnable: question string in, list[Document] out."""
    search_kwargs = {"k": k}
    if filter:
        search_kwargs["filter"] = filter
    return get_vectorstore().as_retriever(search_kwargs=search_kwargs)


def build_answer_chain():
    """{"question": str, "docs": list[Document]} -> answer string.

    The generation half on its own, so evals can reuse chunks they already
    retrieved instead of searching twice.
    """
    return (
        RunnableLambda(lambda x: {"context": format_context(x["docs"]),
                                  "question": x["question"]})
        | PROMPT
        | get_llm()
        | StrOutputParser()
    )


def build_chain(k: int = TOP_K, filter: dict | None = None):
    """Returns a Runnable: {"question": str} -> {"question", "docs", "answer"}.

    We keep the retrieved docs in the output (not just the answer) because
    citations and every eval metric need to know what was retrieved.
    """
    retriever = get_retriever(k, filter)
    answer_chain = build_answer_chain()

    return (
        RunnablePassthrough.assign(docs=lambda x: retriever.invoke(x["question"]))
        | RunnablePassthrough.assign(answer=answer_chain)
    )


def ask(question: str, k: int = TOP_K, filter: dict | None = None) -> dict:
    return build_chain(k, filter).invoke({"question": question})


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What was 3M's capital expenditure in FY2018?"
    out = ask(q)
    print(out["answer"], "\n\nSources:")
    for i, d in enumerate(out["docs"], 1):
        print(f"  [{i}] {source_label(d)}")
