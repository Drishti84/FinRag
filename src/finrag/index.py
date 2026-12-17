"""Indexing pipeline, steps 3-4: embed chunks and store them in Chroma.

Run:  python -m finrag.index     # ~20 min on a laptop CPU, resumable

Chroma keeps three things per chunk: the vector (for search), the text
(to give back to the LLM), and the metadata (for filters and citations).
It persists to data/index/ as a SQLite file plus HNSW index files.
"""
import time

from langchain_chroma import Chroma
from langchain_core.documents import Document

from finrag import config
from finrag.embeddings import get_embeddings


def chunk_id(c: Document) -> str:
    """Stable id like '3M_2018_10K:p59:c2'. Same input -> same id, so a
    re-run can tell which chunks are already stored and skip them."""
    m = c.metadata
    return f"{m['doc_name']}:p{m['page']}:c{m['chunk']}"


def get_vectorstore(collection: str = config.COLLECTION) -> Chroma:
    """Open (or create) a persisted Chroma collection.

    Different chunking experiments live in different collections of the
    same database (e.g. "finrag", "finrag_v2"), so they can be compared.
    """
    return Chroma(
        collection_name=collection,
        embedding_function=get_embeddings(),
        persist_directory=str(config.INDEX_DIR),
        # Distance for the HNSW graph. Vectors are normalized, so cosine
        # distance = 1 - dot product.
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_index(collection: str = config.COLLECTION, batch_size: int = 256) -> Chroma:
    from finrag.ingest import load_all, split_documents

    params = config.INDEX_VARIANTS[collection]
    print(f"building '{collection}' with {params}", flush=True)
    chunks = [c for c in split_documents(load_all(), **params)
              if len(c.page_content.strip()) >= config.MIN_CHUNK_CHARS]
    vs = get_vectorstore(collection)

    existing = set(vs.get(include=[])["ids"])
    todo = [c for c in chunks if chunk_id(c) not in existing]
    print(f"{len(chunks)} chunks total, {len(existing)} already indexed, "
          f"{len(todo)} to embed", flush=True)

    start = time.perf_counter()
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        vs.add_documents(batch, ids=[chunk_id(c) for c in batch])
        done = i + len(batch)
        rate = done / (time.perf_counter() - start)
        eta = (len(todo) - done) / rate / 60
        print(f"  {done}/{len(todo)}  ({rate:.0f} chunks/s, ~{eta:.0f} min left)", flush=True)

    print(f"Index ready: {vs._collection.count()} chunks in {config.INDEX_DIR}")
    return vs


if __name__ == "__main__":
    import sys

    build_index(sys.argv[1] if len(sys.argv) > 1 else config.COLLECTION)
