"""Embedding model: text -> 384-dim vector.

normalize_embeddings=True scales every vector to length 1. Then cosine
similarity is just a dot product, which is what vector stores compute fast.
"""
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from finrag import config


@lru_cache
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the model once per process (~130 MB download on first use)."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
