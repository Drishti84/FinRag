"""Retrieval: dense (vectors), sparse (BM25 keywords), and hybrid (both, fused).

Dense search matches MEANING: "capex" ~ "purchases of property and equipment".
It is weak on exact tokens: numbers, rare names, line-item labels.
BM25 matches WORDS: great for "PP&E", "EBITDAR", "Upjohn", weak on synonyms.
Hybrid runs both and merges the two ranked lists with Reciprocal Rank Fusion.

BM25 and RRF are written out here (not imported) so the internals are visible.
"""
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from langchain_core.documents import Document

from finrag import config
from finrag.embeddings import get_embeddings
from finrag.index import get_vectorstore

STOPWORDS = set("""a an and are as at be by did do does for from has have how in is it its
of on or that the their this to was were what when which who why will with""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers; '1,577' -> '1577' so figures match either way.
    'FY2018' / 'FY18' -> '2018': questions say FY2018, filings print 2018."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    text = re.sub(r"\bfy\s?(20\d{2})", r"\1", text)
    text = re.sub(r"\bfy\s?(\d{2})\b", r"20\1", text)
    return [t for t in re.findall(r"[a-z0-9&]+(?:\.\d+)?", text) if t not in STOPWORDS]


# --- the corpus: every chunk of one Chroma collection, loaded once ---------

class Corpus:
    def __init__(self, collection: str):
        data = get_vectorstore(collection).get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.docs = [Document(page_content=t, metadata=m, id=i)
                     for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])]
        self.pos = {i: n for n, i in enumerate(self.ids)}
        # BM25 is built lazily on first use: the default (dense) mode never needs it.

    # --- BM25 ------------------------------------------------------------
    #
    # score(q, d) = sum over query terms t of
    #     IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * len(d) / avg_len))
    #
    # IDF(t)  = log(1 + (N - df + 0.5) / (df + 0.5)): rare terms count more
    #           ("EBITDAR" in 30 chunks beats "revenue" in 5,000).
    # tf part = more occurrences help, but with diminishing returns (k1 caps it).
    # b       = long chunks get penalised, so they don't win just by having more words.
    K1, B = 1.5, 0.75

    def _build_bm25(self):
        toks = [tokenize(d.page_content) for d in self.docs]
        self.doc_len = [len(t) for t in toks]
        self.avg_len = sum(self.doc_len) / len(toks)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)  # term -> [(doc, tf)]
        for n, t in enumerate(toks):
            for term, tf in Counter(t).items():
                self.postings[term].append((n, tf))
        N = len(toks)
        self.idf = {term: math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5))
                    for term, p in self.postings.items()}

    def bm25(self, query: str, k: int, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        if not hasattr(self, "postings"):
            self._build_bm25()
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            for n, tf in self.postings.get(term, ()):
                if allowed is not None and n not in allowed:
                    continue
                norm = self.K1 * (1 - self.B + self.B * self.doc_len[n] / self.avg_len)
                scores[n] += self.idf[term] * tf * (self.K1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

    # --- metadata filter, same syntax as Chroma's `where` -------------------
    def matching(self, where: dict | None) -> set[int] | None:
        if not where:
            return None
        return {n for n, d in enumerate(self.docs) if _match(d.metadata, where)}


def _match(meta: dict, where: dict) -> bool:
    if "$and" in where:
        return all(_match(meta, w) for w in where["$and"])
    (key, cond), = where.items()
    if isinstance(cond, dict) and "$in" in cond:
        return meta.get(key) in cond["$in"]
    return meta.get(key) == cond


@lru_cache
def get_corpus(collection: str = config.COLLECTION) -> Corpus:
    return Corpus(collection)


# --- dense search ---------------------------------------------------------

def dense(query: str, k: int, where: dict | None, collection: str) -> list[tuple[int, float]]:
    corpus = get_corpus(collection)
    res = get_vectorstore(collection)._collection.query(
        query_embeddings=[get_embeddings().embed_query(query)], n_results=k, where=where)
    # Chroma returns cosine DISTANCE (lower = closer); turn into similarity.
    return [(corpus.pos[i], 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


# --- Reciprocal Rank Fusion -----------------------------------------------
#
# RRF(d) = sum over ranked lists of 1 / (c + rank of d in that list), c = 60.
# It uses RANKS, not scores: BM25 scores (0..30+) and cosine similarities
# (0..1) live on different scales, so adding them directly would let BM25
# dominate. A document ranked well by BOTH lists rises to the top. c dampens
# the gap between rank 1 and rank 2 so one list can't overrule the other.
RRF_C = 60


def rrf(*ranked_lists: list[tuple[int, float]]) -> list[tuple[int, float]]:
    fused: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (n, _) in enumerate(ranked, 1):
            fused[n] += 1 / (RRF_C + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


# --- the one function the pipeline and evals call ---------------------------

def search(query: str, k: int = 10, mode: str = "hybrid", where: dict | None = None,
           collection: str = config.COLLECTION, pool: int = 50,
           also: tuple[str, ...] = ()) -> list[tuple[Document, float]]:
    """Ranked (Document, score) pairs. mode: 'dense' | 'bm25' | 'hybrid'.

    also: extra phrasings of the query (e.g. an LLM rewrite). Each is searched
    separately and all lists are fused with RRF (multi-query retrieval).
    """
    corpus = get_corpus(collection)
    if mode == "dense" and also:
        ranked = rrf(*[dense(q, pool, where, collection) for q in (query, *also)])
    elif mode == "dense":
        ranked = dense(query, k, where, collection)
    elif mode == "bm25":
        ranked = corpus.bm25(query, k, corpus.matching(where))
    elif mode == "hybrid":
        ranked = rrf(dense(query, pool, where, collection),
                     corpus.bm25(query, pool, corpus.matching(where)))
    else:
        raise ValueError(mode)
    return [(corpus.docs[n], s) for n, s in ranked[:k]]


# --- reranking: a cross-encoder re-scores the top candidates ----------------
#
# Bi-encoder (our embedding model): question and chunk are embedded
# SEPARATELY, then compared with one dot product. Fast (chunk vectors are
# precomputed), but the two texts never "see" each other.
# Cross-encoder (reranker): question + chunk go through the transformer
# TOGETHER as one input, "[CLS] question [SEP] chunk [SEP]", and attention
# runs across both, so it can check "does THIS chunk answer THIS question?"
# word by word. Far more accurate, but nothing can be precomputed: one full
# forward pass per (question, chunk) pair. 12,000 chunks per query is too
# slow; 30 candidates is ~1-3 s on CPU. Hence: retrieve wide, rerank narrow.
# bge-reranker-base was 33 s/question and 2.5 GB RAM on this laptop (CPU);
# MiniLM-L6 (22M params) is 4 s and ~0.15 GB.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device="cpu", max_length=512)


def rerank(query: str, hits: list[tuple[Document, float]], k: int) -> list[tuple[Document, float]]:
    scores = get_reranker().predict([(query, d.page_content) for d, _ in hits], batch_size=8)
    order = sorted(range(len(hits)), key=lambda i: -scores[i])
    # Raw scores are logits (-10..10); a sigmoid maps them to 0..1 "relevance"
    # without changing the order.
    return [(hits[i][0], 1 / (1 + math.exp(-float(scores[i])))) for i in order[:k]]


# --- small-to-big: search with chunks, read with pages -----------------------
#
# Small chunks match precisely (one topic per vector), but a chunk can cut a
# table in half: 3M's capex line sat in the chunk BELOW the one we retrieved,
# on the same page. So after ranking chunks, hand the LLM the full page each
# top chunk came from (deduplicated, in rank order). Pages average ~860 tokens.

@lru_cache(maxsize=64)
def _pages(doc_name: str) -> dict[int, str]:
    from finrag.ingest import parse_markdown
    return dict(parse_markdown(doc_name))


def expand_to_pages(hits: list[tuple[Document, float]], max_pages: int) -> list[Document]:
    out, seen = [], set()
    for d, _ in hits:
        key = (d.metadata["doc_name"], d.metadata["page"])
        if key in seen:
            continue
        seen.add(key)
        meta = {k: v for k, v in d.metadata.items() if k != "chunk"}
        out.append(Document(page_content=_pages(key[0])[key[1]], metadata=meta))
        if len(out) == max_pages:
            break
    return out


def rerank_fused(query: str, hits: list[tuple[Document, float]], k: int) -> list[tuple[Document, float]]:
    """Fuse the retrieval order with the cross-encoder's order (RRF).

    MiniLM was trained on web passages (MS MARCO) and under-rates Markdown
    tables, which is where financial figures live: for "3M capex FY2018" it
    moved the cash-flow statement from rank 11 to 23. Fusing keeps a chunk
    that retrieval likes in contention even when the reranker doesn't.
    """
    reranked = rerank(query, hits, len(hits))
    pos = {id(d): n for n, (d, _) in enumerate(hits)}
    by_retrieval = [(pos[id(d)], 0.0) for d, _ in hits]
    by_reranker = [(pos[id(d)], s) for d, s in reranked]
    fused = rrf(by_retrieval, by_reranker)
    return [(hits[n][0], s) for n, s in fused[:k]]
