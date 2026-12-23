"""Indexing pipeline, step 1: load PDFs into LangChain Documents.

One Document per PDF page. Every Document carries metadata that later
lets us (a) cite the page, (b) filter by company/year, and (c) score
retrieval against FinanceBench's evidence pages.

Two parsers (config.PARSER):
- "plain":    PyMuPDF get_text(). Fast, but a table comes out one cell per
              line, so "5,363" loses its row label and its year.
- "markdown": pymupdf4llm. Tables become markdown rows
              (| Purchases of PP&E | (1,577) | (1,373) |). ~0.7 s/page, so we
              parse once and cache to data/processed/<doc>.jsonl.

Page numbers: `page` is always 0-based, matching PyMuPDF and FinanceBench's
evidence_page_num (verified in scripts/verify_pages.py). pymupdf4llm counts
from 1, so we convert. The UI shows page + 1 to humans.

Run:  python -m finrag.ingest          # parse + cache every filing (resumable)
"""
import json
import re
from functools import lru_cache

from langchain_core.documents import Document

from evals.datasets import read_jsonl
from finrag import config


@lru_cache
def doc_catalog() -> dict[str, dict]:
    """doc_name -> {company, doc_type, doc_period}, taken from our questions."""
    catalog = {}
    for split in ("dev", "test"):
        for q in read_jsonl(config.QUESTIONS_DIR / f"{split}.jsonl"):
            catalog[q["doc_name"]] = {
                "company": q["company"],
                "doc_type": q["doc_type"],
                "doc_period": q["doc_period"],
            }
    return catalog


# --- parsers: PDF -> list of (page_index, text) ---------------------------

def parse_plain(doc_name: str) -> list[tuple[int, str]]:
    import pymupdf  # lazy: the app never parses PDFs
    with pymupdf.open(config.RAW_PDF_DIR / f"{doc_name}.pdf") as pdf:
        return [(page.number, page.get_text()) for page in pdf]


def cache_path(doc_name: str):
    return config.PARSED_DIR / f"{doc_name}.jsonl"


def parse_markdown(doc_name: str) -> list[tuple[int, str]]:
    """Markdown per page, from cache if present, else parse and cache."""
    path = cache_path(doc_name)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return [(r["page"], r["text"]) for r in map(json.loads, f)]

    import pymupdf4llm  # slow import; only needed when actually parsing

    chunks = pymupdf4llm.to_markdown(
        str(config.RAW_PDF_DIR / f"{doc_name}.pdf"),
        page_chunks=True, show_progress=False,
    )
    pages = [(c["metadata"]["page_number"] - 1, c["text"]) for c in chunks]  # 1-based -> 0-based

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")  # write then rename: a crash never leaves half a cache
    with open(tmp, "w", encoding="utf-8") as f:
        for page, text in pages:
            f.write(json.dumps({"page": page, "text": text}, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return pages


PARSERS = {"plain": parse_plain, "markdown": parse_markdown}


# --- loader: the LangChain-facing part -------------------------------------

def load_pdf(doc_name: str, parser: str = config.PARSER) -> list[Document]:
    """Load one filing: a list of Documents, one per page, with metadata.

    A LangChain "loader" is just: file in, list[Document] out. We write our
    own instead of langchain-community's PyMuPDFLoader (that package is being
    sunset), and keep only the metadata we actually use.
    """
    info = doc_catalog()[doc_name]
    pages = PARSERS[parser](doc_name)
    return [
        Document(
            page_content=text,
            metadata={
                "doc_name": doc_name,
                "company": info["company"],
                "doc_type": info["doc_type"],
                "doc_period": info["doc_period"],
                "page": page,                 # 0-based
                "total_pages": len(pages),
            },
        )
        for page, text in pages
    ]


def load_all(parser: str = config.PARSER) -> list[Document]:
    """Every page of every filing in the subset."""
    docs = []
    for name in sorted(doc_catalog()):
        docs.extend(load_pdf(name, parser))
    return docs


# --- step 2: split pages into chunks ----------------------------------------

@lru_cache
def get_splitter(chunk_size: int = config.CHUNK_SIZE,
                 chunk_overlap: int = config.CHUNK_OVERLAP):
    """A splitter that measures length in the embedding model's tokens.

    RecursiveCharacterTextSplitter tries separators in order: paragraph
    break, line break, space, then single characters. It splits on the
    coarsest one that gets every piece under chunk_size, so it keeps
    paragraphs, and markdown table rows (one per line), whole when it can.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.EMBED_MODEL)
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
    )


MODEL_MAX_TOKENS = 510   # bge reads 512 incl. [CLS] and [SEP]


def merge_small_chunks(chunks: list[Document], merge_under: int, count) -> list[Document]:
    """Fold chunks shorter than `merge_under` tokens into the next chunk of the
    same page (or the previous one, if it is the page's last chunk).

    Why: the splitter cuts at blank lines, so a heading above a big table
    ("Consolidated Statement of Cash Flows, PepsiCo") becomes its own ~40-token
    chunk. Its vector is mostly "PepsiCo", so it outranks real content for
    every PepsiCo question (a "hub" chunk), while the table loses its title.
    Merging fixes both. A merge is skipped if it would exceed the model limit.
    """
    out: list[Document] = []
    carry = ""
    for i, c in enumerate(chunks):
        text = (carry + "\n\n" + c.page_content) if carry else c.page_content
        carry = ""
        nxt = chunks[i + 1] if i + 1 < len(chunks) else None
        same_page_next = nxt is not None and (nxt.metadata["doc_name"], nxt.metadata["page"]) == \
            (c.metadata["doc_name"], c.metadata["page"])
        n = count(text)
        if n < merge_under and same_page_next and n + count(nxt.page_content) <= MODEL_MAX_TOKENS:
            carry = text                                   # prepend to the next chunk
            continue
        prev = out[-1] if out else None
        if (n < merge_under and not same_page_next and prev is not None
                and (prev.metadata["doc_name"], prev.metadata["page"]) ==
                    (c.metadata["doc_name"], c.metadata["page"])
                and count(prev.page_content) + n <= MODEL_MAX_TOKENS):
            prev.page_content += "\n\n" + text             # append to the previous chunk
            continue
        out.append(Document(page_content=text, metadata=dict(c.metadata)))
    return out


# --- contextual chunk headers ------------------------------------------------
#
# A chunk like "|Purchases of PP&E|(1,577)|(1,373)|..." doesn't say which
# company, filing or statement it belongs to; on its own its embedding looks
# like every other cash-flow row in 32 filings. Prepending
#   [3M | 10-K | FY2018 | Consolidated Statement of Cash Flows]
# puts that context into the vector (and in front of the reranker and LLM).
# The section is the last Markdown heading above the chunk, carried over from
# earlier pages because statements often continue onto the next page.

_HEADING = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


def _clean_heading(h: str) -> str:
    h = re.sub(r"<[^>]+>|[*_`]", "", h)
    return re.sub(r"\s+", " ", h).strip()[:120]


def add_context_headers(chunks: list[Document], pages: list[Document]) -> list[Document]:
    headings: dict[tuple, list[tuple[int, str]]] = {}
    for p in pages:
        key = (p.metadata["doc_name"], p.metadata["page"])
        headings[key] = [(m.start(), _clean_heading(m.group(1))) for m in _HEADING.finditer(p.page_content)
                         if _clean_heading(m.group(1)) and _clean_heading(m.group(1)) != "Table of Contents"]
    page_text = {(p.metadata["doc_name"], p.metadata["page"]): p.page_content for p in pages}
    carry: dict[str, str] = {}          # doc -> last heading seen on an earlier page
    last_page: dict[str, int] = {}
    for c in sorted(chunks, key=lambda c: (c.metadata["doc_name"], c.metadata["page"])):
        doc, page = c.metadata["doc_name"], c.metadata["page"]
        if last_page.get(doc) != page:  # new page: carry over the previous page's last heading
            prev = headings.get((doc, last_page.get(doc, -1)), [])
            if prev:
                carry[doc] = prev[-1][1]
            last_page[doc] = page
        pos = page_text[(doc, page)].find(c.page_content[:80])
        # a heading in the first ~300 characters of the chunk names it too
        above = [h for start, h in headings.get((doc, page), []) if pos < 0 or start <= pos + 300]
        section = above[-1] if above else carry.get(doc, "")
        m = c.metadata
        dtype = {"10k": "10-K", "10q": "10-Q", "8k": "8-K"}.get(m["doc_type"], m["doc_type"].upper())
        tag = " | ".join(x for x in (m["company"], dtype, f"FY{m['doc_period']}", section) if x)
        c.page_content = f"[{tag}]\n{c.page_content}"
    return chunks


def split_documents(pages: list[Document], chunk_size: int = config.CHUNK_SIZE,
                    chunk_overlap: int = config.CHUNK_OVERLAP,
                    merge_under: int = 0, headers: bool = False) -> list[Document]:
    """Split page Documents into chunk Documents.

    We split each page on its own, so a chunk never spans two pages and its
    `page` metadata (copied from the page) is always exact for citations.
    merge_under > 0 folds tiny chunks into their neighbours (see above).
    """
    splitter = get_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(pages)
    if merge_under:
        chunks = merge_small_chunks(chunks, merge_under, splitter._length_function)
    # Number the chunks within each page; handy for stable ids and debugging.
    counter: dict[tuple, int] = {}
    for c in chunks:
        key = (c.metadata["doc_name"], c.metadata["page"])
        c.metadata["chunk"] = counter.get(key, 0)
        counter[key] = c.metadata["chunk"] + 1
    chunks = [c for c in chunks if c.page_content.strip()]
    return add_context_headers(chunks, pages) if headers else chunks


if __name__ == "__main__":
    import time

    names = sorted(doc_catalog())
    start = time.perf_counter()
    for i, name in enumerate(names, 1):
        cached = cache_path(name).exists()
        t = time.perf_counter()
        n = len(parse_markdown(name))
        status = "cached" if cached else f"{time.perf_counter() - t:.0f}s"
        print(f"[{i}/{len(names)}] {name}: {n} pages ({status})", flush=True)

    docs = load_all("markdown")
    chars = sum(len(d.page_content) for d in docs)
    print(f"\nDone in {(time.perf_counter() - start) / 60:.1f} min: {len(docs)} pages, "
          f"{chars / 1e6:.1f}M characters (~{chars / 4 / 1e6:.1f}M tokens)")
