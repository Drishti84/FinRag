"""A disk cache for every LLM call, so the same prompt is never paid for twice.

LangChain checks a global cache before each model call. The key is
(prompt, llm_string): the exact messages plus the model's settings
(model name, temperature, ...). Same prompt + same model = cache hit,
returned instantly, no API call, no rate limit used.

langchain-community's SQLiteCache does this but that package is being
sunset, so here is the whole idea in ~30 lines on Python's built-in sqlite3.

Usage:  from finrag.llm_cache import enable_cache; enable_cache()
"""
import json
import sqlite3
import threading

from langchain_core.caches import BaseCache
from langchain_core.globals import set_llm_cache
from langchain_core.load import dumps, loads

from finrag import config

CACHE_PATH = config.DATA_DIR / "cache" / "llm_cache.sqlite"


# Settings that change HOW a call is made, not WHAT the model answers. They
# are stripped from the key so e.g. adding a timeout keeps old cache entries.
TRANSPORT_FIELDS = ("timeout", "request_timeout")


def cache_key(llm_string: str) -> str:
    head, sep, tail = llm_string.partition("---")
    try:
        spec = json.loads(head)
    except ValueError:
        return llm_string
    for f in TRANSPORT_FIELDS:
        spec.get("kwargs", {}).pop(f, None)
    return json.dumps(spec, sort_keys=True) + sep + tail


class DiskCache(BaseCache):
    def __init__(self, path=CACHE_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute("CREATE TABLE IF NOT EXISTS cache "
                         "(prompt TEXT, llm TEXT, value TEXT, PRIMARY KEY (prompt, llm))")
        self.hits = self.misses = 0

    def lookup(self, prompt: str, llm_string: str):
        llm_string = cache_key(llm_string)
        with self._lock:
            row = self._db.execute("SELECT value FROM cache WHERE prompt=? AND llm=?",
                                   (prompt, llm_string)).fetchone()
        if row:
            self.hits += 1
            return loads(row[0])          # list[Generation]
        self.misses += 1
        return None

    def update(self, prompt: str, llm_string: str, return_val) -> None:
        llm_string = cache_key(llm_string)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)",
                             (prompt, llm_string, dumps(return_val)))
            self._db.commit()

    def clear(self, **kwargs) -> None:
        with self._lock:
            self._db.execute("DELETE FROM cache")
            self._db.commit()


def enable_cache() -> DiskCache:
    cache = DiskCache()
    set_llm_cache(cache)
    return cache
