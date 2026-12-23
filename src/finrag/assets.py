"""Fetch the search index and answer cache on first start, if they're missing.

The index (~150 MB) is too big for a normal GitHub file, so a deployed copy of
the app downloads it from a public Hugging Face dataset repo. It downloads
again when the index on disk doesn't hold config.COLLECTION (e.g. after an
upgrade from finrag_v2 to finrag_v3). Locally, where the collection exists,
this does nothing.
"""
import shutil

from finrag import config

ASSET_REPO = "Drishti84/finrag-index"


def _has_collection() -> bool:
    """Read collection names straight from Chroma's SQLite file.

    Not via chromadb.PersistentClient: a client keeps the database open (and
    is cached process-wide), so the file couldn't be replaced afterwards, and
    the app would keep reading the old index through that client.
    """
    db = config.INDEX_DIR / "chroma.sqlite3"
    if not db.exists():
        return False
    import sqlite3
    con = sqlite3.connect(db)
    try:
        names = {row[0] for row in con.execute("SELECT name FROM collections")}
    except sqlite3.Error:
        return False
    finally:
        con.close()
    return config.COLLECTION in names


def ensure_assets() -> None:
    if _has_collection():
        return
    from huggingface_hub import snapshot_download
    shutil.rmtree(config.INDEX_DIR, ignore_errors=True)   # stale index from an older version
    snapshot_download(ASSET_REPO, repo_type="dataset", local_dir=config.ROOT,
                      allow_patterns=["data/index/**", "data/cache/**"])
