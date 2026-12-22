"""Fetch the search index and answer cache on first start, if they're missing.

The index (149 MB) is too big for a normal GitHub file, so a deployed copy of
the app downloads it from a public Hugging Face dataset repo. Locally, where
data/index/ already exists, this does nothing.
"""
from finrag import config

ASSET_REPO = "Drishti84/finrag-index"


def ensure_assets() -> None:
    if (config.INDEX_DIR / "chroma.sqlite3").exists():
        return
    from huggingface_hub import snapshot_download
    snapshot_download(ASSET_REPO, repo_type="dataset", local_dir=config.ROOT,
                      allow_patterns=["data/index/**", "data/cache/**"])
