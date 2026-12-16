"""Download only the PDFs our question subset needs.

Run after `python -m evals.datasets`:  python scripts/download_pdfs.py
Skips files that are already downloaded, so it is safe to re-run.
"""
import requests

from evals.datasets import subset_doc_names
from finrag import config


def download(doc_name: str) -> str:
    out = config.RAW_PDF_DIR / f"{doc_name}.pdf"
    if out.exists() and out.stat().st_size > 0:
        return "cached"
    r = requests.get(config.PDF_URL_TEMPLATE.format(doc_name=doc_name), timeout=120)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError(f"{doc_name}: response is not a PDF")
    out.write_bytes(r.content)
    return f"{len(r.content) / 1e6:.1f} MB"


if __name__ == "__main__":
    config.RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)
    names = subset_doc_names()
    failed = []
    for i, name in enumerate(names, 1):
        try:
            print(f"[{i}/{len(names)}] {name}: {download(name)}")
        except Exception as e:  # keep going; report at the end
            failed.append(name)
            print(f"[{i}/{len(names)}] {name}: FAILED ({e})")
    total = sum(p.stat().st_size for p in config.RAW_PDF_DIR.glob("*.pdf")) / 1e6
    print(f"\nDone. {len(names) - len(failed)}/{len(names)} PDFs, {total:.0f} MB on disk.")
    if failed:
        print("Failed:", failed)
