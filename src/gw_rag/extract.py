"""Extract text from the downloaded PDFs with PyMuPDF, page by page.

Output: one JSON-lines file per paper in data/processed/, one line per page:
    {"arxiv_id": "1602.03837", "page": 1, "text": "..."}
Page numbers are 1-based and are PDF page positions (not the printed page number).

This step only extracts. It does NOT clean, reorder or remove anything: we first
measure what the raw extraction looks like (see docs/data_notes.md).
Papers are processed one at a time to keep memory low (8 GB laptop).

Usage (from the project root):
    python -m gw_rag.extract
"""

import json
import sys
from pathlib import Path

import pymupdf

from gw_rag.download import RAW_DIR, ROOT, PAPERS_CSV, local_path, read_ids

PROCESSED_DIR = ROOT / "data" / "processed"


def extract_pdf(pdf_path: Path, arxiv_id: str) -> list[dict]:
    """Return one record per page: {'arxiv_id', 'page', 'text'}.

    Uses PyMuPDF's default reading order (the order text appears in the PDF file).
    """
    records = []
    with pymupdf.open(pdf_path) as doc:  # closed automatically, freeing memory
        for index, page in enumerate(doc):
            records.append({"arxiv_id": arxiv_id, "page": index + 1, "text": page.get_text("text")})
    return records


def write_jsonl(records: list[dict], out_path: Path) -> None:
    """Write records as JSON lines (UTF-8, non-ASCII kept readable)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def processed_path(processed_dir: Path, arxiv_id: str) -> Path:
    return processed_dir / f"{arxiv_id.replace('/', '_')}.jsonl"


def extract_all(arxiv_ids: list[str], raw_dir: Path, processed_dir: Path) -> dict[str, list[str]]:
    """Extract every paper whose PDF exists, one at a time. Returns ids as
    {'done': [...], 'missing_pdf': [...], 'failed': [...]}."""
    result: dict[str, list[str]] = {"done": [], "missing_pdf": [], "failed": []}
    for arxiv_id in arxiv_ids:
        pdf = local_path(raw_dir, arxiv_id)
        if not pdf.exists():
            result["missing_pdf"].append(arxiv_id)
            continue
        try:
            records = extract_pdf(pdf, arxiv_id)
        except Exception as err:  # a corrupt PDF must not stop the other papers
            result["failed"].append(arxiv_id)
            print(f"FAILED {arxiv_id}: {err}", file=sys.stderr)
            continue
        write_jsonl(records, processed_path(processed_dir, arxiv_id))
        result["done"].append(arxiv_id)
        print(f"extracted {arxiv_id}: {len(records)} pages")
    return result


def main() -> int:
    result = extract_all(read_ids(PAPERS_CSV), RAW_DIR, PROCESSED_DIR)
    print({k: len(v) for k, v in result.items()})
    return 1 if result["failed"] or result["missing_pdf"] else 0


if __name__ == "__main__":
    sys.exit(main())
