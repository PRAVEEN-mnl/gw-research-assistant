"""Cut the extracted paper text into chunks for retrieval (baseline v1).

Decisions (DECISIONS.md, baseline v1): reference and author-list pages are dropped (page
ranges from data/processed/structure.csv); chunks are about 1,600 characters with 200
characters of overlap; a chunk never crosses a page boundary, so every chunk has one exact
PDF page that can be checked against `source_page` in the evaluation questions.

Output: data/processed/chunks.jsonl, one chunk per line:
    {"chunk_id": "1602.03837:p3:c0", "arxiv_id": ..., "page": 3, "text": ...}

Usage (from the project root):
    python -m gw_rag.chunk
"""

import csv
import json
import re
import sys
from pathlib import Path

from gw_rag.extract import PROCESSED_DIR, processed_path, read_jsonl

CHUNK_SIZE = 1600
OVERLAP = 200
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
STRUCTURE_FILE = PROCESSED_DIR / "structure.csv"


def parse_pages(cell: str) -> set[int]:
    """'1-8' -> {1..8};  '36-43, 45-59' -> two ranges;  '43' -> {43};  '' or '–' -> empty set."""
    pages = set()
    for part in re.split(r"[,;]", cell):
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", part)
        if match:
            pages.update(range(int(match[1]), int(match[2] or match[1]) + 1))
    return pages


def excluded_pages(structure_file: Path = STRUCTURE_FILE) -> dict[str, set[int]]:
    """arxiv_id -> set of reference-list and author-list page numbers to leave out."""
    result = {}
    with structure_file.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pages = parse_pages(row["author_list_pages"])
            if row["refs_start"] and row["refs_end"]:
                pages.update(range(int(row["refs_start"]), int(row["refs_end"]) + 1))
            result[row["arxiv_id"]] = pages
    return result


def split_page(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Cut one page of text into chunks of at most `size` characters; each chunk starts
    `overlap` characters before the end of the previous one. Cuts are moved back to the
    nearest whitespace so words are not split (but never by more than a quarter of `size`)."""
    text = text.strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
            if cut > start + size * 3 // 4:  # only move back a little, never to a tiny chunk
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        new_start = max(end - overlap, start + 1)  # always move forward
        space = text.find(" ", new_start, end)  # begin at a word start, not in the middle of a word
        start = space + 1 if space != -1 and text[new_start - 1] != " " else new_start
    return chunks


def chunk_paper(arxiv_id: str, pages: list[dict], skip: set[int]) -> list[dict]:
    """Chunks of one paper, leaving out the pages in `skip`."""
    chunks = []
    for page in pages:
        if page["page"] in skip:
            continue
        for n, text in enumerate(split_page(page["text"])):
            chunks.append({"chunk_id": f"{arxiv_id}:p{page['page']}:c{n}",
                           "arxiv_id": arxiv_id, "page": page["page"], "text": text})
    return chunks


def chunk_all(processed_dir: Path = PROCESSED_DIR, structure_file: Path = STRUCTURE_FILE) -> list[dict]:
    skip = excluded_pages(structure_file)
    chunks = []
    for arxiv_id in sorted(skip):
        pages = read_jsonl(processed_path(processed_dir, arxiv_id))
        chunks += chunk_paper(arxiv_id, pages, skip[arxiv_id])
    return chunks


def main() -> int:
    chunks = chunk_all()
    CHUNKS_FILE.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
    sizes = sorted(len(c["text"]) for c in chunks)
    print(f"{len(chunks)} chunks from {len({c['arxiv_id'] for c in chunks})} papers -> {CHUNKS_FILE.name}")
    print(f"characters per chunk: min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}; "
          f"{sum(s < 200 for s in sizes)} chunks under 200 characters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
