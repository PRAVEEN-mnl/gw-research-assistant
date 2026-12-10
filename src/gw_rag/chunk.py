"""Cut the extracted paper text into chunks for retrieval (baseline v1).

Decisions (DECISIONS.md, baseline v1): reference-list pages are dropped; pages marked as
author-list pages (page ranges from data/processed/structure.csv) are kept but stripped of
author-name and affiliation lines, so a title/abstract page that also holds an author list
keeps its title and abstract, while a pure author page becomes empty and is dropped. Chunks
are about 1,600 characters with 200 characters of overlap; a chunk never crosses a page
boundary, so every chunk has one exact PDF page that can be checked against `source_page`
in the evaluation questions.

Output: data/processed/chunks.jsonl, one chunk per line:
    {"chunk_id": "1602.03837:p3:c0", "arxiv_id": ..., "page": 3, "text": ...}

Usage (from the project root):
    python -m gw_rag.chunk              # baseline: 1,600 / 200 -> chunks.jsonl
    python -m gw_rag.chunk 800 100      # experiment B -> chunks_800_100.jsonl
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


def page_classes(structure_file: Path = STRUCTURE_FILE) -> dict[str, tuple[set[int], set[int]]]:
    """arxiv_id -> (reference-list pages to drop, author-list pages to strip)."""
    result = {}
    with structure_file.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            refs = set()
            if row["refs_start"] and row["refs_end"]:
                refs = set(range(int(row["refs_start"]), int(row["refs_end"]) + 1))
            result[row["arxiv_id"]] = (refs, parse_pages(row["author_list_pages"]) - refs)
    return result


# Author lists come in several layouts: 'Abbott,1 T. D. Abbott,2' (name, comma, affiliation numbers),
# 'P. Davis174,175aa, E. J. Daw176aa' (numbers glued to the name), or one name per line.
_AUTHOR_ITEM = re.compile(r"[^\W\d_][^\W\d_.'’´`\-]*,\s?\d{1,3}\b")           # 'Abbott,1'
_INITIALS_NAME = re.compile(r"(?:\b[A-Z]\.(?:-[A-Z]\.)?\s?){1,4}[A-Z][\w´`’'\-]+")  # 'T. D. Abbott', 'J.-D. Fournier'
_ONE_NAME_LINE = re.compile(r"[,\d\s]*" + _INITIALS_NAME.pattern + r"(?:\s[A-Z][\w´`’'\-]+)?[\s,\d]*(?:aa)?[\s,\d]*")
# An affiliation line starts with its number ('178 Whitman College, ...', '1Department of ...'),
# or is a continuation line that names an institution, or ends with a country.
_AFFIL_START = re.compile(r"^\s*\d{1,3}\s?[A-Z]")
_INSTITUTION = re.compile(r"\b(University|Universit[aàäéy]\w*|Institut\w*|Department|Dipartimento|Laborator\w*|"
                          r"Observator\w*|College|Academy|Cent(?:re|er)|INFN|INAF|CNRS|Max-Planck|Faculty)\b")
_COUNTRY_END = re.compile(r",\s*(USA|UK|Italy|France|Germany|Japan|India|China|Netherlands|Australia|Canada|Spain|"
                          r"Brazil|Poland|Hungary|Korea|Russia|Switzerland|Taiwan|Mexico|Ireland|Belgium|Portugal|"
                          r"Greece|Norway|Denmark|Austria|Israel|Chile|Argentina|Singapore|Estonia|Czech Republic|"
                          r"Slovakia|Serbia|Romania|Bulgaria|Croatia|Latvia|Lithuania|Thailand|Turkey|Scotland|"
                          r"Wales|Montenegro|New Zealand|South Africa|Armenia|Georgia|Ukraine)\.?\s*$")
# A stripped page is kept if it is the first page of the paper (the title may be all that is left)
# with at least MIN_TITLE_CHARS, or any other page with at least MIN_MIXED_CHARS (title/abstract text).
# Anything smaller is the left-over of a pure author page (running headers, stray lines) and is dropped.
MIN_TITLE_CHARS = 60
MIN_MIXED_CHARS = 400


def is_author_or_affiliation_line(line: str) -> bool:
    if len(_AUTHOR_ITEM.findall(line)) >= 2 or len(_INITIALS_NAME.findall(line)) >= 2:
        return True
    if len(line) < 60 and _ONE_NAME_LINE.fullmatch(line.strip()):
        return True
    if "," in line and (_AFFIL_START.match(line) or _INSTITUTION.search(line) or _COUNTRY_END.search(line)):
        return True
    return bool(re.match(r"^\s*arXiv:\S+", line))  # the arXiv stamp line is not content either


def strip_author_lines(text: str, page_number: int) -> str:
    """Remove author-name and affiliation lines; return '' if too little text is left (see above)."""
    kept = "\n".join(line for line in text.split("\n") if not is_author_or_affiliation_line(line)).strip()
    return kept if len(kept) >= (MIN_TITLE_CHARS if page_number == 1 else MIN_MIXED_CHARS) else ""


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


def chunk_paper(arxiv_id: str, pages: list[dict], skip: set[int], author_pages: set[int] = frozenset(),
                size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[dict]:
    """Chunks of one paper: pages in `skip` are left out, pages in `author_pages` lose their author lines."""
    chunks = []
    for page in pages:
        if page["page"] in skip:
            continue
        text = strip_author_lines(page["text"], page["page"]) if page["page"] in author_pages else page["text"]
        for n, piece in enumerate(split_page(text, size, overlap)):
            chunks.append({"chunk_id": f"{arxiv_id}:p{page['page']}:c{n}",
                           "arxiv_id": arxiv_id, "page": page["page"], "text": piece})
    return chunks


def chunk_all(processed_dir: Path = PROCESSED_DIR, structure_file: Path = STRUCTURE_FILE,
              size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[dict]:
    classes = page_classes(structure_file)
    chunks = []
    for arxiv_id in sorted(classes):
        refs, authors = classes[arxiv_id]
        pages = read_jsonl(processed_path(processed_dir, arxiv_id))
        chunks += chunk_paper(arxiv_id, pages, refs, authors, size, overlap)
    return chunks


def chunks_path(size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> Path:
    """The baseline setting keeps the file name chunks.jsonl; other settings get their own file."""
    if (size, overlap) == (CHUNK_SIZE, OVERLAP):
        return CHUNKS_FILE
    return PROCESSED_DIR / f"chunks_{size}_{overlap}.jsonl"


def main(argv: list[str]) -> int:
    size, overlap = (int(argv[1]), int(argv[2])) if len(argv) == 3 else (CHUNK_SIZE, OVERLAP)
    chunks = chunk_all(size=size, overlap=overlap)
    out = chunks_path(size, overlap)
    out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
    sizes = sorted(len(c["text"]) for c in chunks)
    print(f"{len(chunks)} chunks from {len({c['arxiv_id'] for c in chunks})} papers -> {out.name}")
    print(f"characters per chunk: min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}; "
          f"{sum(s < 200 for s in sizes)} chunks under 200 characters")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
