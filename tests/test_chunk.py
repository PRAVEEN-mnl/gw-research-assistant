"""Tests for gw_rag.chunk, using made-up text in a temporary folder."""

import csv

from gw_rag.chunk import chunk_all, chunk_paper, excluded_pages, parse_pages, split_page
from gw_rag.extract import processed_path, write_jsonl


def test_parse_pages():
    assert parse_pages("1-3") == {1, 2, 3}
    assert parse_pages("36-43, 45-46") == {36, 37, 38, 39, 40, 41, 42, 43, 45, 46}
    assert parse_pages("7") == {7}
    assert parse_pages("") == set() and parse_pages("–") == set()


def test_short_page_is_one_chunk():
    assert split_page("  a short page  ") == ["a short page"]
    assert split_page("   ") == []


def test_long_page_chunks_are_bounded_overlap_and_cover_everything():
    words = [f"word{i:04d}" for i in range(1000)]
    text = " ".join(words)
    chunks = split_page(text, size=500, overlap=100)
    assert len(chunks) > 1 and all(len(c) <= 500 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert b[:30] in a  # the next chunk starts inside the previous one (overlap)
    seen = set(w for c in chunks for w in c.split())
    assert seen == set(words)  # no word lost, none cut in half


def test_text_without_spaces_still_terminates():
    chunks = split_page("x" * 3500, size=1000, overlap=200)
    assert all(len(c) <= 1000 for c in chunks) and len(chunks) >= 4


def test_chunk_paper_skips_pages_and_keeps_page_numbers():
    pages = [{"page": n, "text": f"text of page {n}"} for n in (1, 2, 3)]
    chunks = chunk_paper("0000.00001", pages, skip={2})
    assert [(c["page"], c["chunk_id"]) for c in chunks] == [(1, "0000.00001:p1:c0"), (3, "0000.00001:p3:c0")]


def test_chunk_all_uses_structure_file(tmp_path):
    write_jsonl([{"arxiv_id": "0000.00001", "page": n, "text": f"page {n}"} for n in (1, 2, 3, 4)],
                processed_path(tmp_path, "0000.00001"))
    structure = tmp_path / "structure.csv"
    with structure.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arxiv_id", "pages", "refs_start", "refs_end", "author_list_pages"])
        w.writerow(["0000.00001", 4, 4, 4, "1"])
    assert excluded_pages(structure) == {"0000.00001": {1, 4}}
    assert [c["page"] for c in chunk_all(tmp_path, structure)] == [2, 3]
