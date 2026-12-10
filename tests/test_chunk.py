"""Tests for gw_rag.chunk, using made-up text in a temporary folder."""

import csv

from gw_rag.chunk import (chunk_all, chunk_paper, is_author_or_affiliation_line, page_classes, parse_pages,
                          split_page, strip_author_lines)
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
    assert page_classes(structure) == {"0000.00001": ({4}, {1})}  # (reference pages, author pages)
    # page 4 (references) is dropped; page 1 (author page) is stripped, and what is left is too short
    assert [c["page"] for c in chunk_all(tmp_path, structure)] == [2, 3]


TITLE_PAGE = """GWTC-9: A Made-up Catalog of Fake Mergers Observed by Nobody
During the Imaginary Observing Run
R. Abbott,1 T. D. Abbott,2 F. Acernese,3, 4 K. Ackley,5
C. Adams,6 N. Adhikari,7 R. X. Adhikari,1 V. B. Adya,8
1LIGO Laboratory, California Institute of Technology, Pasadena, CA 91125, USA
2Louisiana State University, Baton Rouge, LA 70803, USA
University of Wisconsin-Milwaukee, Milwaukee, WI 53201, USA
arXiv:0000.00001v1 [gr-qc] 1 Jan 2020"""


def test_author_and_affiliation_lines_are_recognised():
    for line in ["R. Abbott,1 T. D. Abbott,2 F. Acernese,3, 4", "P. Davis174,175aa, E. J. Daw176aa, M. Dax1aa",
                 "J.-D. Fournier,74", ",5 N. Adhikari", "178 Whitman College, 345 Boyer Avenue, WA, USA",
                 "University of Wisconsin-Milwaukee, Milwaukee, WI 53201, USA", "arXiv:2111.03606v3 [gr-qc]"]:
        assert is_author_or_affiliation_line(line), line
    for line in ["Second Part of the Third Observing Run", "The signal had a ratio of 24, as in Abbott et al. 2016.",
                 "Gravitational waves were observed by LIGO, Virgo, and KAGRA."]:
        assert not is_author_or_affiliation_line(line), line


def test_title_page_keeps_title_and_loses_authors():
    stripped = strip_author_lines(TITLE_PAGE, page_number=1)
    assert stripped == "GWTC-9: A Made-up Catalog of Fake Mergers Observed by Nobody\nDuring the Imaginary Observing Run"


def test_pure_author_page_becomes_empty_but_abstract_page_survives():
    authors_only = "\n".join(f"A. Person{i},{i}" for i in range(50)) + "\n5\nAbbott et al."
    assert strip_author_lines(authors_only, page_number=3) == ""
    mixed = "1 Some Institute, Rome, Italy\n" + "Abstract. " + "We measure the mass of a fake merger. " * 20
    assert strip_author_lines(mixed, page_number=6).startswith("Abstract. We measure")
