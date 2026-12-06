"""Tests for gw_rag.extract. The PDFs are generated inside the test with PyMuPDF
(tiny, made-up text): no network, no real papers, nothing committed."""

import json

import pymupdf

from gw_rag.extract import (extract_all, extract_pdf, processed_path, read_jsonl, write_jsonl)


def make_pdf(path, page_texts):
    """Write a PDF with one page per string (an empty string gives a blank page)."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 100), text)
    doc.save(path)
    doc.close()


def test_extract_pdf_keeps_paper_id_and_page_numbers(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_pdf(pdf, ["first page text", "second page text", "third page text"])
    records = extract_pdf(pdf, "1602.03837")
    assert [r["page"] for r in records] == [1, 2, 3]  # 1-based, in order
    assert {r["arxiv_id"] for r in records} == {"1602.03837"}
    assert "second page text" in records[1]["text"]
    assert "first page text" not in records[1]["text"]  # text stays on its own page


def test_blank_page_gives_empty_text_but_keeps_its_page_number(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_pdf(pdf, ["text", "", "more text"])
    records = extract_pdf(pdf, "0000.00001")
    assert [r["page"] for r in records] == [1, 2, 3]
    assert records[1]["text"].strip() == ""


def test_jsonl_roundtrip_keeps_non_ascii_readable(tmp_path):
    records = [{"arxiv_id": "0000.00001", "page": 1, "text": "M⊙ ≥ 410þ160 and Andrić\nsecond line"}]
    out = tmp_path / "sub" / "paper.jsonl"  # the folder does not exist yet
    write_jsonl(records, out)
    assert read_jsonl(out) == records
    assert "M⊙" in out.read_text(encoding="utf-8")  # stored as UTF-8, not \u escapes
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1  # one line per page


def test_processed_path_flattens_old_style_ids(tmp_path):
    assert processed_path(tmp_path, "1602.03837").name == "1602.03837.jsonl"
    assert processed_path(tmp_path, "gr-qc/0405045").name == "gr-qc_0405045.jsonl"


def test_extract_all_writes_one_file_per_paper(tmp_path):
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    make_pdf(raw / "1602.03837.pdf", ["alpha", "beta"])
    make_pdf(raw / "gr-qc_0405045.pdf", ["gamma"])  # old-style ID: slash replaced by underscore
    result = extract_all(["1602.03837", "gr-qc/0405045"], raw, processed)
    assert result == {"done": ["1602.03837", "gr-qc/0405045"], "missing_pdf": [], "failed": []}
    first = read_jsonl(processed / "1602.03837.jsonl")
    assert [(r["page"], r["text"].strip()) for r in first] == [(1, "alpha"), (2, "beta")]
    assert read_jsonl(processed / "gr-qc_0405045.jsonl")[0]["arxiv_id"] == "gr-qc/0405045"


def test_missing_and_corrupt_pdfs_are_reported_without_stopping_the_rest(tmp_path, capsys):
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    make_pdf(raw / "1.1.pdf", ["fine"])
    (raw / "2.2.pdf").write_bytes(b"this is not a pdf at all")
    make_pdf(raw / "4.4.pdf", ["also fine"])
    result = extract_all(["1.1", "2.2", "3.3", "4.4"], raw, processed)
    assert result == {"done": ["1.1", "4.4"], "missing_pdf": ["3.3"], "failed": ["2.2"]}
    assert not (processed / "2.2.jsonl").exists()  # no output for a failed paper
    assert "FAILED 2.2" in capsys.readouterr().err


def test_rerun_overwrites_instead_of_appending(tmp_path):
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    make_pdf(raw / "1.1.pdf", ["one", "two"])
    extract_all(["1.1"], raw, processed)
    extract_all(["1.1"], raw, processed)
    lines = (processed / "1.1.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["page"] == 1
