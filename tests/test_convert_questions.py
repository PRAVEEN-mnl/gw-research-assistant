"""Tests for gw_rag.convert_questions. All questions here are made-up fixtures in a temporary
folder; they are not part of the project's evaluation set."""

import csv
import json

import pytest

import gw_rag.convert_questions as cq
from gw_rag.convert_questions import ConversionError, convert, parse_page, read_draft, split_list
from gw_rag.extract import processed_path, write_jsonl

HEADER = ["id", "question", "reference_answer", "source_arxiv_id", "source_page", "source_quote", "question_type"]
PAGE_1 = "The fake signal had a ratio of 24; the second part says other things, too."
PAGE_2 = "A second fake paper reports a mass of 30 solar masses."


def write_csv(path, rows, header=HEADER, encoding="utf-8"):
    with open(path, "w", newline="", encoding=encoding) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def q(**changes):
    """A valid fact row as a list in column order; override fields by name."""
    row = {"id": "Q1", "question": "What ratio?", "reference_answer": "24", "source_arxiv_id": "0000.00001",
           "source_page": "1", "source_quote": "ratio of 24", "question_type": "fact"}
    row.update(changes)
    return [row[c] for c in HEADER]


@pytest.fixture
def processed(tmp_path):
    folder = tmp_path / "processed"
    write_jsonl([{"arxiv_id": "0000.00001", "page": 1, "text": PAGE_1}], processed_path(folder, "0000.00001"))
    write_jsonl([{"arxiv_id": "0000.00002", "page": 1, "text": PAGE_2}], processed_path(folder, "0000.00002"))
    return folder


def test_basic_conversion_types_and_field_order(tmp_path):
    draft, out = tmp_path / "d.csv", tmp_path / "q.jsonl"
    write_csv(draft, [q(), q(id="Q2", source_page="12.0", question_type="Number")])
    assert convert(draft, out) == 2
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert list(rows[0]) == HEADER  # same field order as the template
    assert rows[0]["source_page"] == 1 and rows[1]["source_page"] == 12  # integers
    assert rows[1]["question_type"] == "number"  # 'Number' accepted, stored lower-case


def test_unanswerable_row_gets_null_sources(tmp_path):
    draft = tmp_path / "d.csv"
    write_csv(draft, [q(question_type="unanswerable", source_arxiv_id="", source_page="", source_quote="")])
    row = read_draft(draft)[0]
    assert (row["source_arxiv_id"], row["source_page"], row["source_quote"]) == (None, None, None)


def test_content_is_kept_exactly_except_outer_spaces(tmp_path):
    draft = tmp_path / "d.csv"
    quote = 'a "quoted" part, with a comma;\nand a new line, plus M⊙ ≥ 410þ160'
    write_csv(draft, [q(question="  What?  ", source_quote=quote)])
    row = read_draft(draft)[0]
    assert row["question"] == "What?"  # outer spaces stripped
    assert row["source_quote"] == quote  # a ';' in a single-paper quote is just text; nothing else touched


def test_multi_paper_fields_are_split_into_lists(tmp_path):
    draft = tmp_path / "d.csv"
    write_csv(draft, [q(question_type="multi-paper", source_arxiv_id="0000.00001; 0000.00002",
                        source_page="1;1", source_quote="ratio of 24; mass of 30 solar masses")])
    row = read_draft(draft)[0]
    assert row["source_arxiv_id"] == ["0000.00001", "0000.00002"]
    assert row["source_page"] == [1, 1]
    assert row["source_quote"] == ["ratio of 24", "mass of 30 solar masses"]


def test_escaped_semicolon_stays_inside_a_quote():
    assert split_list(r"ratio of 24\; the second; other") == ["ratio of 24; the second", "other"]
    assert split_list("a; b ;c") == ["a", "b", "c"]


def test_comparison_spanning_papers_uses_list_layout(tmp_path):
    draft = tmp_path / "d.csv"
    write_csv(draft, [q(question_type="comparison", source_arxiv_id="0000.00001;0000.00002",
                        source_page="1;1", source_quote="ratio of 24;mass of 30")])
    assert read_draft(draft)[0]["source_page"] == [1, 1]


def test_list_length_mismatch_names_the_row_and_the_escape(tmp_path):
    draft = tmp_path / "d.csv"
    write_csv(draft, [q(question_type="multi-paper", source_arxiv_id="0000.00001;0000.00002",
                        source_page="1;1", source_quote="one quote; with a stray semicolon; and more")])
    with pytest.raises(ConversionError) as err:
        read_draft(draft)
    message = str(err.value)
    assert "row 2" in message and "Q1" in message and "different lengths" in message and "\\;" in message


def test_all_problems_are_reported_and_nothing_is_written(tmp_path):
    draft, out = tmp_path / "d.csv", tmp_path / "q.jsonl"
    out.write_text("previous content\n")
    write_csv(draft, [q(id="A"), q(id="A"), q(id="B", source_page="x"), q(id="C", question=""),
                      q(id="D", source_page="0")])
    with pytest.raises(ConversionError) as err:
        convert(draft, out)
    problems = "\n".join(err.value.problems)
    assert "duplicate id 'A'" in problems and "row 4" in problems and "row 5" in problems and "row 6" in problems
    assert "'question' is empty" in problems
    assert out.read_text() == "previous content\n"  # the existing file is untouched


def test_header_problems_are_reported(tmp_path):
    draft = tmp_path / "d.csv"
    write_csv(draft, [["Q1", "q", "a", "x", "1", "t"]], header=HEADER[:-1])
    with pytest.raises(ConversionError, match="missing: \\['question_type'\\]"):
        read_draft(draft)
    write_csv(draft, [q() + ["note"]], header=HEADER + ["notes"])
    with pytest.raises(ConversionError, match="unexpected: \\['notes'\\]"):
        read_draft(draft)


def test_excel_style_file_is_accepted(tmp_path):
    draft = tmp_path / "d.csv"
    write_csv(draft, [q(), ["", "", "", "", "", "", ""], q(id="Q2")], header=[" ID", "Question ", *HEADER[2:]],
              encoding="utf-8-sig")  # byte-order mark, odd header case/spaces, a blank row
    assert [r["id"] for r in read_draft(draft)] == ["Q1", "Q2"]


def test_parse_page():
    assert parse_page("7") == 7 and parse_page("7.0") == 7
    for bad in ["", "abc", "0", "-3", "2.5"]:
        with pytest.raises(ValueError):
            parse_page(bad)


def test_main_converts_then_checks_quotes(tmp_path, processed, monkeypatch, capsys):
    monkeypatch.setattr(cq, "PROCESSED_DIR", processed)
    draft, out = tmp_path / "d.csv", tmp_path / "q.jsonl"
    write_csv(draft, [q(), q(id="Q2", question_type="unanswerable", source_arxiv_id="", source_page="", source_quote="")])
    assert cq.main(["x", str(draft), str(out)]) == 0
    text = capsys.readouterr().out
    assert "Converted 2 questions" in text and "2 of 2 checks passed" in text


def test_main_reports_failing_quotes_but_still_writes_the_file(tmp_path, processed, monkeypatch, capsys):
    monkeypatch.setattr(cq, "PROCESSED_DIR", processed)
    draft, out = tmp_path / "d.csv", tmp_path / "q.jsonl"
    write_csv(draft, [q(), q(id="Q2", source_quote="a sentence that is not in the paper")])
    assert cq.main(["x", str(draft), str(out)]) == 1  # non-zero: a quote failed
    text = capsys.readouterr().out
    assert "FAIL  Q2" in text and "failing rows: Q2" in text
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2  # conversion itself succeeded


def test_main_without_a_draft_file(tmp_path, capsys):
    assert cq.main(["x", str(tmp_path / "missing.csv"), str(tmp_path / "q.jsonl")]) == 2
    assert not (tmp_path / "q.jsonl").exists()
