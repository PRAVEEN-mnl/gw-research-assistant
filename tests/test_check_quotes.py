"""Tests for gw_rag.check_quotes. Uses a tiny made-up paper in a temporary folder: no PDFs, no network."""

import json

import pytest

from gw_rag.check_quotes import (BAD_PAGE, INVALID, NO_PAPER, NOT_FOUND, OK, SKIPPED, WRONG_PAGE,
                                 check_file, check_row, normalize)
from gw_rag.extract import processed_path, write_jsonl

PAGE_1 = ("The signal was observed with a matched-filter signal-to-noise ratio of 24\n"
          "and a false alarm rate estimated to be less than 1 event per 203 000 years.")
PAGE_2 = ("The source lies at a distance of 410þ160\n−180 Mpc.\n"
          "We compare grav-\nitational waves with “quoted” text and Andri´c.")


@pytest.fixture
def processed(tmp_path):
    """A fake extracted paper '0000.00001' with two pages."""
    records = [{"arxiv_id": "0000.00001", "page": 1, "text": PAGE_1},
               {"arxiv_id": "0000.00001", "page": 2, "text": PAGE_2}]
    write_jsonl(records, processed_path(tmp_path, "0000.00001"))
    return tmp_path


def row(**changes):
    base = {"id": "T1", "question": "q?", "reference_answer": "a", "source_arxiv_id": "0000.00001",
            "source_page": 1, "source_quote": "signal-to-noise ratio of 24", "question_type": "number"}
    base.update(changes)
    return base


def status(r, processed):
    return [x.status for x in check_row(r, processed)]


def test_exact_quote_is_found(processed):
    assert status(row(), processed) == [OK]


def test_whitespace_linebreak_and_case_differences_are_ignored(processed):
    quote = "THE signal  was observed   with a matched-filter signal-to-noise\nratio of 24"
    assert status(row(source_quote=quote), processed) == [OK]


def test_line_break_hyphenation_is_ignored(processed):
    assert status(row(source_page=2, source_quote="We compare gravitational waves"), processed) == [OK]


def test_font_symbol_mixups_are_ignored(processed):
    # The page contains 'þ' where the paper has '+'; the quote written with a normal '+' must match.
    assert status(row(source_page=2, source_quote="a distance of 410+160 -180 Mpc"), processed) == [OK]


def test_quote_and_accent_styles_are_ignored(processed):
    assert status(row(source_page=2, source_quote='with "quoted" text and Andrić'), processed) == [OK]


def test_wrong_page_is_reported_with_the_right_page(processed):
    results = check_row(row(source_page=2), processed)
    assert results[0].status == WRONG_PAGE and "p.1" in results[0].detail


def test_text_not_in_the_paper_fails(processed):
    results = check_row(row(source_quote="the signal was observed with a signal-to-noise ratio of 99"), processed)
    assert results[0].status == NOT_FOUND and "longest matching run" in results[0].detail


def test_missing_paper_and_page_out_of_range(processed):
    assert status(row(source_arxiv_id="9999.99999"), processed) == [NO_PAPER]
    assert status(row(source_page=7), processed) == [BAD_PAGE]


def test_unanswerable_row_is_skipped_but_must_have_null_sources(processed):
    null_sources = dict(source_arxiv_id=None, source_page=None, source_quote=None, question_type="unanswerable")
    assert status(row(**null_sources), processed) == [SKIPPED]
    assert status(row(question_type="unanswerable"), processed) == [INVALID]


def test_invalid_rows_are_reported(processed):
    incomplete = row()
    del incomplete["question"]
    assert status(incomplete, processed) == [INVALID]
    assert status(row(question_type="opinion"), processed) == [INVALID]
    assert status(row(source_quote=None), processed) == [INVALID]
    assert status(row(source_quote=" \u2019 \" "), processed) == [INVALID]  # nothing left after normalisation


def test_multi_paper_row_checks_every_passage(processed):
    r = row(question_type="multi-paper", source_arxiv_id=["0000.00001", "0000.00001"], source_page=[1, 2],
            source_quote=["matched-filter", "410+160"])
    assert status(r, processed) == [OK, OK]
    r["source_quote"] = ["matched-filter", "this is not in the paper"]
    assert status(r, processed) == [OK, NOT_FOUND]
    r["source_page"] = [1]  # lists of different length
    assert status(r, processed) == [INVALID]


def test_file_check_reports_each_row_and_bad_json(tmp_path, processed):
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join([json.dumps(row(id="A")), "", json.dumps(row(id="B", source_page=2)), "{not json"]))
    results = check_file(path, processed)
    assert [(r.row_id, r.status) for r in results] == [("A", OK), ("B", WRONG_PAGE), ("line 4", INVALID)]


def test_minus_signs_and_digits_are_not_ignored(processed):
    # A dropped or flipped sign in a number must fail: '-180' is not '180' and not '+180'.
    assert status(row(source_page=2, source_quote="410+160 -180 Mpc"), processed) == [OK]
    assert status(row(source_page=2, source_quote="410+160 180 Mpc"), processed) == [NOT_FOUND]
    assert status(row(source_page=2, source_quote="410+160 +180 Mpc"), processed) == [NOT_FOUND]


def test_normalize():
    assert normalize("410þ160 \u2212180") == "410+160-180"  # the minus sign is kept
    assert normalize("A  b-C") == "abc"                      # a hyphen between letters is dropped
    assert normalize("10\u201320 Hz") == "10-20hz"            # range dashes between digits are kept
