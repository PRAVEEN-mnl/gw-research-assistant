"""Tests for gw_rag.evaluate with made-up questions, a fake index and a fake model."""

import csv
from types import SimpleNamespace

import pytest

from gw_rag.evaluate import (compare_runs, first_number, hit_at, load_questions, numbers_match, passages_of, reciprocal_rank,
                             retrieval_result, run, summarize, write_grading_file)

HITS = [{"arxiv_id": "A", "page": 2, "text": "unrelated words", "chunk_id": "A:p2:c0", "score": 0.9},
        {"arxiv_id": "B", "page": 5, "text": "the signal-to-noise ratio of 24 was seen", "chunk_id": "B:p5:c0", "score": 0.8},
        {"arxiv_id": "C", "page": 1, "text": "other", "chunk_id": "C:p1:c0", "score": 0.7}]


def row(**changes):
    base = {"id": "Q1", "question": "What ratio?", "reference_answer": "24", "question_type": "number",
            "source_arxiv_id": "B", "source_page": 5, "source_quote": "ratio of 24"}
    base.update(changes)
    return base


def test_retrieval_rank_page_hit_and_strict_hit():
    result = retrieval_result(row(), HITS)
    assert result["page_rank"] == [2] and result["strict_rank"] == [2] and result["paper_found"] == [True]
    # right paper, wrong page: not a hit, but the paper is found
    wrong_page = retrieval_result(row(source_page=6), HITS)
    assert wrong_page["page_rank"] == [None] and wrong_page["paper_found"] == [True]
    # right page, quote not in the chunk: page hit but not strict
    other_quote = retrieval_result(row(source_quote="never written"), HITS)
    assert other_quote["page_rank"] == [2] and other_quote["strict_rank"] == [None]


def test_unanswerable_has_no_retrieval_result():
    unanswerable = row(question_type="unanswerable", source_arxiv_id=None, source_page=None, source_quote=None)
    assert retrieval_result(unanswerable, HITS) is None and passages_of(unanswerable) == []


def test_multi_paper_needs_every_passage_and_mrr_is_averaged():
    multi = row(question_type="multi-paper", source_arxiv_id=["A", "C"], source_page=[2, 1], source_quote=["unrelated", "other"])
    ranks = retrieval_result(multi, HITS)["page_rank"]
    assert ranks == [1, 3] and hit_at(ranks, 3) and not hit_at(ranks, 2)
    assert reciprocal_rank(ranks) == pytest.approx((1 + 1 / 3) / 2) and reciprocal_rank([None, None]) == 0


def test_number_matching_within_two_percent():
    assert first_number("About 1,000 events [1602.03837 p.1]") == 1000
    assert first_number("The ratio was 24 [1602.03837 p.1]") == 24   # the citation numbers are ignored
    assert first_number("−5.5 solar masses") == -5.5 and first_number("no digits") is None
    assert numbers_match("24.4", "24") is True and numbers_match("25", "24") is False
    assert numbers_match("none", "24") is None and numbers_match("0", "0") is True


def test_test_set_is_refused(tmp_path):
    (tmp_path / "test.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit):
        load_questions(tmp_path / "test.jsonl")


class FakeIndex:
    def search(self, question, k):
        return HITS[:k]


def fake_client(text):
    def create(**kwargs):
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                               usage=SimpleNamespace(input_tokens=100, output_tokens=10))
    return SimpleNamespace(messages=SimpleNamespace(create=create))


def test_run_summary_and_grading_file(tmp_path):
    questions = [row(), row(id="Q2", question_type="fact", reference_answer="It was seen."),
                 row(id="Q3", question_type="unanswerable", source_arxiv_id=None, source_page=None, source_quote=None)]
    records = run(questions, FakeIndex(), fake_client("24 [B p.5]"))
    assert records[0]["number_match"] is True and records[0]["cited"] == [("B", 5)]
    report = summarize(records)
    assert "hit@5 2/2 = 100 %" in report and "unanswerable declined: 0/1" in report
    write_grading_file(records, tmp_path / "grading.csv")
    rows = list(csv.DictReader(open(tmp_path / "grading.csv", encoding="utf-8-sig")))
    assert [r["id"] for r in rows] == ["Q2", "Q3"]  # number questions are not in the hand-grading file
    assert rows[0]["cited_pages"] == "B p.5" and rows[0]["grade (correct / partly / wrong)"] == ""


def test_compare_runs_counts_differences():
    def rec(qid, answer, cited, declined=False, qtype="fact"):
        return {"id": qid, "answer": answer, "cited": cited, "declined": declined, "question_type": qtype,
                "retrieved": [{"chunk_id": "A:p1:c0"}]}
    first = [rec("Q1", "same", [("A", 1)]), rec("Q2", "24 [A p.1]", [("A", 1)], qtype="number"),
             rec("Q3", "NOT_IN_SOURCES", [], declined=True)]
    second = [rec("Q1", "same", [("A", 1)]), rec("Q2", "25 [A p.2]", [("A", 2)], qtype="number"),
              rec("Q3", "It is 5.", [("A", 1)])]
    c = compare_runs(first, second)
    assert c["identical_text"] == ["Q1"] and c["different_text"] == ["Q2", "Q3"]
    assert c["different_citations"] == ["Q2", "Q3"] and c["different_decline"] == ["Q3"] and c["different_number"] == ["Q2"]
