"""Tests for gw_rag.experiments.measure and table with a fake retriever."""

from gw_rag.experiments import measure, table

HITS = [{"arxiv_id": "A", "page": 2, "text": "unrelated", "chunk_id": "A:p2:c0", "score": 1.0},
        {"arxiv_id": "B", "page": 9, "text": "other", "chunk_id": "B:p9:c0", "score": 0.9},
        {"arxiv_id": "B", "page": 5, "text": "the ratio of 24 was seen", "chunk_id": "B:p5:c0", "score": 0.8}]


class FakeRetriever:
    def search(self, question, k):
        return HITS[:k]


def q(qid, arxiv, page, quote="ratio of 24"):
    return {"id": qid, "question": "?", "question_type": "number", "reference_answer": "24",
            "source_arxiv_id": arxiv, "source_page": page, "source_quote": quote}


def test_measure_counts_page_and_paper_hits_at_each_k():
    questions = [q("Q1", "B", 5), q("Q2", "B", 7), q("Q3", "Z", 1),
                 {"id": "Q4", "question": "?", "question_type": "unanswerable", "reference_answer": "no",
                  "source_arxiv_id": None, "source_page": None, "source_quote": None}]
    m = measure(questions, FakeRetriever())
    assert m["n"] == 3  # the unanswerable question is not counted
    assert (m["page@1"], m["page@5"], m["page@10"]) == (0, 1, 1)   # Q1: right page at rank 3
    assert (m["paper@1"], m["paper@5"]) == (0, 2)                   # Q1 and Q2: paper B at rank 2
    assert m["strict@5"] == 1 and abs(m["mrr"] - (1 / 3) / 3) < 1e-9


def test_table_has_a_row_per_setting():
    m = measure([q("Q1", "B", 5)], FakeRetriever())
    text = table([("baseline", m), ("A", m)])
    assert text.count("\n") == 3 and "baseline" in text and "page@10" in text
