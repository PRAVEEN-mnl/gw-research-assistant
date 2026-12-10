"""Tests for gw_rag.split_questions, using made-up questions."""

import pytest

from gw_rag.split_questions import split


def make(counts):
    return [{"id": f"{t}{i}", "question_type": t} for t, n in counts.items() for i in range(n)]


COUNTS = {"fact": 12, "number": 9, "comparison": 3, "unanswerable": 2}


def test_every_type_in_both_sets_and_nothing_lost():
    rows = make(COUNTS)
    dev, test = split(rows)
    assert sorted(r["id"] for r in dev + test) == sorted(r["id"] for r in rows)
    assert not {r["id"] for r in dev} & {r["id"] for r in test}
    for t in COUNTS:
        assert any(r["question_type"] == t for r in dev)
        assert any(r["question_type"] == t for r in test)


def test_same_seed_same_split_and_order_kept():
    rows = make(COUNTS)
    assert split(rows, seed=1) == split(rows, seed=1)
    dev, _ = split(rows, seed=1)
    assert dev == [r for r in rows if r in dev]  # original order


def test_dev_is_about_a_third():
    dev, test = split(make(COUNTS))
    assert (len(dev), len(test)) == (9, 17)  # 4 + 3 + 1 + 1


def test_single_question_type_is_an_error():
    with pytest.raises(ValueError):
        split(make({"fact": 5, "number": 1}))
