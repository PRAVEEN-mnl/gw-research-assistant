"""Tests for gw_rag.bm25 with tiny made-up chunks."""

import numpy as np

from gw_rag.bm25 import BM25, tokenize

TEXTS = ["the black hole merger gw190814 had a mass ratio of 0.11",
         "a long discussion of detector noise noise noise and calibration of the detectors in the run",
         "the neutron star merger gw170817 was seen with a gamma ray burst"]


def test_tokenize_lowercases_and_keeps_event_names_and_numbers():
    assert tokenize("GW190814: q = 0.11!") == ["gw190814", "q", "0", "11"]


def test_rare_word_ranks_its_chunk_first():
    scores = BM25(TEXTS).scores("what was the mass ratio of GW190814")
    assert int(np.argmax(scores)) == 0 and scores[0] > scores[1] and scores[0] > scores[2]


def test_unknown_words_give_zero_scores():
    assert not BM25(TEXTS).scores("zzzz qqqq").any()


def test_shorter_chunk_wins_when_counts_are_equal():
    scores = BM25(["merger", "merger " + "filler " * 40]).scores("merger")
    assert scores[0] > scores[1]
