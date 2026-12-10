"""Tests for gw_rag.retrieval with a fake embedding model and made-up chunks."""

import numpy as np
import pytest

from gw_rag.index import QUERY_PREFIX, Index, embed_texts
from gw_rag.retrieval import RERANK_POOL, Reranker, Retriever, build_retriever, rrf


def test_rrf_rewards_agreement_and_uses_k():
    fused = rrf([[0, 1, 2], [1, 0, 3]], k=60)
    assert [n for n, _ in fused[:2]] == [0, 1] or [n for n, _ in fused[:2]] == [1, 0]
    scores = dict(fused)
    assert scores[0] == pytest.approx(1 / 61 + 1 / 62) and scores[3] == pytest.approx(1 / 63)
    assert scores[0] > scores[2] and scores[1] > scores[3]


def test_rrf_chunk_found_by_only_one_method_still_appears():
    assert {n for n, _ in rrf([[0], [1]])} == {0, 1}


class FakeModel:
    """Embeds by the first letter: a -> x axis, b -> y axis, anything else -> z axis."""

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        out = np.zeros((len(texts), 3))
        for row, text in enumerate(texts):
            out[row, {"a": 0, "b": 1}.get(text.removeprefix(QUERY_PREFIX)[:1], 2)] = 1.0
        return out


CHUNKS = [{"chunk_id": "x:p1:c0", "arxiv_id": "x", "page": 1, "text": "apple gw150914 signal"},
          {"chunk_id": "x:p2:c0", "arxiv_id": "x", "page": 2, "text": "banana fruit salad"},
          {"chunk_id": "y:p1:c0", "arxiv_id": "y", "page": 1, "text": "cherry gw190814 mass ratio"}]


def make_index():
    model = FakeModel()
    return Index(CHUNKS, embed_texts(model, [c["text"] for c in CHUNKS]), model)


def test_dense_mode_follows_embeddings():
    hits = Retriever(make_index(), "dense").search("banana?", k=2)
    assert hits[0]["chunk_id"] == "x:p2:c0" and len(hits) == 2


def test_bm25_mode_follows_words_and_skips_non_matches():
    hits = Retriever(make_index(), "bm25").search("what is gw190814", k=3)
    assert [h["chunk_id"] for h in hits] == ["y:p1:c0"]  # only one chunk shares a word


def test_hybrid_combines_both_rankings():
    # dense prefers the 'a' chunk (query starts with a); BM25 prefers the chunk with the rare word.
    hits = Retriever(make_index(), "hybrid").search("a gw190814", k=3)
    assert {h["chunk_id"] for h in hits[:2]} == {"x:p1:c0", "y:p1:c0"}


class FakeCrossEncoder:
    """Scores a (question, chunk text) pair by how many of the question's words the chunk has."""

    def __init__(self):
        self.calls = []

    def predict(self, pairs, batch_size=8, show_progress_bar=False):
        self.calls.append((len(pairs), batch_size))
        return [len(set(q.lower().split()) & set(text.lower().split())) for q, text in pairs]


def test_reranker_reorders_the_pool_and_uses_small_batches():
    base = Retriever(make_index(), "dense")          # dense order for 'a ...': apple chunk first
    cross = FakeCrossEncoder()
    hits = Reranker(base, cross, pool=3, batch_size=2).search("a cherry gw190814 mass", k=2)
    assert hits[0]["chunk_id"] == "y:p1:c0" and len(hits) == 2     # most shared words wins
    assert cross.calls == [(3, 2)]                                  # all 3 candidates scored, batch size 2


def test_reranker_with_no_candidates_returns_nothing():
    class Empty:
        def search(self, question, k):
            return []
    assert Reranker(Empty(), FakeCrossEncoder()).search("anything") == []


def test_default_retriever_is_hybrid_plus_rerank_of_the_top_20():
    retriever = build_retriever(make_index(), "rerank", FakeCrossEncoder())
    assert isinstance(retriever, Reranker) and retriever.pool == RERANK_POOL == 20
    assert retriever.base.mode == "hybrid"
    assert build_retriever(make_index(), "dense").mode == "dense"
