"""Tests for gw_rag.index with a tiny fake embedding model (no download, no network)."""

import numpy as np

from gw_rag.index import QUERY_PREFIX, Index, embed_texts, top_k


class FakeModel:
    """Maps each text to a 3-d vector from its first letter: 'a' -> x axis, 'b' -> y, otherwise z."""

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        axis = {"a": 0, "b": 1}
        out = np.zeros((len(texts), 3))
        for row, text in enumerate(texts):
            first = text.removeprefix(QUERY_PREFIX)[:1]
            out[row, axis.get(first, 2)] = 1.0
        return out


def test_top_k_orders_by_similarity_and_limits_k():
    emb = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    assert [i for i, _ in top_k(emb, np.array([1, 0], dtype=np.float32), k=2)] == [0, 1]
    assert [i for i, _ in top_k(emb, np.array([0, 1], dtype=np.float32), k=5)] == [2, 1, 0]


def test_embed_texts_returns_float32_matrix():
    out = embed_texts(FakeModel(), ["a", "b"])
    assert out.dtype == np.float32 and out.shape == (2, 3)


def test_search_returns_chunk_with_score():
    chunks = [{"chunk_id": "x:p1:c0", "text": "apple"}, {"chunk_id": "x:p1:c1", "text": "banana"}]
    model = FakeModel()
    index = Index(chunks, embed_texts(model, [c["text"] for c in chunks]), model)
    hits = index.search("bananas, please", k=1)
    assert hits[0]["chunk_id"] == "x:p1:c1" and hits[0]["score"] > 0.99
