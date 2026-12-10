"""Retrieval methods compared in the experiments (DECISIONS.md): dense, BM25 and hybrid.

  dense  : cosine similarity of the question embedding with the chunk embeddings (the baseline)
  bm25   : keyword score (gw_rag.bm25)
  hybrid : reciprocal rank fusion (RRF) of the dense and the BM25 rankings
  rerank : (experiment C) take the top 30 of another retriever and re-order them with a cross-encoder,
           a small model that reads the question and one chunk together and scores how well the chunk answers it

RRF gives every chunk the score  sum over rankings of 1 / (k + rank)  with k = 60 (the usual
value) and sorts by that sum. It uses only ranks, so the two score scales never have to be
mixed. A chunk that BM25 does not match at all (score 0) only gets credit from the dense ranking.
"""

import numpy as np

from gw_rag.bm25 import BM25
from gw_rag.index import Index, embed_query

RRF_K = 60
MODES = ("dense", "bm25", "hybrid")


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse rankings (each a list of chunk numbers, best first). Returns (chunk number, score), best first."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, number in enumerate(ranking, start=1):
            fused[number] = fused.get(number, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def ranking_from_scores(scores: np.ndarray, only_positive: bool = False) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    return [int(i) for i in order if scores[i] > 0] if only_positive else [int(i) for i in order]


class Retriever:
    """Same `search(question, k)` interface as gw_rag.index.Index, so evaluate.run can use it."""

    def __init__(self, index: Index, mode: str = "dense", bm25: BM25 | None = None):
        assert mode in MODES, mode
        self.index, self.mode = index, mode
        self.bm25 = bm25 or (BM25([c["text"] for c in index.chunks]) if mode != "dense" else None)

    def search(self, question: str, k: int = 5) -> list[dict]:
        dense = bm25 = None
        if self.mode in ("dense", "hybrid"):
            dense = self.index.embeddings @ embed_query(self.index.model, question)
        if self.mode in ("bm25", "hybrid"):
            bm25 = self.bm25.scores(question)
        if self.mode == "dense":
            hits = [(i, float(dense[i])) for i in ranking_from_scores(dense)[:k]]
        elif self.mode == "bm25":
            hits = [(i, float(bm25[i])) for i in ranking_from_scores(bm25, only_positive=True)[:k]]
        else:
            hits = rrf([ranking_from_scores(dense), ranking_from_scores(bm25, only_positive=True)])[:k]
        return [{**self.index.chunks[i], "score": score} for i, score in hits]


CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_POOL = 20  # retrieval v1.1: the top 20 hybrid results are reranked (DECISIONS.md)


def load_cross_encoder(name: str = CROSS_ENCODER):
    from sentence_transformers import CrossEncoder  # imported here: heavy, and not needed by the tests
    return CrossEncoder(name, device="cpu", max_length=512)


class Reranker:
    """Re-orders the top `pool` results of `base` with a cross-encoder; same `search` interface as Retriever."""

    def __init__(self, base: Retriever, cross_encoder, pool: int = 30, batch_size: int = 8):
        self.base, self.cross_encoder, self.pool, self.batch_size = base, cross_encoder, pool, batch_size

    def search(self, question: str, k: int = 5) -> list[dict]:
        candidates = self.base.search(question, self.pool)
        if not candidates:
            return []
        scores = self.cross_encoder.predict([(question, c["text"]) for c in candidates],
                                            batch_size=self.batch_size, show_progress_bar=False)
        order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))  # ties keep the base order
        return [{**candidates[i], "score": float(scores[i])} for i in order[:k]]


def build_retriever(index: Index, mode: str = "rerank", cross_encoder=None):
    """The retriever for a mode: dense, bm25, hybrid, or rerank (= retrieval v1.1: hybrid, then rerank the top RERANK_POOL)."""
    if mode != "rerank":
        return Retriever(index, mode)
    return Reranker(Retriever(index, "hybrid"), cross_encoder or load_cross_encoder(), pool=RERANK_POOL)
