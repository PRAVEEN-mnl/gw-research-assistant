"""Retrieval methods compared in the experiments (DECISIONS.md): dense, BM25 and hybrid.

  dense  : cosine similarity of the question embedding with the chunk embeddings (the baseline)
  bm25   : keyword score (gw_rag.bm25)
  hybrid : reciprocal rank fusion (RRF) of the dense and the BM25 rankings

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
