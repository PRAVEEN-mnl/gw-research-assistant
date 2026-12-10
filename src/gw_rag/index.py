"""Embedding index for retrieval (baseline v1): bge-small-en-v1.5, exact cosine search.

Build:  python -m gw_rag.index [chunks_800_100.jsonl]        (embeds data/processed/chunks.jsonl; 19 to 24 minutes on the 8 GB laptop CPU)
Output: data/processed/embeddings.npy  (one row per chunk, same order as chunks.jsonl)

Search is brute force: with a few thousand vectors one matrix product is exact and instant,
so there is no approximation error to explain. Vectors are normalised, so the dot product
is the cosine similarity.

Chunks longer than the model's 512 tokens are cut silently by the model; this is a known,
recorded limitation of baseline v1 (DECISIONS.md).
"""

import sys
import time
from pathlib import Path

import numpy as np

from gw_rag.chunk import CHUNKS_FILE
from gw_rag.extract import PROCESSED_DIR, read_jsonl

MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"
# bge recommends this prefix for short search queries (not for the passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_model():
    from sentence_transformers import SentenceTransformer  # imported here: heavy, and not needed by the tests
    return SentenceTransformer(MODEL, device="cpu")


def embed_texts(model, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Normalised float32 embeddings, one row per text."""
    return np.asarray(model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                   show_progress_bar=False), dtype=np.float32)


def embed_query(model, question: str) -> np.ndarray:
    return embed_texts(model, [QUERY_PREFIX + question])[0]


def top_k(embeddings: np.ndarray, query_vec: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    """Row numbers and cosine scores of the k most similar rows, best first."""
    scores = embeddings @ query_vec
    best = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in best]


class Index:
    """Chunks plus their embeddings; `search` returns the k best chunks for a question."""

    def __init__(self, chunks: list[dict], embeddings: np.ndarray, model):
        assert len(chunks) == len(embeddings), "chunks.jsonl and embeddings.npy are out of step: rebuild"
        self.chunks, self.embeddings, self.model = chunks, embeddings, model

    @classmethod
    def load(cls, chunks_file: Path = CHUNKS_FILE, embeddings_file: Path = EMBEDDINGS_FILE):
        return cls(read_jsonl(chunks_file), np.load(embeddings_file), load_model())

    def search(self, question: str, k: int = 5) -> list[dict]:
        hits = top_k(self.embeddings, embed_query(self.model, question), k)
        return [{**self.chunks[i], "score": score} for i, score in hits]


def embeddings_path(chunks_file: Path) -> Path:
    """chunks.jsonl -> embeddings.npy; chunks_800_100.jsonl -> embeddings_800_100.npy"""
    return chunks_file.with_name(chunks_file.name.replace("chunks", "embeddings").replace(".jsonl", ".npy"))


def main(argv: list[str]) -> int:
    chunks_file = PROCESSED_DIR / argv[1] if len(argv) > 1 else CHUNKS_FILE
    out = embeddings_path(chunks_file)
    chunks = read_jsonl(chunks_file)
    start = time.time()
    embeddings = embed_texts(load_model(), [c["text"] for c in chunks])
    np.save(out, embeddings)
    print(f"embedded {len(chunks)} chunks -> {embeddings.shape} in {time.time() - start:.0f} s, "
          f"saved to {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
