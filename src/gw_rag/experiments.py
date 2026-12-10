"""Retrieval experiments on the DEVELOPMENT questions (eval/dev.jsonl), measured separately against the baseline.

  baseline : dense search, 1,600-character chunks (200 overlap)
  A        : hybrid search (BM25 + dense, reciprocal rank fusion, k = 60), same chunks
  B        : 800-character chunks (100 overlap), dense search and hybrid search
  C        : rerank the top 30 hybrid results (1,600/200 chunks) with a cross-encoder
  (BM25 alone is shown for reference.)

Reported for each setting, over the answerable dev questions (multi-paper needs every passage):
  page level  = a retrieved chunk from the right paper AND page within the top k;
  paper level = a retrieved chunk from the right paper within the top k;
  hit@1, hit@5, hit@10; plus strict@5 (the chunk also contains the quote) and MRR (page level).
No model answers are involved. Never reads eval/test.jsonl.

Usage (from the project root):
    python -m gw_rag.experiments          # baseline, A, B, C
    python -m gw_rag.experiments sweep    # C with a reranked pool of 10, 15, 30 and 50 results
    python -m gw_rag.experiments sweep 20 # the same for the given pool sizes only (own result files)
"""

import json
import statistics
import sys
import time

import numpy as np

from gw_rag.bm25 import BM25
from gw_rag.chunk import chunks_path
from gw_rag.evaluate import DEV, RESULTS_DIR, hit_at, load_questions, reciprocal_rank, retrieval_result
from gw_rag.extract import read_jsonl
from gw_rag.index import Index, embeddings_path, load_model
from gw_rag.retrieval import Reranker, Retriever, load_cross_encoder

KS = (1, 5, 10)
SETTINGS = [  # (label, chunk size, overlap, mode)
    ("baseline: dense, 1600/200", 1600, 200, "dense"),
    ("A: hybrid, 1600/200", 1600, 200, "hybrid"),
    ("C: A + cross-encoder rerank of top 30", 1600, 200, "rerank"),
    ("B: dense, 800/100", 800, 100, "dense"),
    ("B: hybrid, 800/100", 800, 100, "hybrid"),
    ("(reference) BM25 only, 1600/200", 1600, 200, "bm25"),
    ("(reference) BM25 only, 800/100", 800, 100, "bm25"),
]


def measure(questions: list[dict], retriever, k: int = max(KS)) -> dict:
    """Hit counts and MRR for one setting."""
    results, seconds = [], []
    for row in questions:
        start = time.perf_counter()
        hits = retriever.search(row["question"], k)
        seconds.append(time.perf_counter() - start)  # search time only; models are already loaded
        result = retrieval_result(row, hits)
        if result:
            results.append((row, result))
    n = len(results)
    out = {"n": n}
    for k_ in KS:
        out[f"page@{k_}"] = sum(hit_at(r["page_rank"], k_) for _, r in results)
        out[f"paper@{k_}"] = sum(hit_at(r["paper_rank"], k_) for _, r in results)
    out["strict@5"] = sum(hit_at(r["strict_rank"], 5) for _, r in results)
    out["seconds_median"], out["seconds_max"] = statistics.median(seconds), max(seconds)
    out["mrr"] = statistics.mean(reciprocal_rank(r["page_rank"]) for _, r in results)
    out["per_question"] = {row["id"]: r for row, r in results}
    return out


def pool_recall(questions: list[dict], retriever, pool: int = 30) -> str:
    """How many answerable questions have their right page / paper inside the candidate pool at all."""
    found = [r for r in (retrieval_result(q, retriever.search(q["question"], pool)) for q in questions) if r]
    return (f"candidate pool (top {pool} of the hybrid search): right page in the pool for "
            f"{sum(hit_at(r['page_rank'], pool) for r in found)} of {len(found)} questions, "
            f"right paper for {sum(hit_at(r['paper_rank'], pool) for r in found)}")


def table(rows: list[tuple[str, dict]], show_max_seconds: bool = False) -> str:
    n = rows[0][1]["n"]
    head = f"{'setting':<34}" + "".join(f"{'page@' + str(k):>8}" for k in KS) + "".join(f"{'paper@' + str(k):>9}" for k in KS) \
        + f"{'strict@5':>10}{'MRR':>6}{'s/query':>9}" + (f"{'max s':>7}" if show_max_seconds else "")
    lines = [f"hits out of {n} answerable dev questions", head]
    for label, m in rows:
        lines.append(f"{label:<34}" + "".join(f"{m[f'page@{k}']:>8}" for k in KS) + "".join(f"{m[f'paper@{k}']:>9}" for k in KS)
                     + f"{m['strict@5']:>10}{m['mrr']:>6.2f}{m['seconds_median']:>9.2f}"
                     + (f"{m['seconds_max']:>7.2f}" if show_max_seconds else ""))
    return "\n".join(lines)


POOLS = (10, 15, 30, 50)


def sweep(pools: tuple[int, ...] = POOLS) -> int:
    """Experiment C with different pool sizes: speed against quality, 1,600/200 chunks, hybrid candidates."""
    questions = load_questions(DEV)
    model = load_model()
    chunks = read_jsonl(chunks_path(1600, 200))
    index = Index(chunks, np.load(embeddings_path(chunks_path(1600, 200))), model)
    hybrid = Retriever(index, "hybrid", BM25([c["text"] for c in chunks]))
    cross_encoder = load_cross_encoder()
    cross_encoder.predict([("warm-up", "warm-up text")], show_progress_bar=False)  # first call is slower; keep it out of the timings
    rows, pool_lines = [], []
    for pool in pools:
        rows.append((f"C: rerank top {pool}", measure(questions, Reranker(hybrid, cross_encoder, pool=pool, batch_size=8))))
        found = [r for r in (retrieval_result(q, hybrid.search(q["question"], pool)) for q in questions) if r]
        pool_lines.append(f"  top {pool:<3} of hybrid: right page inside for {sum(hit_at(r['page_rank'], pool) for r in found)} of "
                     f"{len(found)}, right paper for {sum(hit_at(r['paper_rank'], pool) for r in found)}")
    report = table(rows, show_max_seconds=True) + "\n\ncandidate pool recall (the most a reranker of that pool could reach):\n" + "\n".join(pool_lines)
    RESULTS_DIR.mkdir(exist_ok=True)
    stem = "rerank_sweep_dev" + ("" if pools == POOLS else "_" + "_".join(map(str, pools)))
    (RESULTS_DIR / f"{stem}.txt").write_text(report + "\n", encoding="utf-8")
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps({l: m for l, m in rows}, indent=1), encoding="utf-8")
    print(report)
    return 0


def main(argv: list[str]) -> int:
    if len(argv) > 1 and argv[1] == "sweep":
        return sweep(tuple(int(n) for n in argv[2:]) or POOLS)
    questions = load_questions(DEV)
    model = load_model()
    indexes, rows, pool_report = {}, [], ""
    for label, size, overlap, mode in SETTINGS:
        chunks_file = chunks_path(size, overlap)
        emb_file = embeddings_path(chunks_file)
        if mode != "bm25" and not emb_file.exists():
            print(f"skipped '{label}': {emb_file.name} not built yet", file=sys.stderr)
            continue
        if (size, overlap) not in indexes:
            chunks = read_jsonl(chunks_file)
            embeddings = np.load(emb_file) if emb_file.exists() else np.zeros((len(chunks), 1), dtype=np.float32)
            indexes[(size, overlap)] = (Index(chunks, embeddings, model), BM25([c["text"] for c in chunks]))
        index, bm25 = indexes[(size, overlap)]
        if mode == "rerank":  # experiment C: cross-encoder over the top 30 hybrid results, small batches
            retriever = Reranker(Retriever(index, "hybrid", bm25), load_cross_encoder(), pool=30, batch_size=8)
        else:
            retriever = Retriever(index, mode, bm25)
        rows.append((label, measure(questions, retriever)))
        if mode == "hybrid" and (size, overlap) == (1600, 200):
            pool_report = pool_recall(questions, retriever)  # the most a reranker of the top 30 could reach
    report = table(rows) + "\n" + pool_report
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "experiments_dev.txt").write_text(report + "\n", encoding="utf-8")
    (RESULTS_DIR / "experiments_dev.json").write_text(json.dumps(
        {label: m for label, m in rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
