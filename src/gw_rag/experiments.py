"""Retrieval experiments on the DEVELOPMENT questions (eval/dev.jsonl), measured separately against the baseline.

  baseline : dense search, 1,600-character chunks (200 overlap)
  A        : hybrid search (BM25 + dense, reciprocal rank fusion, k = 60), same chunks
  B        : 800-character chunks (100 overlap), dense search and hybrid search
  (BM25 alone is shown for reference.)

Reported for each setting, over the answerable dev questions (multi-paper needs every passage):
  page level  = a retrieved chunk from the right paper AND page within the top k;
  paper level = a retrieved chunk from the right paper within the top k;
  hit@1, hit@5, hit@10; plus strict@5 (the chunk also contains the quote) and MRR (page level).
No model answers are involved. Never reads eval/test.jsonl.

Usage (from the project root):
    python -m gw_rag.experiments
"""

import json
import statistics
import sys

import numpy as np

from gw_rag.bm25 import BM25
from gw_rag.chunk import chunks_path
from gw_rag.evaluate import DEV, RESULTS_DIR, hit_at, load_questions, reciprocal_rank, retrieval_result
from gw_rag.extract import read_jsonl
from gw_rag.index import Index, embeddings_path, load_model
from gw_rag.retrieval import Retriever

KS = (1, 5, 10)
SETTINGS = [  # (label, chunk size, overlap, mode)
    ("baseline: dense, 1600/200", 1600, 200, "dense"),
    ("A: hybrid, 1600/200", 1600, 200, "hybrid"),
    ("B: dense, 800/100", 800, 100, "dense"),
    ("B: hybrid, 800/100", 800, 100, "hybrid"),
    ("(reference) BM25 only, 1600/200", 1600, 200, "bm25"),
    ("(reference) BM25 only, 800/100", 800, 100, "bm25"),
]


def measure(questions: list[dict], retriever, k: int = max(KS)) -> dict:
    """Hit counts and MRR for one setting."""
    results = []
    for row in questions:
        result = retrieval_result(row, retriever.search(row["question"], k))
        if result:
            results.append((row, result))
    n = len(results)
    out = {"n": n}
    for k_ in KS:
        out[f"page@{k_}"] = sum(hit_at(r["page_rank"], k_) for _, r in results)
        out[f"paper@{k_}"] = sum(hit_at(r["paper_rank"], k_) for _, r in results)
    out["strict@5"] = sum(hit_at(r["strict_rank"], 5) for _, r in results)
    out["mrr"] = statistics.mean(reciprocal_rank(r["page_rank"]) for _, r in results)
    out["per_question"] = {row["id"]: r for row, r in results}
    return out


def table(rows: list[tuple[str, dict]]) -> str:
    n = rows[0][1]["n"]
    head = f"{'setting':<34}" + "".join(f"{'page@' + str(k):>8}" for k in KS) + "".join(f"{'paper@' + str(k):>9}" for k in KS) \
        + f"{'strict@5':>10}{'MRR':>6}"
    lines = [f"hits out of {n} answerable dev questions", head]
    for label, m in rows:
        lines.append(f"{label:<34}" + "".join(f"{m[f'page@{k}']:>8}" for k in KS) + "".join(f"{m[f'paper@{k}']:>9}" for k in KS)
                     + f"{m['strict@5']:>10}{m['mrr']:>6.2f}")
    return "\n".join(lines)


def main() -> int:
    questions = load_questions(DEV)
    model = load_model()
    indexes, rows = {}, []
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
        rows.append((label, measure(questions, Retriever(index, mode, bm25))))
    report = table(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "experiments_dev.txt").write_text(report + "\n", encoding="utf-8")
    (RESULTS_DIR / "experiments_dev.json").write_text(json.dumps(
        {label: m for label, m in rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
