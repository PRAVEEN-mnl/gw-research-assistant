"""Split eval/questions.jsonl into a dev set (about 1/3) and a test set (about 2/3).

Why: the dev set is used to tune the system (chunk size, prompts, ...); the test set is
kept untouched for the final numbers, so the reported results are not tuned to them.

Method (stratified, repeatable): group the questions by question_type; inside each type,
shuffle with a fixed seed and give the first round(n / 3) questions to dev (at least 1 and
at most n - 1, so every type appears in both sets). The rest go to test. Each output file
keeps the original question order.

Usage (from the project root):
    python -m gw_rag.split_questions
"""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from gw_rag.download import ROOT

QUESTIONS = ROOT / "eval" / "questions.jsonl"
DEV = ROOT / "eval" / "dev.jsonl"
TEST = ROOT / "eval" / "test.jsonl"
SEED = 20261210
DEV_FRACTION = 1 / 3


def split(rows: list[dict], seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """Return (dev, test), stratified by question_type. Raises ValueError if a type has < 2 questions."""
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row["id"])
    rng = random.Random(seed)
    dev_ids = set()
    for qtype in sorted(by_type):  # sorted: the result does not depend on the file order of types
        ids = by_type[qtype]
        if len(ids) < 2:
            raise ValueError(f"question_type {qtype!r} has {len(ids)} question(s); need 2 to appear in both sets")
        n_dev = min(max(round(len(ids) * DEV_FRACTION), 1), len(ids) - 1)
        dev_ids.update(rng.sample(sorted(ids), n_dev))
    return ([r for r in rows if r["id"] in dev_ids], [r for r in rows if r["id"] not in dev_ids])


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> int:
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev, test = split(rows)
    write_rows(DEV, dev)
    write_rows(TEST, test)
    dev_c, test_c = Counter(r["question_type"] for r in dev), Counter(r["question_type"] for r in test)
    print(f"{'type':<14}{'dev':>5}{'test':>6}")
    for qtype in sorted(dev_c | test_c):
        print(f"{qtype:<14}{dev_c[qtype]:>5}{test_c[qtype]:>6}")
    print(f"{'total':<14}{len(dev):>5}{len(test):>6}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
