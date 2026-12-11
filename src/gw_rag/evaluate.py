"""Evaluate baseline v1 on the DEVELOPMENT questions (eval/dev.jsonl). Measure and report only:
no pass/fail thresholds for the baseline (owner's decision, DECISIONS.md).

This script refuses to read eval/test.jsonl unless it is started with --final-test. That mode is for the one
official run on the test set and is guarded: the code must be committed (the commit hash is saved with the
results), and results that already exist are never overwritten (a second run needs --tag).

Retrieval (automatic, no model):
  * hit@k   : a retrieved chunk is from the source paper AND the source page, within the top k (k = 1, 3, 5).
              Multi-paper questions need every required passage found.
  * strict  : in addition, the retrieved chunk contains the source quote (normalised as in check_quotes).
  * MRR     : mean reciprocal rank of the first right chunk (multi-paper: mean over the required passages).
  * papers  : share of the required papers found among the retrieved chunks.
Answers:
  * number questions: correct if the first number in the answer is within 2 % of the first number in the
    reference answer (citations are removed first). Mismatches are listed so the owner can check them.
  * unanswerable: the model should reply NOT_IN_SOURCES ("declined"); anything else counts as "invented".
  * all other types: written to a file for the owner to grade by hand (correct / partly / wrong).
Also logged: tokens, retrieval and answer time per question.

Usage (from the project root):
    python -m gw_rag.evaluate --retrieval-only     # no API key needed
    python -m gw_rag.evaluate                      # retrieval v1.1 (hybrid + rerank of the top 20) + answers with Claude Haiku
    python -m gw_rag.evaluate --mode hybrid        # hybrid without reranking (fast)
    python -m gw_rag.evaluate --mode dense         # the dense-only baseline
    python -m gw_rag.evaluate --final-test         # the official run on eval/test.jsonl (once; see DECISIONS.md)
    python -m gw_rag.evaluate --final-test --tag run2   # a second run, only to report run-to-run differences
"""

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from gw_rag.answer import answer_question, load_api_key
from gw_rag.check_quotes import normalize
from gw_rag.download import ROOT
from gw_rag.retrieval import MODES, build_retriever

DEV = ROOT / "eval" / "dev.jsonl"
TEST = ROOT / "eval" / "test.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"
K = 5
NUMBER_TOLERANCE = 0.02
_CITATION = re.compile(r"\[[\w./\-]+ p\.\d+\]")
_NUMBER = re.compile(r"(?<![\w.])[-+−]?\d[\d,]*(?:\.\d+)?")


def passages_of(row: dict) -> list[tuple[str, int, str]]:
    """The (paper, page, quote) passages a question needs; [] for unanswerable questions."""
    if row["source_arxiv_id"] is None:
        return []
    if isinstance(row["source_arxiv_id"], list):
        return list(zip(row["source_arxiv_id"], row["source_page"], row["source_quote"]))
    return [(row["source_arxiv_id"], row["source_page"], row["source_quote"])]


def retrieval_result(row: dict, hits: list[dict]) -> dict | None:
    """Per-passage ranks (1-based, None = not retrieved) for one question; None if unanswerable."""
    passages = passages_of(row)
    if not passages:
        return None
    page_rank, strict_rank, paper_rank, paper_found = [], [], [], []
    for arxiv_id, page, quote in passages:
        needle = normalize(quote)
        on_page = [i for i, h in enumerate(hits, 1) if h["arxiv_id"] == arxiv_id and h["page"] == page]
        page_rank.append(on_page[0] if on_page else None)
        strict = [i for i in on_page if needle in normalize(hits[i - 1]["text"])]
        strict_rank.append(strict[0] if strict else None)
        on_paper = [i for i, h in enumerate(hits, 1) if h["arxiv_id"] == arxiv_id]
        paper_rank.append(on_paper[0] if on_paper else None)
        paper_found.append(bool(on_paper))
    return {"page_rank": page_rank, "strict_rank": strict_rank, "paper_rank": paper_rank, "paper_found": paper_found}


def hit_at(ranks: list[int | None], k: int) -> bool:
    """True if every required passage was found within the top k."""
    return all(r is not None and r <= k for r in ranks)


def reciprocal_rank(ranks: list[int | None]) -> float:
    return sum(1 / r if r else 0.0 for r in ranks) / len(ranks)


def first_number(text: str) -> float | None:
    """The first number in the text after removing [id p.N] citations; '1,000' -> 1000, '−5' -> -5."""
    match = _NUMBER.search(_CITATION.sub("", text))
    if not match:
        return None
    return float(match.group().replace(",", "").replace("−", "-"))


def numbers_match(answer: str, reference: str, tolerance: float = NUMBER_TOLERANCE) -> bool | None:
    """True/False if the main numbers agree within the tolerance; None if either has no number."""
    got, want = first_number(answer), first_number(reference)
    if got is None or want is None:
        return None
    return abs(got - want) <= tolerance * abs(want) if want else got == 0


def load_questions(path: Path, allow_test: bool = False) -> list[dict]:
    if path.name == "test.jsonl" and not allow_test:
        raise SystemExit("Refusing to read eval/test.jsonl: the test set is only for the final evaluation (--final-test).")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pct(n: int, d: int) -> str:
    return f"{n}/{d} = {100 * n / d:.0f} %" if d else "n/a"


def summarize(records: list[dict]) -> str:
    """A plain-text report of the retrieval and answer measurements."""
    lines = []
    answerable = [r for r in records if r["retrieval"]]
    lines.append(f"Questions: {len(records)} ({len(answerable)} answerable, {len(records) - len(answerable)} unanswerable)\n")
    lines.append("RETRIEVAL (answerable questions; multi-paper needs every passage found)")
    by_type = defaultdict(list)
    for r in answerable:
        by_type[r["question_type"]].append(r)
    for name, group in [("all", answerable)] + sorted(by_type.items()):
        n = len(group)
        cells = [f"hit@{k} {pct(sum(hit_at(r['retrieval']['page_rank'], k) for r in group), n)}" for k in (1, 3, 5)]
        strict = pct(sum(hit_at(r['retrieval']['strict_rank'], K) for r in group), n)
        mrr = statistics.mean(reciprocal_rank(r["retrieval"]["page_rank"]) for r in group) if n else 0
        found = [f for r in group for f in r["retrieval"]["paper_found"]]
        lines.append(f"  {name:<13} n={n:<2} " + "; ".join(cells) + f"; strict@{K} {strict}; MRR {mrr:.2f}; "
                     f"papers found {pct(sum(found), len(found))}")
    if any("answer" in r for r in records):
        lines.append("\nANSWERS")
        numeric = [r for r in records if r["question_type"] == "number"]
        graded = [r for r in numeric if r["number_match"] is not None]
        lines.append(f"  number questions within 2 %: {pct(sum(r['number_match'] for r in graded), len(numeric))} "
                     f"({len(numeric) - len(graded)} not auto-gradable)")
        for r in numeric:
            if not r["number_match"]:
                lines.append(f"      check {r['id']}: reference {r['reference_answer']!r} | model {r['answer'][:90]!r}")
        unans = [r for r in records if r["question_type"] == "unanswerable"]
        lines.append(f"  unanswerable declined: {pct(sum(r['declined'] for r in unans), len(unans))} "
                     f"(the rest invented an answer)")
        lines.append(f"  answerable questions where the model declined: "
                     f"{pct(sum(r['declined'] for r in answerable), len(answerable))}")
        lines.append("  other types: graded by the owner in the grading file written with this report (dev_grading.csv or test_grading.csv)")
        times = sorted(r["seconds"] + r["retrieval_seconds"] for r in records)
        total_cost = sum(r["cost_usd"] for r in records)
        lines.append("\nCOST AND SPEED")
        lines.append(f"  tokens: input median {statistics.median(r['input_tokens'] for r in records):.0f} per question "
                     f"(total {sum(r['input_tokens'] for r in records)}), output total {sum(r['output_tokens'] for r in records)}")
        lines.append(f"  cost (Haiku price in gw_rag.answer): total ${total_cost:.4f}, average ${total_cost / len(records):.5f} per question")
        lines.append(f"  seconds per question (retrieval {statistics.mean(r['retrieval_seconds'] for r in records):.1f} + answer "
                     f"{statistics.mean(r['seconds'] for r in records):.1f}): average {statistics.mean(times):.1f}, "
                     f"median {statistics.median(times):.1f}, max {times[-1]:.1f}")
    return "\n".join(lines)


def write_grading_file(records: list[dict], path: Path, final_test: bool = False) -> None:
    """One row per non-number question: question, reference, model answer, cited pages; empty grade column.

    For the final test run (final_test=True) every question is listed, number questions included, with the
    automatic 2 % check shown, and an extra empty column 'citation supports answer (yes/no)' for the owner:
    an answer only counts as fully correct if it matches the reference AND its citation supports it."""
    header = ["id", "question_type", "question", "reference_answer", "model_answer", "cited_pages", "source_pages"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel opens it correctly
        writer = csv.writer(f)
        writer.writerow(header + (["auto check (numbers within 2 %)"] if final_test else [])
                        + ["grade (correct / partly / wrong)"] + (["citation supports answer (yes/no)"] if final_test else []))
        for r in records:
            if r["question_type"] == "number" and not final_test:
                continue
            cited = "; ".join(f"{a} p.{p}" for a, p in r["cited"])
            source = "; ".join(f"{a} p.{p}" for a, p, _ in passages_of(r))
            row = [r["id"], r["question_type"], r["question"], r["reference_answer"], r["answer"],
                   cited, source or "(none: unanswerable)"]
            if final_test:
                auto = r.get("number_match")
                row.append("" if r["question_type"] != "number" else ("n/a" if auto is None else ("yes" if auto else "no")))
            writer.writerow(row + [""] + ([""] if final_test else []))


def run(questions: list[dict], index, client=None, k: int = K) -> list[dict]:
    records = []
    for row in questions:
        start = time.time()
        hits = index.search(row["question"], k)
        record = {**row, "retrieval": retrieval_result(row, hits), "retrieval_seconds": round(time.time() - start, 3),
                  "retrieved": [{"chunk_id": h["chunk_id"], "score": round(h["score"], 4)} for h in hits]}
        if client is not None:
            record.update(answer_question(client, row["question"], hits))
            if row["question_type"] == "number":
                record["number_match"] = numbers_match(record["answer"], row["reference_answer"])
        records.append(record)
    return records


def git_state() -> tuple[str, list[str]]:
    """(commit hash, modified tracked files). Untracked files are ignored (results, .env, ...)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return git("rev-parse", "HEAD").strip(), [line for line in git("status", "--porcelain", "--untracked-files=no").splitlines() if line]


def final_test_guard(args, results_dir: Path, state: tuple[str, list[str]]) -> str:
    """Checks for the official test run; returns the result file stem or raises SystemExit with the reason."""
    if args.ids or args.retrieval_only or args.compare:
        raise SystemExit("--final-test runs all test questions with the model: do not combine it with --ids, --retrieval-only or --compare.")
    if args.questions != DEV:
        raise SystemExit("--final-test always uses eval/test.jsonl: do not give --questions.")
    if args.mode != "rerank":
        raise SystemExit("--final-test uses the frozen retrieval (hybrid + rerank of the top 20); do not give --mode.")
    commit, dirty = state
    if dirty:
        raise SystemExit("--final-test needs committed code (the commit is saved with the results); modified files:\n  " + "\n  ".join(dirty))
    stem = "test" + (f"_{args.tag}" if args.tag else "")
    if (results_dir / f"{stem}_results.jsonl").exists():
        raise SystemExit(f"{stem}_results.jsonl already exists. The first run is the official result and is never overwritten; "
                         "a second run (only to report run-to-run differences) needs --tag, for example --tag run2.")
    return stem


RESULT_SUFFIXES = ("_results.jsonl", "_summary.txt", "_grading.csv", "_run_info.json")


def check_no_overwrite(results_dir: Path, stem: str, overwrite: bool) -> None:
    """Stop before any work if result files with this stem exist (a rerun once destroyed hand grades); --overwrite allows it."""
    existing = [results_dir / (stem + suffix) for suffix in RESULT_SUFFIXES if (results_dir / (stem + suffix)).exists()]
    if existing and not overwrite:
        raise SystemExit("Result files already exist and would be overwritten (they may hold hand grades):\n  "
                         + "\n  ".join(path.name for path in existing)
                         + "\nGive --tag NAME to write to new files, or --overwrite to replace them.")


def read_results(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compare_runs(first: list[dict], second: list[dict]) -> dict:
    """How the model's answers differ between two runs of the same questions (Haiku 5.5 has no temperature control)."""
    pairs = list(zip(first, second))
    assert [a["id"] for a, _ in pairs] == [b["id"] for _, b in pairs], "the runs cover different questions"
    return {
        "n": len(pairs),
        "same_retrieval": [a["id"] for a, b in pairs if a["retrieved"] == b["retrieved"]],
        "identical_text": [a["id"] for a, b in pairs if a["answer"] == b["answer"]],
        "different_text": [a["id"] for a, b in pairs if a["answer"] != b["answer"]],
        "different_citations": [a["id"] for a, b in pairs if set(map(tuple, a["cited"])) != set(map(tuple, b["cited"]))],
        "different_decline": [a["id"] for a, b in pairs if a["declined"] != b["declined"]],
        "different_number": [a["id"] for a, b in pairs
                             if a["question_type"] == "number" and first_number(a["answer"]) != first_number(b["answer"])],
    }


def compare_report(first: list[dict], second: list[dict]) -> str:
    c = compare_runs(first, second)
    n = c["n"]
    lines = [f"RUN-TO-RUN DIFFERENCES over {n} questions",
             f"  same retrieved chunks in the same order: {pct(len(c['same_retrieval']), n)}",
             f"  answer text identical: {pct(len(c['identical_text']), n)}; different wording: {len(c['different_text'])} {c['different_text']}",
             f"  different cited papers/pages: {len(c['different_citations'])} {c['different_citations']}",
             f"  different decision to decline: {len(c['different_decline'])} {c['different_decline']}",
             f"  number questions with a different first number: {len(c['different_number'])} {c['different_number']}"]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--retrieval-only", action="store_true", help="skip the model calls (no API key needed)")
    parser.add_argument("--questions", type=Path, default=DEV)
    parser.add_argument("--final-test", action="store_true",
                        help="the official run on eval/test.jsonl (guarded; see DECISIONS.md)")
    parser.add_argument("--tag", help="added to the result file names, so that a second run does not overwrite the first")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing result files with the same name (by default the run stops instead)")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("RUN1", "RUN2"),
                        help="compare two saved result files (no retrieval, no model) and exit")
    parser.add_argument("--ids", nargs="+", metavar="ID", help="run only these question ids (a trial run; own result files)")
    parser.add_argument("--mode", choices=MODES + ("rerank",), default="rerank",
                        help="retrieval method; the default is retrieval v1.1 (hybrid RRF k=60, top 20 reranked)")
    args = parser.parse_args(argv[1:])
    if args.compare:
        print(compare_report(*[read_results(path) for path in args.compare]))
        return 0
    stem_override = None
    if args.final_test:
        stem_override = final_test_guard(args, RESULTS_DIR, git_state())
        args.questions = TEST
    if args.final_test and args.overwrite:
        raise SystemExit("--final-test never overwrites results: do not give --overwrite.")
    stem = stem_override or (("dev_retrieval_only" if args.retrieval_only else "dev") + ("_subset" if args.ids else "")
                             + (f"_{args.tag}" if args.tag else ""))
    check_no_overwrite(RESULTS_DIR, stem, args.overwrite)  # before the slow retrieval and the paid model calls
    questions = load_questions(args.questions, allow_test=args.final_test)
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
        missing = set(args.ids) - {q["id"] for q in questions}
        if missing:
            raise SystemExit(f"Unknown question ids: {sorted(missing)}")

    client = None
    if not args.retrieval_only:
        key = load_api_key()
        if key is None:
            print("No ANTHROPIC_API_KEY in the environment or in .env; nothing was run. "
                  "Use --retrieval-only to measure retrieval without the model.", file=sys.stderr)
            return 2
        import anthropic
        client = anthropic.Anthropic(api_key=key)

    from gw_rag.index import Index
    records = run(questions, build_retriever(Index.load(), args.mode), client)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{stem}_results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    report = summarize(records)
    (RESULTS_DIR / f"{stem}_summary.txt").write_text(report + "\n", encoding="utf-8")
    if client:
        write_grading_file(records, RESULTS_DIR / f"{stem}_grading.csv", final_test=args.final_test)
    if args.final_test:  # what exactly was run, saved next to the results
        from gw_rag.answer import MODEL
        from gw_rag.retrieval import RERANK_POOL, RRF_K
        (RESULTS_DIR / f"{stem}_run_info.json").write_text(json.dumps({
            "commit": git_state()[0], "date": time.strftime("%Y-%m-%d %H:%M:%S"), "model": MODEL, "mode": args.mode,
            "top_k_to_model": K, "rerank_pool": RERANK_POOL, "rrf_k": RRF_K, "questions": len(records)}, indent=1), encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
