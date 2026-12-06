"""Check that every source_quote in eval/questions.jsonl really appears in the extracted
text of the stated paper and page.

Why: the evaluation measures whether retrieval finds the right passage. If a quote does not
match the extracted text (typo, wrong page, damaged equation), that question cannot be scored
fairly, so we find out before running anything.

Matching is tolerant of the known extraction noise (see docs/data_notes.md): both the quote
and the page text are normalised before comparing, so differences in whitespace, line-break
hyphenation, dash/quote styles, upper/lower case, detached accents and the font
mix-ups ('þ' for '+', '¼' for '=', 'ð' 'Þ' for brackets) are ignored. Anything beyond
that is reported as a failure, never silently accepted. Minus signs and digits are NOT
ignored: '-180' and '180' are different, because a dropped sign changes a number.

Usage (from the project root):
    python -m gw_rag.check_quotes [eval/questions.jsonl]
"""

import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from gw_rag.download import ROOT
from gw_rag.extract import PROCESSED_DIR, processed_path, read_jsonl

QUESTIONS = ROOT / "eval" / "questions.jsonl"
REQUIRED_FIELDS = ["id", "question", "reference_answer", "source_arxiv_id",
                   "source_page", "source_quote", "question_type"]
QUESTION_TYPES = {"fact", "number", "comparison", "multi-paper", "unanswerable"}

# Characters ignored when comparing: whitespace, quotes, and accent marks that extraction
# leaves detached from their letter. Hyphens are treated separately (see normalize).
_IGNORED = set(" \t\r\n\u00a0'\"\u2018\u2019\u201c\u201d`\u00b4\u00a8\u02c6\u02dc\u00b8\u02d9")
# All hyphen, dash and minus characters are treated as the same '-'.
_DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"})
# A hyphen between two letters ('matched-filter', or a line-break hyphenation 'grav-/itational')
# is ignored; a minus or range dash next to a digit is kept, so '-180' and '180' stay different.
_LETTER_HYPHEN = re.compile(r"(?<=[^\W\d_])-(?=[^\W\d_])")
# Symbols that PDF fonts map to the wrong character; map them back before comparing.
_SYMBOLS = str.maketrans({"þ": "+", "¼": "=", "ð": "(", "Þ": ")"})

# Result statuses
OK = "ok"
SKIPPED = "skipped"                 # unanswerable question: no source to check
WRONG_PAGE = "found-on-other-page"  # the quote exists in the paper, but not on the stated page
NOT_FOUND = "not-found"
NO_PAPER = "no-extracted-text"      # data/processed/<id>.jsonl is missing
BAD_PAGE = "page-out-of-range"
INVALID = "invalid-row"


@dataclass
class Result:
    row_id: str
    status: str
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status in (OK, SKIPPED)


def normalize(text: str) -> str:
    """Reduce text to its significant characters (see module docstring)."""
    text = unicodedata.normalize("NFKD", text).translate(_SYMBOLS).translate(_DASHES)  # NFKD splits ligatures
    text = "".join(ch for ch in text.lower() if ch not in _IGNORED and not unicodedata.combining(ch))
    return _LETTER_HYPHEN.sub("", text)


def check_passage(arxiv_id: str, page: int, quote: str, processed_dir: Path) -> tuple[str, str]:
    """Check one (paper, page, quote). Returns (status, detail)."""
    path = processed_path(processed_dir, arxiv_id)
    if not path.exists():
        return NO_PAPER, f"{path.name} not found; run the extraction first"
    pages = read_jsonl(path)
    if not 1 <= page <= len(pages):
        return BAD_PAGE, f"{arxiv_id} has {len(pages)} pages, row says page {page}"
    needle = normalize(quote)
    if not needle:
        return INVALID, "source_quote is empty after normalisation"
    haystacks = [normalize(rec["text"]) for rec in pages]
    if needle in haystacks[page - 1]:
        return OK, f"{arxiv_id} p.{page}"
    elsewhere = [i + 1 for i, h in enumerate(haystacks) if needle in h]
    if elsewhere:
        return WRONG_PAGE, f"quote found on p.{', '.join(map(str, elsewhere))} (row says p.{page})"
    # Not found anywhere: say how close the best match on the stated page is.
    hay = haystacks[page - 1]
    longest = SequenceMatcher(None, needle, hay, autojunk=False).find_longest_match(0, len(needle), 0, len(hay)).size
    return NOT_FOUND, (f"not on p.{page} nor anywhere in {arxiv_id}; the longest matching run "
                       f"covers {longest / len(needle):.0%} of the quote (quote may span a page break, "
                       f"or contain text damaged by extraction)")


def check_row(row: dict, processed_dir: Path) -> list[Result]:
    """Check one question row; multi-paper rows with list fields give one result per passage."""
    row_id = str(row.get("id", "?"))
    missing = [f for f in REQUIRED_FIELDS if f not in row]
    if missing:
        return [Result(row_id, INVALID, f"missing fields: {', '.join(missing)}")]
    if row["question_type"] not in QUESTION_TYPES:
        return [Result(row_id, INVALID, f"unknown question_type {row['question_type']!r}")]

    sources = [row["source_arxiv_id"], row["source_page"], row["source_quote"]]
    if row["question_type"] == "unanswerable":
        if any(s is not None for s in sources):
            return [Result(row_id, INVALID, "unanswerable rows must have null source_* fields")]
        return [Result(row_id, SKIPPED, "unanswerable: nothing to check")]
    if any(s is None for s in sources):
        return [Result(row_id, INVALID, "source_arxiv_id, source_page and source_quote are required")]

    # Multi-paper rows use equal-length lists; every other row uses single values.
    if all(isinstance(s, list) for s in sources):
        if len({len(s) for s in sources}) != 1 or not sources[0]:
            return [Result(row_id, INVALID, "list-valued source_* fields must be non-empty and of equal length")]
        passages = list(zip(*sources))
    elif not any(isinstance(s, list) for s in sources):
        passages = [tuple(sources)]
    else:
        return [Result(row_id, INVALID, "source_* fields must be all lists or all single values")]

    results = []
    for arxiv_id, page, quote in passages:
        if not (isinstance(arxiv_id, str) and isinstance(page, int) and isinstance(quote, str)):
            results.append(Result(row_id, INVALID, "source_arxiv_id/quote must be text and source_page an integer"))
            continue
        status, detail = check_passage(arxiv_id, page, quote, processed_dir)
        results.append(Result(row_id, status, detail))
    return results


def check_file(questions_path: Path, processed_dir: Path) -> list[Result]:
    """Check every row of a questions file (JSON lines). Blank lines are ignored."""
    results = []
    for number, line in enumerate(questions_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as err:
            results.append(Result(f"line {number}", INVALID, f"not valid JSON: {err}"))
            continue
        results.extend(check_row(row, processed_dir))
    return results


def report(results: list[Result]) -> int:
    """Print one line per check and a summary. Returns 0 if all passed, else 1."""
    for r in results:
        print(f"{'PASS' if r.passed else 'FAIL'}  {r.row_id:<12} {r.status:<20} {r.detail}")
    failed = [r for r in results if not r.passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed"
          + (f"; failing rows: {', '.join(sorted({r.row_id for r in failed}))}" if failed else ""))
    return 1 if failed else 0


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else QUESTIONS
    return report(check_file(path, PROCESSED_DIR))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
