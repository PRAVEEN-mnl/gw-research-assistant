"""Convert the owner's spreadsheet (eval/questions_draft.csv) into eval/questions.jsonl,
then run the quote checker on the result.

The converter never writes or changes question content. It only
  * reads the 7 columns (id, question, reference_answer, source_arxiv_id, source_page,
    source_quote, question_type) and strips spaces around each cell,
  * turns an empty source cell into null, and source_page into an integer,
  * splits multi-paper fields on ';' into lists (a ';' that belongs to a quote is written
    as '\\;' in the spreadsheet),
  * refuses to write anything if any row is malformed, and lists every problem.

Spreadsheet export: "CSV UTF-8", comma-separated, one header row (column names in any
order, upper/lower case does not matter).

Usage (from the project root):
    python -m gw_rag.convert_questions [draft.csv] [questions.jsonl]
"""

import csv
import json
import re
import sys
from pathlib import Path

from gw_rag.check_quotes import check_file, report
from gw_rag.download import ROOT
from gw_rag.extract import PROCESSED_DIR

DRAFT = ROOT / "eval" / "questions_draft.csv"
OUTPUT = ROOT / "eval" / "questions.jsonl"
COLUMNS = ["id", "question", "reference_answer", "source_arxiv_id", "source_page",
           "source_quote", "question_type"]
SOURCE_FIELDS = ["source_arxiv_id", "source_page", "source_quote"]
ALWAYS_REQUIRED = ["id", "question", "reference_answer", "question_type"]

# A ';' not preceded by a backslash separates list items; '\;' is a literal semicolon.
_SPLIT_UNESCAPED = re.compile(r"(?<!\\);")


class ConversionError(Exception):
    """The draft could not be converted; `problems` lists every issue found."""

    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


def split_list(cell: str) -> list[str]:
    """'a; b ;c' -> ['a', 'b', 'c'];  'x \\; y; z' -> ['x ; y', 'z']  (escaped semicolon kept)."""
    return [part.replace("\\;", ";").strip() for part in _SPLIT_UNESCAPED.split(cell)]


def parse_page(text: str) -> int:
    """'12' -> 12; '12.0' (a spreadsheet habit) -> 12; anything else raises ValueError."""
    number = float(text)
    if not number.is_integer() or number < 1:
        raise ValueError(text)
    return int(number)


def convert_row(raw: dict[str, str], row_number: int) -> tuple[dict | None, list[str]]:
    """Convert one spreadsheet row. Returns (row or None, problems)."""
    where = f"row {row_number} (id {raw['id']!r})" if raw["id"] else f"row {row_number}"
    problems = [f"{where}: '{f}' is empty" for f in ALWAYS_REQUIRED if not raw[f]]
    row = {f: raw[f] for f in COLUMNS}
    row["question_type"] = raw["question_type"].lower()  # 'Number' and 'number' are the same type

    cells = {f: raw[f] for f in SOURCE_FIELDS}
    is_list = row["question_type"] == "multi-paper" or ";" in cells["source_arxiv_id"] or ";" in cells["source_page"]
    try:
        if is_list:
            ids = split_list(cells["source_arxiv_id"]) if cells["source_arxiv_id"] else []
            pages = split_list(cells["source_page"]) if cells["source_page"] else []
            quotes = split_list(cells["source_quote"]) if cells["source_quote"] else []
            if not (len(ids) == len(pages) == len(quotes)):
                problems.append(f"{where}: list fields have different lengths: {len(ids)} source_arxiv_id, "
                                f"{len(pages)} source_page, {len(quotes)} source_quote "
                                f"(a ';' inside a quote must be written as '\\;')")
            row["source_arxiv_id"] = ids or None
            row["source_page"] = [parse_page(p) for p in pages] or None
            row["source_quote"] = quotes or None
        else:
            row["source_arxiv_id"] = cells["source_arxiv_id"] or None
            row["source_page"] = parse_page(cells["source_page"]) if cells["source_page"] else None
            row["source_quote"] = cells["source_quote"] or None  # a ';' in a quote is just text here
    except ValueError as err:
        problems.append(f"{where}: source_page must be a whole number of 1 or more, got {err}")
    return (None if problems else row), problems


def read_draft(draft_path: Path) -> list[dict]:
    """Read and convert the whole spreadsheet. Raises ConversionError listing all problems."""
    with draft_path.open(newline="", encoding="utf-8-sig") as f:  # utf-8-sig drops an Excel BOM
        reader = csv.DictReader(f)
        header = [(h or "").strip().lower() for h in (reader.fieldnames or [])]
        missing = [c for c in COLUMNS if c not in header]
        extra = [h for h in header if h not in COLUMNS]
        if missing or extra:
            raise ConversionError([f"header must have exactly the columns {COLUMNS}; "
                                   f"missing: {missing or 'none'}, unexpected: {extra or 'none'}"])
        reader.fieldnames = header
        rows, problems, seen = [], [], set()
        for number, raw in enumerate(reader, start=2):  # row 1 is the header, as in the spreadsheet
            cells = {k: (v or "").strip() for k, v in raw.items() if k is not None}
            if not any(cells.values()):
                continue  # blank spreadsheet row
            row, row_problems = convert_row(cells, number)
            problems += row_problems
            if cells["id"] and cells["id"] in seen:
                problems.append(f"row {number}: duplicate id {cells['id']!r}")
            seen.add(cells["id"])
            if row is not None:
                rows.append(row)
    if problems:
        raise ConversionError(problems)
    return rows


def convert(draft_path: Path, output_path: Path) -> int:
    """Convert the draft and write the JSON-lines file. Returns the number of questions.
    Nothing is written if any row has a problem."""
    rows = read_draft(draft_path)
    output_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return len(rows)


def main(argv: list[str]) -> int:
    draft = Path(argv[1]) if len(argv) > 1 else DRAFT
    output = Path(argv[2]) if len(argv) > 2 else OUTPUT
    if not draft.exists():
        print(f"No draft found at {draft}", file=sys.stderr)
        return 2
    try:
        count = convert(draft, output)
    except ConversionError as err:
        print(f"Not converted; nothing was written. {len(err.problems)} problem(s):", file=sys.stderr)
        for problem in err.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(f"Converted {count} questions: {draft.name} -> {output.name}\n")
    return report(check_file(output, PROCESSED_DIR))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
