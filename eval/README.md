# Evaluation questions

`questions.jsonl`: one JSON object per line. The questions and reference answers are
written by the project owner. The two rows with ids `EXAMPLE-1` and `EXAMPLE-2` only show
the format and must be deleted before any evaluation run.

| Field | Meaning |
|---|---|
| `id` | Unique, e.g. `Q001`. Never reuse an id. |
| `question` | The question as a user would ask it. |
| `reference_answer` | The correct answer, written by the owner. |
| `source_arxiv_id` | arXiv ID of the paper that contains the answer. |
| `source_page` | 1-based **PDF page** (the `page` field in `data/processed/*.jsonl`), not the printed page number. |
| `source_quote` | The sentence(s) that support the answer. |
| `question_type` | One of `fact`, `number`, `comparison`, `multi-paper`, `unanswerable`. |

## Conventions (proposed, not decided)

- `unanswerable`: the three `source_*` fields are `null`; the reference answer states that the
  corpus does not contain the information. Check that it is really absent from all 42 papers.
- `multi-paper`: `source_arxiv_id`, `source_page` and `source_quote` become lists of equal length
  (one entry per supporting passage).
- `comparison` questions use the same fields as `fact`; if they span papers, use the multi-paper layout.
- `source_quote` is a short passage (about one or two sentences) that can be found in the extracted text.
  Where the extraction is damaged (see `docs/data_notes.md`: equations, tables), pick a nearby sentence
  or say so in a note; the quote exists so that retrieval can be checked automatically.
- Write each question so that it makes sense without seeing the paper (no "in this paper...").

## Writing the questions in a spreadsheet

Keep your questions in `eval/questions_draft.csv` (export as "CSV UTF-8", comma-separated, one header row
with the 7 column names above). Then run:

    python -m gw_rag.convert_questions

This rewrites `questions.jsonl` from the draft (the draft is the master copy; edit the draft, never the
`.jsonl`) and then runs the quote checker. It changes no question text, only spaces at the ends of cells.

- Empty source cells become `null` (use this for `unanswerable`); `source_page` becomes a number.
- Multi-paper rows (and comparisons across papers): separate the items with `;` in `source_arxiv_id`,
  `source_page` and `source_quote`, in the same order, e.g. `1602.03837; 2111.03606` / `1; 5`.
- A `;` that is part of a quote in such a row must be written `\;`. In single-paper rows a `;` in a quote
  needs no escape.
- If any row is malformed, nothing is written and every problem is listed with its spreadsheet row number.
- The command exits with an error if any quote is not found in the extracted text.

## Dev / test split

`questions.jsonl` is split into `dev.jsonl` (20 questions, for tuning the system) and `test.jsonl`
(40 questions, kept untouched until the final results). Both files are git-ignored like the questions.

Method (`python -m gw_rag.split_questions`): stratified by `question_type`. Inside each type the
question ids are sorted, then shuffled with Python's `random.Random(20261210)` (the seed), and the first
`round(n / 3)` go to dev (at least 1, at most n - 1, so every type appears in both sets); the rest go to test.
Each file keeps the original question order. Same input and seed give the same split.
Never edit `dev.jsonl` or `test.jsonl` by hand: change the spreadsheet, convert, and split again.
