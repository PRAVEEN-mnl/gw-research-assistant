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
