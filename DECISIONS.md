# Design decisions

Status of every entry below: **proposed, not decided.** Only the project owner decides.
The full list of decisions (chunking, embeddings, vector store, LLM, retrieval depth,
metrics) is drafted at step 1, point 6. The entries here were added earlier because
they came up while looking at the extracted text.

## D-text-source: where the text of each paper comes from

Context: PDF extraction (see `docs/data_notes.md`) loses table structure, garbles
equation symbols (`þ` for `+`, `¼` for `=`), and leaves 36 % of the text as reference and
author-list pages. arXiv usually also offers the paper's LaTeX source, which could give
cleaner equations and tables.

| Option | What it means | Advantages | Disadvantages |
|---|---|---|---|
| A. PDF text only (current) | Keep PyMuPDF extraction for all papers; clean up with rules (drop headers, reference and author pages). | One pipeline, already working. Page numbers are real PDF pages, which the evaluation template (`source_page`) relies on. | Tables and equations stay damaged; number questions answered from tables or equations are at risk. |
| B. LaTeX source for all papers | Download each paper's source package from arXiv and convert the LaTeX to text. | Clean equations (kept as LaTeX) and tables with rows and columns; reference list, authors and sections are explicit in the source, so exclusion is precise. | Source is usually but not always available (to be checked per paper, not yet checked). LVK papers are multi-file with custom macros, so conversion needs work and will have its own errors. **No PDF page numbers**, so citations by page need a mapping back to the PDF. A second pipeline to maintain, plus extra downloads (larger files). The source can differ from the PDF version we cite. |
| C. Hybrid | PDF text by default; LaTeX source only for papers where equations or tables matter (for example the GWTC catalogues and population papers). | Effort goes where it helps most; fewer papers to convert. | Two pipelines and two kinds of text in one index; mixed page-number handling; need a rule for which papers use which. |

Questions to settle first (not yet investigated): for which of the 42 papers is source
available; how well a converter handles one catalogue paper and one population paper;
whether evaluation answers need page numbers or a section/table number is enough.

Not implemented. No decision before the evaluation questions are written, because the
question mix (how many depend on tables and equations) tells us how much this matters.

## Change log

- 2026-12-03: file created (placeholder).
- 2026-12-06: added D-text-source (options A/B/C), all proposed.
