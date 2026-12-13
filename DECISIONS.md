# Design decisions

**Status of every entry below: proposed, not decided, except those marked "decided" (baseline v1 choices and the
dev/test split, 2026-12-10); D-store and the rest of D-metrics are still open.** Only the project owner decides.
Each entry lists 2-3 options with trade-offs; where I lean towards one, it is a suggestion
and says why. Nothing here has been implemented except where noted (the dev/test split is implemented).

Model facts (sizes, context lengths, prices) are from memory unless stated and must be
checked on the model cards / provider pages before a decision.

## Facts from our data that drive these decisions

Measured on the 42 downloaded papers (see `docs/data_notes.md`):

| Fact | Value |
|---|---|
| Corpus | 1,436 pages, 6.36 million characters, average 4,430 characters per PDF page |
| Reference-list and author-list pages | 36 % of the characters; the rest is 4.07 million characters (64 %) |
| Number of chunks, estimated from the 4.07 M characters | about 5,800 (800-character chunks), 3,300 (1,500), 1,600 (3,000) |
| Rough token count | about 4 characters per token for English prose, probably fewer for equation-heavy text: roughly 1 million tokens of body text |
| Known extraction damage | tables lose structure; equation symbols garbled (`þ` for `+`, `¼` for `=`); figure content is absent |
| Machine | 8 GB RAM, so no large local models; several thousand short vectors are trivial for memory |

Consequence: the index is small. Speed and memory are not the hard part; **retrieval quality
and answer faithfulness are.**

## Decisions

| ID | Decision | Depends on |
|---|---|---|
| D-text-source | PDF text, LaTeX source, or both | owner's question mix |
| D-clean | Which pages and lines to exclude or clean | `docs/data_notes.md` |
| D-chunk | Chunk size, overlap, page handling | D-clean, D-embed |
| D-embed | Embedding model | D-chunk |
| D-store | Vector store | D-embed |
| D-retrieve | Retrieval method and number of chunks k | D-chunk, D-embed |
| D-llm | Answer-generating model (and judge) | budget |
| D-metrics | Metrics, pass/fail thresholds, dev/test split | the written questions |

---

## D-text-source: where the text of each paper comes from

Context: PDF extraction loses table structure, garbles equation symbols and leaves
36 % of the text as reference and author-list pages. arXiv usually also offers the paper's
LaTeX source, which could give cleaner equations and tables.

| Option | What it means | Advantages | Disadvantages |
|---|---|---|---|
| A. PDF text only (current) | Keep PyMuPDF extraction for all papers; clean with rules. | One pipeline, already working. Page numbers are real PDF pages, which the evaluation template (`source_page`) relies on. | Tables and equations stay damaged; number questions answered from tables or equations are at risk. |
| B. LaTeX source for all papers | Download each paper's source package from arXiv and convert the LaTeX to text. | Clean equations (kept as LaTeX) and tables with rows and columns; reference list, authors and sections are explicit, so exclusion is precise. | Source is not always available: measured on 2026-12-06, 29 of the 42 papers offer a source package and 13 are PDF only (`docs/data_notes.md`; the packages were not opened). LVK papers are probably multi-file with custom macros (not verified), so conversion would need work and has its own errors. **No PDF page numbers**, so citing by page needs a mapping back to the PDF. A second pipeline to maintain; larger downloads; the source can differ from the PDF version we cite. |
| C. Hybrid | PDF text by default; LaTeX source only for papers where equations or tables matter and a source package exists. Of the GWTC papers, GWTC-2, 2.1 and 3 and the GWTC-1 and GWTC-2 populations papers have one; GWTC-1, GWTC-4.0, its methods paper and the GWTC-3 populations paper do not. | Effort goes where it helps most. | Two pipelines and two kinds of text in one index; mixed page-number handling; a rule is needed for which papers use which. |

To settle first: source availability is now measured (29 of 42 papers, see above); not yet investigated: whether
those packages contain usable `.tex` files, how
well a converter handles one catalogue and one population paper; whether evaluation answers
need page numbers or a table/section number is enough. Suggestion: no decision before the
evaluation questions are written, because the share of questions that depend on tables and
equations tells us how much this matters.

Status: **decided (baseline v1, 2026-12-10): option A, PDF text only.** LaTeX source is not used in v1. Not implemented.

## D-clean: what to exclude or clean before chunking

Context: from `docs/data_notes.md`: reference and author-list pages are 36 % of the text and
carry no scientific content; running headers repeat in 14 of the 42 papers, bare page-number lines
appear in 28, and the paper's own arXiv stamp in 29.

| Option | What it means | Advantages | Disadvantages |
|---|---|---|---|
| A. Keep everything | Index all extracted text as is. | Nothing lost; simplest. | Retrieval can return author names or citation lists; headers add noise to every chunk. About a third of the vectors would be useless. |
| B. Drop reference and author pages | Use `data/processed/structure.csv` page ranges; keep the rest raw. | Removes about a third of the text with a few lines of code. | Page-level boundaries: a boundary page can also contain body text, which would be lost; acknowledgements not handled; questions about "who are the authors" or "what does reference [45] say" become unanswerable (could be intended: put them in the `unanswerable` set). |
| C. B plus line-level cleaning | Also remove repeated header/footer lines, page numbers and the arXiv stamp. | Cleaner chunks. | More rules to maintain and test; risk of deleting real text; needs its own check. |

Suggestion: B, then measure whether C is needed. A useful experiment later: run the same
questions with A and B and report the difference, which also shows the effect honestly.

Status: **decided (baseline v1, 2026-12-10): option B, drop reference and author-list pages** (page ranges from `data/processed/structure.csv`); no line-level cleaning in v1.

**Fix to this rule (owner, 2026-12-10), before any evaluation run:** reference pages are still dropped, but the pages marked as
author-list pages are no longer dropped whole. Their author-name and affiliation lines are removed (line patterns in `gw_rag.chunk`),
and the rest is kept, so title and abstract text on those pages is indexed. A page with too little text left (under 60 characters
on page 1, under 400 elsewhere) is dropped as a pure author page.
*Reason:* 5 of the 19 answerable dev questions (q010, q034, q042, q070, q073) had their source on a page that the original rule
dropped (title pages and mixed pages), so retrieval could not succeed on them whatever the model did.
*Result:* 36 of the 244 author-range pages are kept in stripped form; chunks 3,246 -> 3,301; chunks over 512 tokens 290 -> 291 (8.8 %).
*Remaining flaws (heuristic, not hand-checked page by page):* a few kept pages still hold fragments of author lists (for example the
title page of 2112.06861 has stray `,19` lines, 1710.05833 p.42 a collaboration list), and a few affiliation lines may be missed or,
rarely, a body line mistaken for one. For q010, q034 and q042 the quote ends in the first author's initial ("... Run R."), which is
removed with the author line, so for these three the strict quote-in-chunk test cannot succeed; the page-level hit rate is not affected.

## D-chunk: chunk size, overlap and page handling

Context: about 4.07 M characters of body text; `source_page` in the evaluation needs each chunk
to know its page(s); the embedding model has a maximum input length (D-embed).

Size and overlap (characters; about 4 characters per token):

| Option | Size / overlap | Chunks (est.) | Advantages | Disadvantages |
|---|---|---|---|---|
| A. Small | about 800 / 100 (about 200 tokens) | 5,800 | Precise matches; short context per retrieved chunk; fits every embedding model. | Splits equations, tables and arguments; needs a larger k; a number and its unit or caveat can end up in different chunks. |
| B. Medium | about 1,500 / 250 (about 400 tokens) | 3,300 | Usually the best balance between precision and context. | Close to the limit of some small embedding models. |
| C. Large | about 3,000 / 450 (about 750 tokens) or one chunk per page (about 4,400 characters; about 990 chunks) | 1,600 | Keeps tables and derivations together; exact page. | Exceeds the input limit of many small embedding models (text beyond it is cut, silently); one vector for several topics; more noise sent to the LLM. |

Page handling (separate choice):

| Option | Advantages | Disadvantages |
|---|---|---|
| Chunks never cross a page boundary | `source_page` is exact; easy to check quotes with `gw_rag.check_quotes`. | Sentences that continue on the next page are cut. |
| Chunks may cross pages, storing first and last page | No cut sentences. | Page of a quote is ambiguous; checks and metrics need a rule. |

Suggestion: do not fix the size by argument. Test A, B and C on the written questions
(retrieval metrics only, no LLM needed), and choose with the data. Chunk within pages first,
for exact citations.

Status: **decided (baseline v1, 2026-12-10): about 1,600 characters with 200 characters of overlap.** Page handling: chunks stay within one page (owner, 2026-12-10). Before embedding, the number of chunks over the model's 512-token limit is counted and reported.

## D-embed: embedding model

Context: general-purpose text embedders are not trained on gravitational-wave jargon, so
exact terms (event names like GW190814, symbols) may be weakly represented; this is a reason
to look at keyword search too (D-retrieve). Several thousand chunks embed in minutes on a CPU.

| Option | Example models (verify on model cards) | Advantages | Disadvantages |
|---|---|---|---|
| A. Small local | `all-MiniLM-L6-v2` (384-d; input limit about 256 tokens), `bge-small-en-v1.5` (384-d, about 512 tokens) | Free, offline, reproducible; fast on an 8 GB laptop; text never leaves the machine. | Shorter input limit for some (limits chunk size); lower quality on technical text than larger models. `all-MiniLM-L6-v2` is limited to 256 tokens and longer text is cut without any error, so chunks must stay under that limit if we use it. |
| B. Larger local | `bge-base-en-v1.5` or similar (768-d, about 110 M parameters) | Better quality; still local; fits in 8 GB; the corpus is small enough to embed once. | Slower; bigger files; still general-domain. |
| C. Hosted API | a provider's embedding model | Typically the strongest quality, long inputs. | Per-token cost; needs network and a key; text is sent to a third party (the papers are public, but the eval questions are not); the provider can change or retire the model, which hurts reproducibility; needs `.env` handling. |

Suggestion: embed the same chunks with one small local and, if budget allows, one API model,
and compare retrieval hit rate on your questions. The corpus is small, so this is cheap.

Status: **decided (baseline v1, 2026-12-10): `bge-small-en-v1.5`** (local, 384-d, about 512 tokens). Questions are embedded with the model's recommended query prefix ("Represent this sentence for searching relevant passages: "), chunks without it (owner confirmed 2026-12-10, as the model card recommends it for short search queries). Embedding the 3,301 chunks takes 19 to 24 minutes on the laptop CPU (19 and 24 measured); one search takes 50-160 ms.

## D-store: vector store

Context: a few thousand vectors of a few hundred dimensions are a few megabytes in total.

| Option | Advantages | Disadvantages |
|---|---|---|
| A. In-memory NumPy, saved as files | No dependency; exact (brute-force) search, so no approximation error; easy to test; fast at this size. | Metadata filtering (by paper, year) written by hand; not how larger systems look. |
| B. Embedded database (Chroma, LanceDB or SQLite-based) | Persistent; metadata filters built in; closer to what a client would run. | An extra dependency and API to learn; one more thing that can break. |
| C. FAISS library | Standard, fast, supports approximate indexes. | Approximation brings no benefit at this size; metadata handled separately; install can be fiddly. |

Suggestion: A, because at this size every option has the same retrieval quality and A is the
simplest to explain and test. Revisit only if the corpus grows by orders of magnitude.

Status: proposed, not decided.

## D-retrieve: retrieval method and number of chunks (k)

Context: some questions need several papers (multi-paper) or a precise name or number
(keyword-like); others are conceptual.

Method:

| Option | Advantages | Disadvantages |
|---|---|---|
| A. Dense (embedding) search only | Simplest; handles paraphrases. | Weak on exact tokens such as event names, numbers and symbols. |
| B. Keyword search (BM25) only | Excellent for exact names/numbers; no model. | Misses paraphrases. |
| C. Hybrid (merge A and B) | Usually the most robust. | Two indexes and a merging rule to explain and tune. |

Number of retrieved chunks k (sent to the LLM):

| Option | Advantages | Disadvantages |
|---|---|---|
| k = 3 | Cheap, little noise. | Misses multi-passage and multi-paper answers. |
| k = 5 | Common default. | May still miss multi-paper questions. |
| k = 10 | Better recall; covers comparisons. | More cost and latency; irrelevant chunks can distract the model and hurt faithfulness. |

Suggestion: treat k and the method as parameters and report a sweep (hit rate at k = 1, 3, 5,
10) on the development questions (see D-metrics) before choosing one value.

Status: **decided (baseline v1, 2026-12-10): k = 5.** Method: dense search only (option A) for the baseline; keyword search (BM25) may be added later, because numbers and event names such as GW190521 often match better that way.

**Retrieval v1 (owner, 2026-12-10, after experiments A and B on dev): hybrid search, i.e. BM25 and dense rankings fused with reciprocal
rank fusion (RRF, k = 60), on the 1,600/200 chunks, top 5 sent to the model.** This replaces dense-only search as the retrieval used
for the answer evaluation. Reason: on the 19 answerable dev questions, hybrid raised paper-level hit@5 from 11 to 16 and page-level
hit@10 from 5 to 7, while smaller chunks (B) did not help the page-level hit rate at 1 and 5 (see "Retrieval diagnostics and
experiments"). The owner's decision, not a result that hybrid is clearly best: page-level hit@5 is still only 5 of 19, and BM25 alone was as
good or better at page level on this small sample. Dense-only stays available for comparison (`gw_rag.retrieval`).

**Retrieval v1.1 (owner, 2026-12-10, after experiment C): adopt hybrid search followed by cross-encoder reranking
(`cross-encoder/ms-marco-MiniLM-L-6-v2`) of the top results.** Reason: on dev, page@1 went from 1 to 7 of 19 and MRR from 0.15 to 0.39
(experiment C, pool of 30), at the cost of about 8.6 s per question for the search on the laptop CPU. **Pool size chosen (owner, 2026-12-10): the top 20 hybrid results are reranked (N = 20).** Reason: on dev, N = 20 gives about the same
quality as N = 15 and N = 30 (page@1 / @5 / @10 = 7 / 7 / 10 for all three, MRR 0.40 against 0.40 and 0.39), a slightly higher ceiling than
15 (the right page is inside the hybrid top 20 for 11 of 19 questions, against 10 for N = 15) and is faster than 30 (5.8 s against 8.2 s
median per question). The ceiling gain over 15 is one question and did not turn into a gain in hits on dev, so this is a choice of margin,
not a measured improvement. The evaluation script now defaults to this retrieval (`--mode hybrid` and `--mode dense` still select the
faster methods).

## D-llm: model that writes the answers (and the judge)

Context: rule 7 excludes large local models. Models available through the Anthropic API
(IDs as listed for this environment; check pricing and limits before deciding):

| Option | Advantages | Disadvantages |
|---|---|---|
| A. Small, fast hosted model (`claude-haiku-5-5`) | Lowest cost and latency; plenty for answering from supplied passages. | May be weaker at multi-paper reasoning and at saying "not in the sources". |
| B. Mid-size hosted model (`claude-sonnet-5-5`) | Good balance of quality and cost. | Higher cost per question than A. |
| C. Largest hosted model (`claude-opus-5-5`) | Strongest reasoning. | Highest cost and latency; may be unnecessary when the answer is in the passages. |
| (Local small model, 3 billion parameters or fewer, quantised) | Free and offline; possible as a baseline. | Expected to be weak at faithful, cited scientific answers; not suggested as the main option. |

Also decide the **judge** used to grade answers (see D-metrics). Suggestion: use a model that is
at least as strong as the answerer and is not the same as the one being judged, and check it
against your own grades on a subset before trusting it.

Status: **decided (baseline v1, 2026-12-10): `claude-haiku-5-5` writes the answers.** **No temperature setting (owner, 2026-12-11):** the owner's earlier choice of temperature 0 cannot be used, because `claude-haiku-5-5` accepts no sampling parameters (`temperature`, `top_p`, `top_k`; the installed SDK 2.19.0 has no such argument, and Anthropic's Haiku 5.5 migration guide says to omit them). So runs are **not exactly repeatable**; temperature 0 never guaranteed identical outputs anyway. Every answer is saved in `eval/results/` so a run can be audited, and the dev set is run twice to measure how much answers differ. No judge model in the baseline: the owner grades the non-number dev answers by hand.

## D-metrics: what we measure, pass/fail thresholds, and how we avoid fooling ourselves

Context: the goal is an honest evaluation. You will write the questions
(`eval/questions.jsonl`, checked with `gw_rag.check_quotes`).

Metrics (each pairs a definition with a way to measure it):

| Area | Metric | How |
|---|---|---|
| Retrieval | **Hit rate at k**: share of questions where a retrieved chunk is from the right paper and page (and contains the source quote) | automatic, no LLM |
| Retrieval | **Mean reciprocal rank**, and for multi-paper questions the share of required papers retrieved | automatic |
| Answer correctness | number questions: numeric match within a tolerance you set; other types: graded by you or a judge model against the reference answer | automatic / manual / LLM judge |
| Faithfulness | share of statements in the answer supported by the retrieved chunks; and citation accuracy (does the cited page support the claim) | manual on a sample, plus LLM judge checked against it |
| Unanswerable questions | share where the system declines, and share where it invents an answer | automatic after labelling |
| Cost and speed | tokens and money per question; median and 95th-percentile latency | logged |

Grading options for correctness and faithfulness: (A) you grade everything: most trustworthy, most work;
(B) a judge model grades everything: scalable, but can be biased towards its own style and
must be validated; (C) you grade a random sample (say 30 %) and the judge the rest, reporting
their agreement. Suggestion: C, and report the agreement openly.

Pass/fail thresholds. **Illustrative starting points only, to be set by you before seeing any
results** (setting them afterwards would make the pass/fail meaningless):

| Metric | Possible threshold |
|---|---|
| Hit rate at 5 | at least 80 % |
| Answer correctness | at least 70 % overall; reported separately per question type |
| Faithfulness | at least 90 % of statements supported |
| Unanswerable handled correctly | at least 80 % |
| Latency (95th percentile) | at most 10 seconds |
| Cost | at most a budget per question that you choose |

Sample size matters: with 50 questions a measured 80 % has a 95 % margin of about ±11
percentage points; with 100 questions about ±8; with 200 about ±6 (normal approximation).
Differences smaller than that between two configurations are noise. So report the interval,
not only the percentage, and avoid claiming small gains.

Development/test split: tune chunking, k and prompts on a **development set** (for example
30-40 % of the questions) and report the final numbers once on the untouched **test set**.
Otherwise the system is tuned to the very questions it is scored on. Write the questions so
that the split can be done by paper and by type.

Baseline v1 evaluation (decided 2026-12-10, owner): only `eval/dev.jsonl` is used; `test.jsonl` is not touched. No pass/fail thresholds for the
baseline: measure and report, targets are set after the first numbers. Retrieval: hit rate at 5 (right paper and page; also a stricter
version requiring the source quote), MRR, and for multi-paper questions the share of required papers retrieved. Number questions:
correct if the main number in the answer is within 2 % of the reference number. Other answer types: graded by the owner (correct /
partly / wrong) from one file with question, reference answer, model answer and cited pages. Unanswerable: declines vs invents.
Cost and latency are logged. Per-type numbers on dev are reported but no conclusions are drawn from them (1 to 9 questions per type).

Decided 2026-12-10 (owner): the 60 questions are split into 20 dev and 40 test, stratified by
question type with the fixed seed 20261210 (method in `eval/README.md`, code in
`gw_rag.split_questions`). The metrics and thresholds above are still proposed, not decided.

## Known limitations of baseline v1

Recorded so that the results are read with them in mind (found 2026-12-10, before any evaluation run).

- **Chunks over the embedding limit (owner chose to embed as is).** 290 of the 3,246 chunks (8.9 %) are longer than
  `bge-small-en-v1.5`'s 512 tokens, so the model silently ignores the end of each (a typical one keeps about 67 % of its
  text, the worst under half). They come from tables and number-heavy pages (mainly 2508.18082, 1710.05833, 2508.18081,
  2111.03606), where a token covers only about 2 characters. Checked on the 19 answerable dev questions: no chunk on
  a source page is over the limit (the quotes are not in any cut-off part).
- **Source pages removed as "author list" (fixed 2026-12-10, see D-clean).** The first version of the rule dropped 5 of the 19
  answerable dev passages' pages, which would have capped dev hit rate at 14 of 19. After the fix every dev source page has chunks.
  For q010, q034 and q042 (quote ends in the author initial "R.") only the page-level hit is possible, not the strict quote test.

## Retrieval diagnostics and experiments on dev (2026-12-10; measurements only, nothing decided)

First dev measurement of the baseline (dense, 1,600/200): page-level hit@5 = 4 of 19 answerable questions, so before changing
anything the system was checked for faults, and then two changes were measured separately. Only `eval/dev.jsonl` was used (19
answerable questions, 22 passages; `test.jsonl` untouched). No model answers were generated (no API key yet). Small sample: a
difference of 1-2 questions out of 19 is noise.

**Checks that the system is correct (all passed):**
- `embeddings.npy` and `chunks.jsonl` both have 3,301 rows in the same order (40 random chunks re-embedded matched their stored
  vectors to cosine 1.0000), the file is from the latest rebuild, vectors are normalised, the query prefix is used on questions only.
- String match: for 19 of the 22 dev passages the chunk containing the quote (checker normalisation) has the stored paper and page
  equal to `source_page` (0 mismatches, no page-numbering bug). The other 3 (q010, q034, q042) quotes end in the author initial "R.",
  which is stripped with the author lines; the raw PDF extraction has them on the stated page.
- BM25 self-test (quote as query): the quote's chunk is at rank 1 for 13 of 19 passages, rank 2 for 5, rank 4 for 1. It always
  contains every query word; what outranks it is another chunk with nearly all the same words (sibling papers, later pages).

**Dense self-test (quote as query): weak, not a bug.** The quote's chunk is at rank 1 for only 4 of 19 passages; 8 passages rank
below 100. In those 8 the quote is NOT cut off (chunks are 361-412 tokens, quote at tokens 35-264); the quote's own chunk scores
0.58-0.71 cosine, the top chunk 0.73-0.80; the query prefix makes no consistent difference (helps 2, hurts 5, one tie-like). Likely
reason (not proven): a 13-47 token sentence is a small part of a 360-410 token chunk, and first-page chunks also hold titles, authors
and boilerplate, so the chunk vector blends many topics.

**Experiments** (hits out of 19; page level = right paper AND page in the top k, paper level = right paper in the top k;
strict@5 also needs the quote inside the chunk; MRR at page level):

| Setting | page@1 | page@5 | page@10 | paper@1 | paper@5 | paper@10 | strict@5 | MRR |
|---|---|---|---|---|---|---|---|---|
| **baseline**: dense, 1600/200 (3,301 chunks) | 1 | 4 | 5 | 7 | 11 | 15 | 3 | 0.11 |
| **A**: hybrid (RRF, k = 60), 1600/200 | 1 | 5 | 7 | 7 | 16 | 17 | 4 | 0.15 |
| **B**: dense, 800/100 (6,229 chunks) | 1 | 4 | 7 | 7 | 13 | 17 | 1 | 0.12 |
| **B**: hybrid (RRF), 800/100 | 1 | 4 | 7 | 6 | 14 | 17 | 3 | 0.14 |
| reference: BM25 only, 1600/200 | 3 | 6 | 8 | 5 | 15 | 17 | 5 | 0.22 |
| reference: BM25 only, 800/100 | 1 | 7 | 8 | 4 | 13 | 15 | 3 | 0.19 |

What the numbers show (and do not show):
- **Finding the right paper improves with BM25 in the mix:** paper@5 11 -> 16 (A). That is the largest change in the table; the top-1 and
  top-10 paper numbers move little.
- **Finding the right page stays poor in every setting:** page@5 is 4-7 of 19 everywhere, and page@1 is 1-3. Hybrid search did not
  beat BM25 alone at the page level (A page@5 5 vs BM25 6; MRR 0.15 vs 0.22), so adding the dense ranking did not help the exact
  page on this sample.
- **Smaller chunks (B)** raised dense page@10 (5 -> 7) and paper@5 (11 -> 13), but not page@1 or page@5, and strict@5 fell (3 -> 1),
  probably because a quote is now more often split across two chunks (not checked). Hybrid on 800-character chunks was no better
  than hybrid on 1,600.
- Chunk counts and cost: B has 6,229 chunks (embedding took 33 minutes), 61 chunks (1.0 %) over 512 tokens (baseline 291, 8.8 %).
- Caveats: 19 questions; most source pages are page 1 (title/abstract), whose chunks also carry title and author text; the
  page-level metric counts a relevant chunk on a neighbouring page as a miss; the BM25 here is a simple own implementation
  (lower-case words, no stemming, no stop words).
- No setting was chosen. The baseline (dense, 1,600/200) stays the decided baseline v1; A and B are measurements for the owner
  to decide on. The answer-quality effect of any setting has not been measured.

Code: `gw_rag.bm25`, `gw_rag.retrieval` (dense / bm25 / hybrid, RRF), `gw_rag.experiments` (`python -m gw_rag.experiments`),
`python -m gw_rag.chunk 800 100` and `python -m gw_rag.index chunks_800_100.jsonl` for experiment B.

### Experiment C: cross-encoder rerank of the hybrid top 30 (2026-12-10; measurement only)

Setup: take the top 30 of retrieval v1 (hybrid, RRF k = 60, 1,600/200 chunks) and re-order them with
`cross-encoder/ms-marco-MiniLM-L-6-v2` (a small model that reads the question and one chunk together; trained on web search
data, not on physics), batch size 8, CPU only; the top k of the new order are the result. Same 19 answerable dev questions,
no model answers, `test.jsonl` untouched. Search time per question excludes loading the models.

| Setting | page@1 | page@5 | page@10 | paper@1 | paper@5 | paper@10 | strict@5 | MRR | s/query (median, max) |
|---|---|---|---|---|---|---|---|---|---|
| baseline: dense, 1600/200 | 1 | 4 | 5 | 7 | 11 | 15 | 3 | 0.11 | 0.16, 0.19 |
| **A**: hybrid, 1600/200 (retrieval v1) | 1 | 5 | 7 | 7 | 16 | 17 | 4 | 0.15 | 0.17, 0.18 |
| **C**: A + cross-encoder rerank of top 30 | **7** | **7** | **10** | 10 | 15 | 17 | 5 | **0.39** | **8.58, 11.04** |

- **Page level improves a lot:** page@1 went from 1 to 7 of 19, page@5 from 5 to 7, page@10 from 7 to 10, MRR from 0.15 to 0.39.
  Paper level is about the same as A (paper@1 7 -> 10, paper@5 16 -> 15). Per question, C found the right page at rank 1 for q010, q048
  (both passages), q056, q064, q070, q071 and q074, and lost one that A had in the top 3 (q067: rank 3 -> not in the top 10).
- **Ceiling:** the right page is inside the hybrid top 30 for only 12 of 19 questions (the right paper for 18 of 19), so a
  reranker of this pool cannot reach more than 12 of 19 at page level; C reaches 10 of 12 within the top 10.
- **Speed is the price:** 8.6 s median and 11.0 s maximum per question for the search alone, against 0.17 s for A (30 chunks of about
  400 tokens read by the cross-encoder on the 8 GB laptop CPU). With the answer call added, this alone would be above the
  illustrative 10 s latency threshold proposed in D-metrics (no thresholds are set for the baseline).
- Same caveats as above: 19 questions, so single-question changes are noise but a jump from 1 to 7 at rank 1 is large; most source
  pages are page 1; the page-level metric counts a neighbouring page as a miss. Answer quality is not measured.
- **Not decided.** Retrieval v1 stays hybrid (A); whether to adopt C is the owner's decision (trade-off: much better page-level
  ranking, about 50 times slower retrieval). Code: `gw_rag.retrieval.Reranker`; `python -m gw_rag.experiments`.

### Retrieval v1.1: speed/quality sweep over the reranked pool size (2026-12-10; measurement only)

Hybrid search (1,600/200 chunks) gives the candidates; the top N are re-ordered by the cross-encoder (batch size 8, CPU, nothing
else running; one warm-up call excluded from the timings). Same 19 answerable dev questions, no model answers, `test.jsonl` untouched.
Command: `python -m gw_rag.experiments sweep`.

| Pool N | page@1 | page@5 | page@10 | paper@1 | paper@5 | paper@10 | strict@5 | MRR | s/query median | s/query max |
|---|---|---|---|---|---|---|---|---|---|---|
| (A: hybrid, no rerank) | 1 | 5 | 7 | 7 | 16 | 17 | 4 | 0.15 | 0.17 | 0.18 |
| 10 | 5 | 6 | 7 | 9 | 15 | 17 | 5 | 0.28 | 2.63 | 2.98 |
| 15 | 7 | 7 | 10 | 10 | 15 | 16 | 5 | 0.40 | 4.11 | 4.64 |
| 30 | 7 | 7 | 10 | 10 | 15 | 17 | 5 | 0.39 | 8.23 | 9.32 |
| 50 | 7 | 7 | 9 | 10 | 15 | 15 | 5 | 0.39 | 13.36 | 14.46 |

Candidate pool recall (right page / right paper inside the hybrid top N, out of 19): N = 10: 7 / 17; N = 15: 10 / 18; N = 30: 12 / 18;
N = 50: 12 / 18. A reranker cannot reach more than this.

- Pool 20 was measured afterwards in the same way (`python -m gw_rag.experiments sweep 20`): page@1 / @5 / @10 = 7 / 7 / 10,
  paper@1 / @5 / @10 = 10 / 15 / 16, strict@5 5, MRR 0.40, 5.83 s median and 6.37 s maximum per question; right page inside the
  hybrid top 20 for 11 of 19 questions, right paper for 18.
- Time grows in proportion to N (about 0.27 s per candidate chunk). A pool of 15 gives the same page-level hits at 1, 5 and 10 as a pool
  of 30 (7 / 7 / 10) at half the time (4.1 s against 8.2 s). A pool of 50 is no better than 30 and slower (page@10 is 9, within noise of 10).
  A pool of 10 is fastest (2.6 s) but loses page@1 (5 against 7) and page@10 (7 against 10), because the right page is inside the
  hybrid top 10 for only 7 questions.
- The earlier experiment C run (pool 30) measured 8.58 s median; this run 8.23 s for the same setting, so timings vary by a few percent from
  run to run. Hit counts for pool 30 were identical (7 / 7 / 10, MRR 0.39 against 0.39).
- Caveat: 19 questions. Differences of one question (for example paper@10 17 against 16 against 15) are noise; the page-level pattern
  (10 loses, 15 = 30 = 50) is the only clear one. Answer quality and end-to-end time are not measured.
- **Pool size chosen: N = 20** (see D-retrieve, retrieval v1.1).

## Evaluation question label fixes (2026-12-11, owner)

The owner's grading of the first dev answer run showed that three dev questions matched more than one number in their source
text. Each question text was made specific; **reference answers and source quotes were not changed**. The spreadsheet (the master
copy) was edited, `questions.jsonl` regenerated, and the dev/test split rebuilt with the same seed: membership is identical, only the
question text of these three dev rows differs (`test.jsonl` is unchanged). The quote check still passes 68 of 68. Question wording is
not recorded here because the questions are kept private until the final results.

| Id | Problem | Fix |
|---|---|---|
| q074 | The question asked for the "new" candidates, but the source and the reference give the total count of the O3b candidates; the source page also gives a different number for the newly reported ones. | The question now asks for the total. |
| q071 | The source text gives two different radius results (one from equation-of-state-insensitive relations, one from the equation-of-state parametrization with an extra mass requirement); the reference is the second. | The question now names the equation-of-state parametrization estimate. |
| q018 | The source text and other papers give masses in two frames (detector frame and source frame); the reference is the source-frame value. | The question now says "source-frame". |

Consequence: the dev answer run below was made with the old wording of these three questions and has not been repeated. Its 2 % check
marked these three wrong; with the new wording the model may answer them differently, so that number is not comparable to a future run.

Ambiguity scan of all 60 questions (question, reference and source text only; the system was not run on the test set): the candidates were
listed to the owner in the conversation, not here, because they involve test questions. Nothing was changed because of the scan.

### Second set of label fixes, test questions included (2026-12-11, owner)

The ambiguity scan of all 60 questions (see above) found four more questions, all in the **test** set, where more than one value in
the source text could answer the question, or where the reference answer was a sum that the source does not state. The owner
rewrote them. Reference answers were changed only where the source did not state them (q046, q030); **source quotes were not changed.**

| Id | Problem | Fix |
|---|---|---|
| q055 | "new candidates" could mean the 128 with p_astro above 0.5, the 1,382 with a false-alarm rate below 2 per day, or the 86 with a rate below 1 per year. | The question now names the p_astro > 0.5 candidates. Reference unchanged. |
| q009 | "reported in GWTC-3" could mean the cumulative 90 or the 35 added from O3b. | The question now asks for the total across the three observing runs. Reference unchanged. |
| q046 | The reference was a total mass computed by hand; the source states only the component masses. | The question now asks for the black-hole mass, and the reference is the range the source states. |
| q030 | The question did not say which of the two objects it meant. | The question now asks for the lighter object's mass, and the reference is the 2.6 solar-mass value in the source. |

q078 and q075 were reviewed and left as they are (the owner's decision).
**Basis and timing:** these fixes were made from the question, the reference answer and the source text only, before the system was
run on any test question; no test question has been run. The new answers were checked against the unchanged quotes: the quotes of
q009, q046 and q030 state the new answers; the quote of q055 states the number 128 but is cut off before the p_astro threshold, which is
in the next sentence of the same page, so the threshold in the new question is supported by the page but not by the quote itself.
The spreadsheet was edited, `questions.jsonl` regenerated, and the split rebuilt with the same seed: membership is identical,
`dev.jsonl` is unchanged, and the quote check passes 68 of 68.

## Baseline answer run on dev: retrieval v1.1 + Claude Haiku (2026-12-11)

Retrieval v1.1 (hybrid, RRF k = 60, top 20 reranked, top 5 sent to the model) with `claude-haiku-5-5`, no sampling parameters
(see D-llm), the 20 dev questions, run twice. `test.jsonl` untouched. Results are in `eval/results/` (git-ignored). **The owner's
hand grades of the non-number answers are not part of this record yet.**

| Measure | Run 1 | Run 2 |
|---|---|---|
| Retrieval hit@1 / @3 / @5 (right paper and page), 19 answerable questions | 7 / 7 / 7 (37 %) | same |
| strict@5 (chunk also holds the quote), MRR | 5 of 19, 0.38 | same |
| Right paper found, per required passage | 17 of 22 | same |
| Number questions within 2 % (first number in the answer) | 6 of 9 | 6 of 9 |
| Unanswerable questions correctly refused | 1 of 1 | 1 of 1 |
| Answerable questions where the model declined | 0 of 19 | 0 of 19 |
| Time per question, average (retrieval + answer) | 6.8 s (4.9 + 1.8), max 8.6 s | 6.9 s, max 9.2 s |
| Tokens | 66,228 in (median 3,370 per question), 5,442 out | 66,228 in, 5,095 out |
| Cost at $0.10 / $0.50 per million input / output tokens | $0.0093 (about $0.0005 per question) | $0.0092 |

- The prices are from the Claude pricing page (read 2026-12-11; see `gw_rag.answer`); a 2-question trial before these runs cost $0.0008.
- The three number answers marked wrong in both runs are the three questions fixed above (q018, q071, q074), so the 6 of 9 is a result
  of unclear question wording at least as much as of model errors.
- Run-to-run differences (no temperature control): retrieved chunks identical for 20 of 20 questions; answer text identical for
  1 of 20 (the refusal), different wording for 19; different cited papers or pages for 7 (q019, q026, q034, q048, q064, q069, q070); same
  decision to decline in 20 of 20; same first number in 9 of 9 number questions.
- Latency note: the average of 6.8 s is below the illustrative 10 s limit in D-metrics, but the maximum of 9.2 s is close to it and the
  retrieval alone (reranking on the laptop CPU) is about 5 s.
- Caveats: 19 answerable questions; the number check takes the first number in the answer and can misjudge an answer that mentions
  several; no faithfulness or citation-accuracy metric has been computed yet.

### Dev run with the corrected question wording (2026-12-11)

The same setup, run once on the 20 dev questions after the label fixes (q018, q071, q074 re-worded; no dev question changed in the
second set). Old-wording results are kept in `eval/results/old_labels/`.

| Measure | Old wording (run 1) | Corrected wording |
|---|---|---|
| Retrieval hit@1 / @3 / @5, 19 answerable questions | 7 / 7 / 7 | 7 / 7 / 7 (37 %) |
| strict@5, MRR | 5 of 19, 0.38 | 6 of 19, 0.38 |
| Number questions within 2 % | 6 of 9 | **9 of 9** (all nine read and checked by hand) |
| Unanswerable questions correctly refused | 1 of 1 | 1 of 1 |
| Answerable questions where the model declined | 0 of 19 | 1 of 19 (q059, a multi-paper question; the retrieved text has no GWTC-3 count, and the same retrieval had produced a partial answer in the earlier runs) |
| Time per question, average (retrieval + answer) | 6.8 s (4.9 + 1.8), max 8.6 s | 6.2 s (4.4 + 1.8), max 7.4 s |
| Tokens | 66,228 in, 5,442 out | 66,989 in (median 3,453), 5,416 out |
| Cost | $0.0093 | $0.0094 (about $0.0005 per question) |

- All three previously failing number answers now match their reference (q018 source-frame masses, q071 the parametrization radius,
  q074 the total of 35). This confirms that the earlier misses came from the question wording, not from the model or the retrieval.
- Retrieval hit counts are unchanged; strict@5 rises by one because re-worded questions retrieve slightly different chunks.
- A single run: because Haiku 5.5 has no sampling control, one question (q059) changed between declining and answering. The owner's
  hand grades of the non-number answers (11 questions, `eval/results/dev_grading.csv`) are still not recorded here.
- Small sample (19 answerable questions); the 100 % is not evidence of general correctness, only that these nine questions are now
  unambiguous and answered. The test set has not been run.

### Hand-graded dev results: retrieval v1.1 + Claude Haiku, corrected wording (2026-12-11, owner's grades)

The owner graded the 11 non-number dev answers by hand (correct / partly / wrong); the number answers were scored automatically
(first number within 2 % of the reference, all nine read and confirmed by hand).

| Question group | n | Correct | Partly | Wrong |
|---|---|---|---|---|
| Number (automatic, within 2 %) | 9 | 9 | 0 | 0 |
| Non-number (hand-graded) | 11 | 9 | 1 | 1 |
| fact | 8 | 7 | 1 | 0 |
| comparison | 1 | 1 | 0 | 0 |
| multi-paper | 1 | 0 | 0 | 1 (q059) |
| unanswerable | 1 | 1 | 0 | 0 |
| **All dev questions** | **20** | **18** | **1** (q042) | **1** (q059) |

**18 of 20 dev questions fully correct.** Per-type counts are tiny (1 to 9 questions), so no conclusion is drawn about types. q042 is
the question whose quote ends in the author initial (see D-clean); q059 is the multi-paper question for which the retrieved text had
no GWTC-3 count and which the model declined in this run.

**Note on the retrieval metric (owner):** the page-level retrieval metric undercounts. The model often cites the same fact correctly
from another page or another paper than the one named as the source. In this run page-level hit@5 was 7 of 19 (37 %) while 18 of 20 answers
were fully correct; for example the correct answers to q018, q020, q061, q067 and q069 cite pages or papers other than the source page,
because the same fact appears elsewhere. Page-level hit rates measure how often the *named* source page is retrieved, not whether the
retrieved text was sufficient to answer; both are reported, and answer correctness is the primary result.

Caveats: 20 dev questions, one run (Haiku 5.5 has no sampling control, so a rerun can change individual answers, as q059 showed);
the dev set was used to choose the retrieval method and the question wording, so these numbers are not an unbiased estimate; the
unbiased figure is the untouched test set, which has not been run.

## Final test run: targets, metrics policy and frozen configuration (2026-12-11, owner)

Everything below was fixed **before** the system was run on any test question.

### Targets (40 test questions)
- Answer correctness: at least 75 % fully correct (matches the reference, with a supporting citation).
- Unanswerable questions: 0 invented answers (all 3 refused). This is the most important target.
- Answerable questions wrongly refused: at most 10 %.
- Median latency: under 10 s per question.
- Retrieval (hit@k, MRR): reported only, no pass/fail, because the page-level metric undercounts.

### Metrics policy
- Everything measured is reported, including misses.
- The owner hand-grades non-number answers (correct / partly / wrong) and adds a "citation supports answer (yes/no)" column in `test_grading.csv`.
- Automated faithfulness: **not measured.**
- Number questions: automatic check, first number within 2 % of the reference.

### Run policy
- The first run is the official result. A second run (`--tag run2`) is only for run-to-run differences and does not replace it.
- No tuning on test. Every failure is reported with its cause.

### Frozen configuration
- Code commit: `a3f728a78bf0e2f99ebeba0cf36af554c2293fe9` (adds the guarded `--final-test` mode).
- Chunks: 1,600 characters, overlap 200, one page per chunk (3,301 chunks).
- Embedding: BAAI/bge-small-en-v1.5 with the query prefix. Retrieval: BM25 + dense, RRF k = 60, top 20 reranked by cross-encoder/ms-marco-MiniLM-L-6-v2, top 5 to the model.
- Answer model: claude-haiku-5-5, max_tokens 600, no sampling control. System prompt sha256 prefix `857082a0fec035e6`.
- Data fingerprints (sha256 prefixes): `test.jsonl` `f8f1fd297d8f8c38`, `questions.jsonl` `ff0990d128f8946b`.
- Pre-flight: 107 tests pass; quote check 68 of 68; split reproduces; index matches chunks (120 random chunks re-embedded, cosine 1.00000). File timestamps differ only because the chunk files were rewritten with identical content after the index was built.
- Git tag `v1.1-final-test` marks the commit that records this freeze (the code is the commit above).

## Final test results: retrieval v1.1 + Claude Haiku on the 40 test questions (2026-12-11, owner's hand grades)

Official run = the first run (commit `bea9995`, tag `v1.1-final-test`, summary in `eval/results/test_summary.txt`). Nothing was changed to improve the test score. Intervals are 95 % Wilson intervals.

### Results against the frozen targets
| Target | Result | Verdict |
|---|---|---|
| At least 75 % fully correct | **35/40 = 87.5 %** (95 % interval 73.9 to 94.5 %) | met on the point estimate; the lower end of the interval is just under 75 % |
| 0 invented answers on unanswerable | 3/3 refused, 0 invented | met |
| At most 10 % of answerable questions wrongly refused | 4/37 = 10.8 % (95 % interval 4.3 to 24.7 %) | **missed**, by one question |
| Median latency under 10 s | 6.3 s (retrieval 4.4 s + answer 1.9 s); slowest 8.0 s | met |
| Retrieval (report only) | hit@1 35 %, hit@3 51 %, hit@5 59 %, strict@5 51 %, MRR 0.46, papers found 36/42 = 86 % | no target |

- Hand grades: 35 correct, 0 partly, 5 wrong (q003, q060, q075, q077, q078). Number questions 17/17 correct by hand check; non-number questions 18/23 correct (the 3 unanswerable ones count as correct refusals).
- Citation supports answer: yes for 32 of the 35 correct answers. The 3 correct refusals (unanswerable) have no citation, so the column is empty for them, for the 4 wrong refusals and for q060.
- Automated faithfulness: not measured. Cost: $0.019 in total, about $0.0005 per question.
- Retrieval hit@5 by type: number 12/17, fact 10/16, comparison 0/2, multi-paper 0/2. The page-level metric undercounts, as noted earlier.

### Every failure and its cause
- **q003, q075, q077, q078: wrongly refused (4/37).** In all four the page holding the answer was not among the 5 chunks given to the model, so the refusal was the correct behaviour given what it saw. This is a retrieval failure. q003: right paper ranked first but the wrong page. q075 and q078: a source paper was missing (both for q075, one of two for q078). q077: one of the two source papers was missing and the other was retrieved on the wrong page. Three of the four are comparison or multi-paper questions, where one query must pull chunks from two papers; none of the 4 comparison/multi-paper questions was fully retrieved.
- **q060: empty answer, graded wrong.** The model used all 600 output tokens (`max_tokens`) and returned no visible text, so there is nothing to cite and it is not a refusal. The saved result has `output_tokens` = 600 and an empty answer. The response's stop reason was not saved, so the exact cause cannot be proven from the files; the most likely explanation is that the model spent its token budget before writing any visible text (the answer code keeps only text blocks, and the model has no sampling control). It was not re-run, as the first run is official. Retrieval for q060 was fine for GWTC-3 (rank 1) but missed the GWTC-1 page.
- **Same problem in run 2:** q078 came back empty at 600 tokens, and q060 and q063 were cut off at 600 tokens (partial text). So a 600-token cap truncates or empties some answers: 1 of 40 in the official run, 3 of 40 in run 2. The earlier wrong-refusal figure for run 2 (3/37) is therefore misleading: q078 there was an empty answer, not an answer. Dev runs had none.

### Notes on specific answers
- **q065 (number): counted correct by the owner, with a frame difference.** The model gave a detector-frame value from a different paper than the reference's source, and the reference is a source-frame value; the two differ by about 0.8 %, inside the 2 % tolerance. The quantity is the same up to the frame. The source paper of the reference was not retrieved.
- **Checker mistakes (q009, q046, q055, q063, q066, q072):** the automatic check marked these wrong, but the owner's hand check found them correct (see the limitation below).

### Run-to-run difference (run 2, `--tag run2`; does not replace the official run)
- Retrieval identical in 40/40. Answer text identical in 10/40; citations differed in 6; the decline decision differed in 1 (q078, which in run 2 was an empty answer). Unanswerable questions 3/3 refused in both runs. Automatic number score 9/17 in run 1 and 10/17 in run 2, the difference coming mostly from the first-number rule. Median latency 6.4 s, cost $0.019.

### Known limitations found by the test run
1. **The automatic number check is unreliable.** It uses the first number in the answer, so names such as GWTC-3, GWTC-4.0 and GW170817, or "95 %", are read as the answer. Its automatic score (9/17, 53 %) understates the hand-checked 17/17. It also cannot read number words (q005, q032), ranges (q046), or equivalent units (q063). It was not changed after the test run. Future runs should extract the number that follows the claim, or be hand-checked.
2. **max_tokens 600 can leave an answer empty or cut off** (q060 in the official run). The refusal and correctness figures above include this failure.
3. **Comparison and multi-paper questions are retrieved poorly** (0/4 fully retrieved), and they cause 3 of the 4 wrong refusals. Only 4 such questions were in the test set, so the figure is a weak estimate.
4. Small test set: 40 questions give a wide interval (73.9 to 94.5 %).

## Frozen fresh test set for comparing v1 and v2 (2026-12-13, owner)

- **What it is:** `eval/questions_v2_test.jsonl`, converted from the owner's spreadsheet `eval/questions_v2_test.xlsx` (sheet "New Questions"; the status and notes columns are ignored). 39 questions, ids n001 to n039: 16 fact, 12 number, 6 multi-paper, 4 unanswerable, 1 comparison. The three files are git-ignored and stay private until the final results are published. sha256 of the JSONL (first 16 characters): `08f6c973981bc8a0`.
- **Purpose:** the frozen test set for comparing v1 (the system as frozen at tag `v1.1-final-test`) with v2. It was written before any v2 work, and it is run **once, at the end**. It is not used for tuning, and the old dev and test sets are not mixed into it.
- **Quote check:** all 41 quotes are found in the extracted text of the stated paper and page, and the 4 unanswerable questions are skipped (45 of 45 checks pass). One quote (n035) first failed because it joined two table rows that are not next to each other in the extracted text. The owner replaced it with one continuous quote covering both rows. Question text and reference answers were not changed.
- **Overlap with the 60 v1 questions (dev and test):** no question is duplicated, and no reference answer is close to a v1 reference answer for the same fact. The new set uses 19 papers, 4 of which also appear in the v1 set. Three source pages are used by both sets (1710.05832 p.1, 1710.05835 p.1, 2111.03606 p.11). **n032 and n034 reuse one source passage each from the v1 set; the comparison itself is new.** The owner decided to keep both: each combines two papers, only one of the two facts was used before, and combining two sources is the new thing being tested.
- **Known limitation for the v1/v2 comparison:** because of the reused passages and papers, the comparison on this set is not fully independent of the v1 questions. It is still a fresh set of questions and answers that no v1 design choice was tuned on.
- **Not yet run:** the system has not been run on any question in this set.

## Change log

- 2026-12-03: file created (placeholder).
- 2026-12-06: added D-text-source (options A/B/C), all proposed.
- 2026-12-06: first full draft (step 1, point 6): added corpus facts and entries D-clean,
  D-chunk, D-embed, D-store, D-retrieve, D-llm, D-metrics; everything proposed, nothing decided.
- 2026-12-10: the owner's 60 evaluation questions (spreadsheet, checked quote by quote with
  `gw_rag.check_quotes`) were converted to `eval/questions.jsonl` with `gw_rag.convert_questions`;
  split into 20 dev and 40 test questions, stratified by question type, with fixed seed 20261210
  (`gw_rag.split_questions`; decided by the owner). Fact-check of this file: corpus numbers
  verified against the data; D-text-source updated with the measured LaTeX source availability;
  D-chunk page-chunk figure clarified; D-embed note on the 256-token limit added.
- 2026-12-10: owner decided baseline v1: PDF text without reference and author pages; `bge-small-en-v1.5`;
  chunks of about 1,600 characters with 200 overlap; top-5 retrieval; `claude-haiku-5-5` for answers.
  Same day: chunks within one page; dense search only; temperature 0; owner grades non-number dev answers;
  numbers correct within 2 %; no thresholds for the baseline; CPU-only PyTorch.
- 2026-12-10: recorded the over-limit chunks and the dropped mixed pages as known limitations of baseline v1.
- 2026-12-10: fixed the baseline cleaning rule (author-list pages are stripped of author/affiliation lines instead of dropped);
  recorded the bge query prefix; index rebuilt on 3,301 chunks.
- 2026-12-10: retrieval diagnostics (system verified correct; dense self-test weak) and experiments A (hybrid) and B (800/100
  chunks) measured on dev and recorded above; nothing decided.
- 2026-12-10: owner chose hybrid (RRF, k = 60) on the 1,600/200 chunks as retrieval v1; the evaluation script defaults to it.
- 2026-12-10: experiment C (cross-encoder rerank of the hybrid top 30) measured on dev and recorded above; not decided.
- 2026-12-10: owner adopted hybrid + cross-encoder rerank as retrieval v1.1; pool size still to be chosen (sweep 10/15/30/50).
- 2026-12-10: reranking pool-size sweep (10/15/30/50) measured on dev and recorded; pool size not yet chosen.
- 2026-12-10: pool size 20 measured (5.8 s per question) and chosen for retrieval v1.1; the evaluation script defaults to it.
- 2026-12-11: temperature 0 dropped: Haiku 5.5 has no sampling control, so answer runs are not exactly repeatable; answers are saved and the dev set run twice.
- 2026-12-11: three dev question labels made specific (q018, q071, q074); ambiguity scan of all 60 questions done; first answer run on dev recorded.
- 2026-12-11: second set of label fixes (q055, q009, q046, q030, all test questions) made from question, reference and source text only, before any test run; dev re-run with corrected wording recorded.
- 2026-12-11: owner's hand grades of the dev answers recorded (18 of 20 dev questions fully correct), with a note that the page-level retrieval metric undercounts.
- 2026-12-11: final-test targets, metrics policy, run policy and frozen configuration recorded before any test run.
- 2026-12-11: official test run (first run) and run 2 done; hand grades entered (35/40 correct); final results, failures and new known limitations recorded.
- 2026-12-11: an unintended dev run (a broken shell command while editing the README) overwrote the corrected-wording dev answer files and the grading file; the answer texts are lost, but the totals recorded here and the owner's per-question grades of the 11 non-number questions survive (`eval/results/dev_grades_owner.csv`); `evaluate` now stops instead of overwriting existing result files unless `--overwrite` is given (never with `--final-test`).
- 2026-12-13: fresh 39-question test set (n001 to n039) for comparing v1 and v2 frozen: quotes checked (41 of 41), overlap with the v1 questions checked, recorded above; not yet run.
