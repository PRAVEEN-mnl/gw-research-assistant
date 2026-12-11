# gw-research-assistant

A question-answering system (retrieval-augmented generation) over 42 gravitational-wave
research papers from the LIGO-Virgo-KAGRA era.

The aim is an **honestly evaluated** system rather than a demo: retrieval quality,
answer correctness, cost, speed and failure cases are measured and reported, including
the target that was missed.

Result: 87.5% of 40 held-out test questions answered correctly with page citations, and no invented answers on questions the papers can't answer.

## What it does

1. **Hybrid retrieval.** The question is searched two ways, by keywords (BM25) and by
   meaning (`bge-small-en-v1.5` embeddings), and the two rankings are merged (reciprocal
   rank fusion).
2. **Reranker.** A small cross-encoder (`ms-marco-MiniLM-L-6-v2`) re-orders the top 20
   candidates; the best 5 passages go to the model.
3. **Answer.** Claude Haiku 5.5 answers only from those passages, cites the paper and page
   for every claim (`[arXiv-id p.N]`), and says it cannot answer when the papers do not
   contain the answer.

Everything runs on a laptop CPU with about 5 GB of RAM; only the final answer step calls an API.

## Results

The 60 evaluation questions were written by hand, each with a reference answer and a
supporting quote from the paper. They were split (fixed seed) into 20 development
questions, used to choose the settings, and 40 test questions, run once at the end with
the configuration frozen and the targets written down beforehand. The question texts and
reference answers are not published here.

### Retrieval: before and after (20 development questions, 19 of them answerable)

"Page" means the right paper **and** the right page was found, which is strict: a
correct passage on a neighbouring page counts as a miss.

| Setting | page@1 | page@5 | MRR |
|---|---|---|---|
| Baseline: dense search only | 1 / 19 | 4 / 19 | 0.11 |
| Hybrid search + cross-encoder rerank (final) | 7 / 19 | 7 / 19 | 0.40 |

The reranker costs time (about 4.4 s of retrieval per question, against 0.2 s without it).

### Final test: 40 questions, against the targets set before the run

Hand-graded by the author. Intervals are 95 % Wilson intervals.

| Target (set before the run) | Result | Verdict |
|---|---|---|
| At least 75 % of answers fully correct | **35 / 40 = 87.5 %** (73.9 to 94.5 %) | met, but the lower end of the interval is just under 75 % |
| Unanswerable questions: no invented answers | 3 / 3 refused, 0 invented | met |
| Answerable questions wrongly refused: at most 10 % | 4 / 37 = 10.8 % (4.3 to 24.7 %) | **missed** (by one question) |
| Median time per question under 10 s | 6.3 s | met |
| Retrieval hit rates | page@1 35 %, page@5 59 %, MRR 0.46 | reported only, no target |

- All 17 number questions were correct by hand check, and 18 of 23 other questions.
- The 5 wrong answers: 4 were refusals because the right page was not among the 5 passages
  shown to the model (a retrieval failure; the refusal itself was correct for what it saw),
  and 1 was an empty answer (see limitations).
- A second run gave the same retrieved passages for all 40 questions, but the wording
  differed in 30 of 40 answers (the model has no temperature setting), and one answer was
  empty. The first run is the official result.
- Cost: about $0.0005 per question ($0.019 for all 40).
- Faithfulness (does every claim follow from the passages) was **not measured
  automatically**; the author checked by hand that each correct answer's citation supports it.

## Known limitations

- **Comparison and multi-paper questions are retrieved poorly.** None of the 4 such
  questions had all its source passages found, and 3 of them became wrong refusals. One
  search has to pull passages from two different papers.
- **A 600-token output cap can empty an answer.** One test answer (q060) came back empty
  because the model used its whole budget without writing visible text, and it counted as
  wrong. The second run had two more cut-off or empty answers.
- **The automatic number check is weak.** It takes the first number in the answer, so
  names such as GWTC-3 or GW170817 fool it. It scored 9 / 17 where the hand check found
  17 / 17, so the hand check is the reported result.
- **The page metric is strict.** It undercounts retrieval when the right passage is on a
  neighbouring page, so the retrieval figures are a lower bound.
- **The test set is small.** 40 questions give a wide interval (73.9 to 94.5 %), and the
  4 comparison and multi-paper questions are too few for firm conclusions.

## Next version

- One search per paper for multi-paper questions, so each source paper is retrieved.
- A higher token cap, with empty or cut-off answers caught and reported as errors.
- A better number checker that finds the number the answer actually claims.

## How to run

Python 3.11 or newer. The PDFs and extracted text are not in the repository (copyright), so
the first steps download and process them.

```bash
# 1. Install (CPU-only PyTorch first, to avoid the large GPU build)
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# 2. Build the data: download the 42 papers, extract text, chunk, embed
#    (the embedding step takes about 20 minutes on a laptop CPU)
python -m gw_rag.download
python -m gw_rag.extract
python -m gw_rag.chunk
python -m gw_rag.index
```

Only the answer step needs an API key: put `ANTHROPIC_API_KEY=...` in a `.env` file in the
project root (it is git-ignored). Retrieval, the evaluation with `--retrieval-only` and the
tests need no key.

Ask one question:

```python
import anthropic
from gw_rag.answer import answer_question, load_api_key
from gw_rag.index import Index
from gw_rag.retrieval import build_retriever

question = "What was the chirp mass of GW150914?"   # your question here
passages = build_retriever(Index.load()).search(question, 5)
client = anthropic.Anthropic(api_key=load_api_key())
print(answer_question(client, question, passages)["answer"])
```

Run the development evaluation. The question files are private and not in the repository, so
supply your own JSON-lines file (the format is in [`eval/README.md`](eval/README.md)):

```bash
python -m gw_rag.evaluate --questions eval/dev.jsonl --retrieval-only   # retrieval only, no key
python -m gw_rag.evaluate --questions eval/dev.jsonl                     # with answers (needs the key)
pytest                                                                   # the tests, no network
```

## More

- Paper corpus: [`data/papers.csv`](data/papers.csv)
- Design decisions, experiments and every failure in detail: [`DECISIONS.md`](DECISIONS.md)
