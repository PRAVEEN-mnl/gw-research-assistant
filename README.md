# gw-research-assistant

A question-answering system (retrieval-augmented generation) over gravitational-wave
research papers from the LIGO-Virgo-KAGRA era.

The aim is an **honestly evaluated** system rather than a demo: retrieval quality,
answer correctness, faithfulness to sources, cost and latency are measured, and failure
cases are reported.

> Status: work in progress (step 1: project setup and paper corpus).

- Paper corpus: [`data/papers.csv`](data/papers.csv)
- Design decisions: [`DECISIONS.md`](DECISIONS.md)
