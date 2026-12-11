"""Answer a question from the retrieved chunks with Claude Haiku (baseline v1).

The model sees only the retrieved passages and must cite them as [arXiv-id p.N]; if the
passages do not contain the answer it must reply with the fixed phrase NOT_IN_SOURCES, so
that declining can be detected automatically. No temperature is set: claude-haiku-5-5 accepts no sampling
parameters (temperature, top_p, top_k), so runs are NOT exactly repeatable; every answer is saved in the
results files so that each run can be audited (DECISIONS.md, D-llm).

The API key is read from the environment or from a line ANTHROPIC_API_KEY=... in .env
(git-ignored). It is never printed or logged.
"""

import os
import re
import time
from pathlib import Path

from gw_rag.download import ROOT

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 600
# Price of claude-haiku-5-5 in US dollars per million tokens, for prompts up to 100K tokens (base rate; a 1.1x
# multiplier applies to US-only inference, which is not used here). Source: the Claude pricing page
# https://platform.claude.com/docs/en/about-claude/pricing, read on 2026-12-11. Check it before quoting costs.
PRICE_INPUT_PER_M = 0.10
PRICE_OUTPUT_PER_M = 0.50
DECLINE = "NOT_IN_SOURCES"

SYSTEM = f"""You answer questions about gravitational-wave research papers, using ONLY the numbered passages given.
Rules:
- Answer briefly and directly. For a number, give the number with its unit and uncertainty if the passage has one.
- After each claim cite the passage as [ARXIV_ID p.PAGE], for example [1602.03837 p.1], using the id and page shown in the passage header.
- If the passages do not contain the answer, reply with exactly {DECLINE} and nothing else. Do not guess and do not use outside knowledge.
- Passages come from PDF text extraction: equations may be garbled and tables may have lost their structure."""

_CITATION = re.compile(r"\[([\w./\-]+) p\.(\d+)\]")


def load_api_key(env_file: Path = ROOT / ".env") -> str | None:
    """The key from the environment, else from .env, else None. Never prints it."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "ANTHROPIC_API_KEY" and value.strip():
                return value.strip().strip("'\"")
    return None


def build_prompt(question: str, chunks: list[dict]) -> str:
    passages = "\n\n".join(f"[{i}] (paper {c['arxiv_id']}, page {c['page']}; cite as [{c['arxiv_id']} p.{c['page']}])\n{c['text']}"
                           for i, c in enumerate(chunks, start=1))
    return f"Passages:\n\n{passages}\n\nQuestion: {question}"


def parse_citations(answer: str) -> list[tuple[str, int]]:
    """[(arxiv_id, page), ...] cited in the answer, in order, without duplicates."""
    seen = []
    for arxiv_id, page in _CITATION.findall(answer):
        if (arxiv_id, int(page)) not in seen:
            seen.append((arxiv_id, int(page)))
    return seen


def is_decline(answer: str) -> bool:
    return DECLINE in answer


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICE_INPUT_PER_M + output_tokens * PRICE_OUTPUT_PER_M) / 1_000_000


def answer_question(client, question: str, chunks: list[dict], model: str = MODEL) -> dict:
    """Ask the model. Returns the answer text, citations, token counts and the time taken."""
    start = time.time()
    response = client.messages.create(model=model, max_tokens=MAX_TOKENS, system=SYSTEM,
                                      messages=[{"role": "user", "content": build_prompt(question, chunks)}])
    text = "".join(block.text for block in response.content if getattr(block, "type", "text") == "text").strip()
    return {"answer": text, "cited": parse_citations(text), "declined": is_decline(text),
            "input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens,
            "cost_usd": cost_usd(response.usage.input_tokens, response.usage.output_tokens),
            "seconds": round(time.time() - start, 2)}
