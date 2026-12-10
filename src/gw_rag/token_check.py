"""Count the tokens of every chunk with the embedding model's own tokenizer and report how many
exceed the model's input limit (text beyond it is cut silently when embedding).

Only the tokenizer is downloaded (a few hundred KB); no model is run and nothing is embedded.

Usage (from the project root):
    python -m gw_rag.token_check
"""

import sys

from transformers import AutoTokenizer

from gw_rag.chunk import CHUNKS_FILE
from gw_rag.extract import PROCESSED_DIR, read_jsonl

MODEL = "BAAI/bge-small-en-v1.5"
LIMIT = 512


def token_counts(texts: list[str], tokenizer) -> list[int]:
    """Number of tokens per text, including the two special tokens the model adds."""
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=True)["input_ids"]]


def main(argv: list[str]) -> int:
    chunks = read_jsonl(PROCESSED_DIR / argv[1] if len(argv) > 1 else CHUNKS_FILE)
    counts = token_counts([c["text"] for c in chunks], AutoTokenizer.from_pretrained(MODEL))
    ordered = sorted(counts)
    over = [(n, c["chunk_id"]) for n, c in zip(counts, chunks) if n > LIMIT]
    print(f"{len(chunks)} chunks; tokens per chunk: median {ordered[len(ordered) // 2]}, "
          f"95th percentile {ordered[int(len(ordered) * 0.95)]}, max {ordered[-1]}")
    print(f"over the {LIMIT}-token limit: {len(over)} chunks ({100 * len(over) / len(chunks):.1f} %)")
    for n, chunk_id in sorted(over, reverse=True)[:10]:
        print(f"  {n} tokens  {chunk_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
