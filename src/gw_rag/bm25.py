"""BM25 keyword search over the chunks (experiment A, DECISIONS.md). No model, no extra dependency.

BM25 scores a chunk by how many of the question's words it contains, giving more weight to rare
words (event names like 'gw190814', numbers) and less to long chunks. Words are lower-case runs of
letters and digits; there is no stemming and no stop-word list, so the method is easy to explain.
"""

import math
import re
from collections import Counter, defaultdict

import numpy as np

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, texts: list[str], k1: float = K1, b: float = B):
        self.k1, self.b = k1, b
        docs = [tokenize(t) for t in texts]
        self.n = len(docs)
        self.lengths = np.array([len(d) for d in docs], dtype=np.float64)
        self.avg_length = self.lengths.mean() if self.n else 0.0
        postings = defaultdict(list)  # word -> [(chunk number, count), ...]
        for number, doc in enumerate(docs):
            for word, count in Counter(doc).items():
                postings[word].append((number, count))
        self.postings = {w: (np.array([p[0] for p in ps]), np.array([p[1] for p in ps], dtype=np.float64))
                         for w, ps in postings.items()}

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk for the query (0 where no query word occurs)."""
        total = np.zeros(self.n)
        for word in set(tokenize(query)):
            if word not in self.postings:
                continue
            rows, counts = self.postings[word]
            idf = math.log(1 + (self.n - len(rows) + 0.5) / (len(rows) + 0.5))
            norm = counts + self.k1 * (1 - self.b + self.b * self.lengths[rows] / self.avg_length)
            total[rows] += idf * counts * (self.k1 + 1) / norm
        return total
