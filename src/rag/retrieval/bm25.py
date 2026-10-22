"""BM25 keyword search, implemented from scratch.

Dense embeddings are great at meaning ("how do I name constants?") but can miss
exact tokens such as identifiers, error codes or version numbers ("PEP 604",
"__aenter__"). BM25 -- the ranking function behind classic search engines like
Lucene/Elasticsearch -- is great at exactly that. Hybrid search combines both.

For a query q with terms t and a document d:

    score(d, q) = sum over t in q of  IDF(t) * tf(t,d) * (k1 + 1)
                                      -------------------------------------------
                                      tf(t,d) + k1 * (1 - b + b * |d| / avgdl)

- tf(t,d): how often t appears in d (more is better, with diminishing returns via k1)
- IDF(t):  rare terms matter more than common ones
- |d|/avgdl: long documents are penalised a bit (controlled by b)
"""

from __future__ import annotations

import math
import re
from collections import Counter

# A small stopword list: these words appear everywhere and carry no signal.
STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i if in is it its of on or that the "
    "this to was what when where which who why will with do does can should would".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; keeps underscores so `__init__` stays one token."""
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(doc) for doc in corpus]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_lengths) / max(len(corpus), 1)
        self.term_freqs = [Counter(tokens) for tokens in self.doc_tokens]

        # Document frequency: in how many documents does each term appear?
        doc_freq: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        n = len(corpus)
        # The "+1 inside the log" variant keeps IDF positive even for very common terms.
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def score(self, query: str) -> list[float]:
        terms = tokenize(query)
        scores = [0.0] * len(self.doc_tokens)
        for i, tf in enumerate(self.term_freqs):
            norm = self.k1 * (1 - self.b + self.b * self.doc_lengths[i] / self.avgdl)
            for term in terms:
                freq = tf.get(term)
                if freq:
                    scores[i] += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return scores

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return the top-k (document_index, score) pairs with a positive score."""
        scores = self.score(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(i, scores[i]) for i in ranked[:k] if scores[i] > 0]
