"""Reciprocal Rank Fusion (RRF): merge several ranked lists into one.

BM25 scores (unbounded, e.g. 0-30) and cosine similarities (-1 to 1) live on
different scales, so adding them directly is meaningless. RRF sidesteps that by
using only each item's *rank*:

    rrf_score(d) = sum over rankings r of  1 / (k + rank_r(d))

An item ranked highly by several retrievers wins. k (default 60, from Cormack et
al., 2009) dampens the advantage of the very top ranks. It is simple, has no
parameters to train, and is hard to beat -- which is why most vector databases
ship it as their default hybrid strategy.
"""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked lists of ids into one list of (id, score), best first."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
