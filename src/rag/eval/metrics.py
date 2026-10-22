"""Retrieval metrics. All take, per question, the ranked list of relevance flags
(True = the chunk at that rank is relevant) and average over questions.

- Hit@k: did *any* relevant chunk make it into the top k? This is what matters
  for RAG -- if the evidence is not in the prompt, the LLM cannot use it.
- MRR (Mean Reciprocal Rank): 1/rank of the first relevant chunk (0 if none).
  Rewards putting the evidence near the top, which matters because LLMs attend
  best to the start of the context and because you may want a smaller top_k.
"""

from __future__ import annotations

import statistics


def hit_at_k(ranked_relevance: list[list[bool]], k: int) -> float:
    if not ranked_relevance:
        return 0.0
    return sum(any(flags[:k]) for flags in ranked_relevance) / len(ranked_relevance)


def mrr(ranked_relevance: list[list[bool]]) -> float:
    if not ranked_relevance:
        return 0.0
    total = 0.0
    for flags in ranked_relevance:
        for rank, relevant in enumerate(flags, start=1):
            if relevant:
                total += 1.0 / rank
                break
    return total / len(ranked_relevance)


def percentile(values: list[float], pct: float) -> float:
    """Latency percentile, e.g. pct=95 for p95."""
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(pct) - 1]
