"""Second-stage reranking with a cross-encoder.

Retrieval uses a *bi-encoder*: query and chunk are embedded separately, which is
fast (chunk vectors are precomputed) but the model never sees them together.

A *cross-encoder* reads "query + chunk" as one input and outputs a relevance
score. It is much more accurate but too slow to run over the whole corpus, so the
standard recipe is two stages:

    retrieve ~20 candidates cheaply  ->  rerank them precisely  ->  keep the top 5
"""

from __future__ import annotations

from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]: ...


class FastEmbedReranker:
    """MiniLM cross-encoder trained on MS MARCO passage ranking (~80 MB, ONNX)."""

    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self._model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, documents)]
