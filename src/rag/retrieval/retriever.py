"""The retrieval stage: query in, the most relevant chunks out.

    query --+--> dense  (embeddings + Qdrant) --+
            |                                   +--> RRF fusion --> rerank --> top_k
            +--> sparse (BM25 keywords)       --+

`mode` selects dense only, sparse only, or hybrid, which is what lets the eval
harness compare strategies on the same data.
"""

from __future__ import annotations

import time

from rag.config import RetrievalMode
from rag.embeddings import Embedder
from rag.models import Chunk, RetrievedChunk
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.rerank import Reranker
from rag.vectorstore import QdrantVectorStore


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        vector_store: QdrantVectorStore,
        reranker: Reranker | None = None,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ):
        self.chunks = chunks
        self.by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.embedder = embedder
        self.vector_store = vector_store
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        # BM25 is cheap to rebuild, so we keep it in memory instead of persisting it.
        self.bm25 = BM25Index([chunk.embedding_text() for chunk in chunks])
        # Filled on every call so callers can report per-stage latency.
        self.last_timings_ms: dict[str, float] = {}

    def dense_search(self, query: str, k: int) -> list[tuple[str, float]]:
        return self.vector_store.search(self.embedder.embed_query(query), k)

    def sparse_search(self, query: str, k: int) -> list[tuple[str, float]]:
        return [(self.chunks[i].chunk_id, score) for i, score in self.bm25.search(query, k)]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        rerank: bool = True,
    ) -> list[RetrievedChunk]:
        timings: dict[str, float] = {}
        k = self.candidate_k

        start = time.perf_counter()
        if mode == "dense":
            candidates = self.dense_search(query, k)
            label = "dense"
        elif mode == "sparse":
            candidates = self.sparse_search(query, k)
            label = "sparse"
        else:
            dense = self.dense_search(query, k)
            sparse = self.sparse_search(query, k)
            fused = reciprocal_rank_fusion(
                [[cid for cid, _ in dense], [cid for cid, _ in sparse]], k=self.rrf_k
            )
            candidates = fused[:k]
            label = "hybrid"
        timings["retrieval"] = _ms_since(start)

        results = [
            RetrievedChunk(chunk=self.by_id[cid], score=score, retriever=label)
            for cid, score in candidates
            if cid in self.by_id
        ]

        if rerank and self.reranker is not None and results:
            start = time.perf_counter()
            scores = self.reranker.score(query, [r.chunk.embedding_text() for r in results])
            for result, score in zip(results, scores, strict=True):
                result.score = score
                result.retriever += "+rerank"
            results.sort(key=lambda r: r.score, reverse=True)
            timings["rerank"] = _ms_since(start)

        self.last_timings_ms = timings
        return results[:top_k]


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
