"""The online RAG pipeline: question -> retrieve -> prompt -> generate -> cite.

`RAGPipeline.from_settings()` wires up the real components. Tests build the
pipeline directly with fakes, which is why every dependency is passed in rather
than created inside the class (dependency injection).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

from rag.config import RetrievalMode, Settings
from rag.generation.citations import extract_citations
from rag.generation.llm import LLM
from rag.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from rag.models import Answer, RetrievedChunk
from rag.retrieval.retriever import Retriever


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        rerank: bool = True,
    ):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.mode = mode
        self.rerank = rerank

    @classmethod
    def from_settings(cls, settings: Settings, llm: LLM | None = None) -> RAGPipeline:
        from rag.embeddings import make_embedder
        from rag.generation.llm import make_llm
        from rag.indexing import check_manifest, load_chunks
        from rag.retrieval.rerank import FastEmbedReranker
        from rag.vectorstore import QdrantVectorStore, make_client

        check_manifest(settings)
        store = QdrantVectorStore(
            make_client(settings.qdrant_url, settings.qdrant_path), settings.collection_name
        )
        retriever = Retriever(
            chunks=load_chunks(settings.chunks_path),
            embedder=make_embedder(settings.embedding_model),
            vector_store=store,
            reranker=FastEmbedReranker(settings.reranker_model) if settings.use_reranker else None,
            candidate_k=settings.candidate_k,
            rrf_k=settings.rrf_k,
        )
        return cls(
            retriever,
            llm or make_llm(settings),
            top_k=settings.top_k,
            mode=settings.retrieval_mode,
            rerank=settings.use_reranker,
        )

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        mode: RetrievalMode | None = None,
        rerank: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve with the pipeline defaults, optionally overridden per request."""
        return self.retriever.retrieve(
            question,
            top_k=top_k or self.top_k,
            mode=mode or self.mode,
            rerank=self.rerank if rerank is None else rerank,
        )

    def stream(self, question: str, **overrides: Any) -> Iterator[dict[str, Any]]:
        """Yield events: one "sources", many "token", one final "done".

        This shape maps directly onto Server-Sent Events in the API, so a UI can
        show the sources immediately and then render the answer as it streams.
        `overrides` are passed to `retrieve` (top_k, mode, rerank).
        """
        start = time.perf_counter()
        contexts = self.retrieve(question, **overrides)
        timings = dict(self.retriever.last_timings_ms)
        yield {"type": "sources", "contexts": [c.model_dump() for c in contexts]}

        gen_start = time.perf_counter()
        llm_stream = self.llm.stream(SYSTEM_PROMPT, build_user_prompt(question, contexts))
        parts: list[str] = []
        first_token_ms = None
        for text in llm_stream.text_chunks:
            if first_token_ms is None:
                first_token_ms = _ms_since(start)
            parts.append(text)
            yield {"type": "token", "text": text}
        timings["generation"] = _ms_since(gen_start)
        timings["time_to_first_token"] = first_token_ms or timings["generation"]
        timings["total"] = _ms_since(start)

        answer = Answer(
            question=question,
            answer="".join(parts),
            citations=extract_citations("".join(parts), contexts),
            contexts=contexts,
            timings_ms=timings,
            usage=llm_stream.usage,
        )
        yield {"type": "done", "answer": answer.model_dump()}

    def ask(self, question: str, **overrides: Any) -> Answer:
        """Non-streaming convenience wrapper around `stream`."""
        for event in self.stream(question, **overrides):
            if event["type"] == "done":
                return Answer.model_validate(event["answer"])
        raise RuntimeError("pipeline ended without a 'done' event")


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
