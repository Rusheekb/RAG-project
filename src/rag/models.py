"""Core data types that flow through the pipeline.

    Document --(chunking)--> Chunk --(retrieval)--> RetrievedChunk --(generation)--> Answer

Keeping these small and explicit makes every stage easy to test in isolation.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A whole source file after loading, before chunking."""

    doc_id: str  # stable identifier, e.g. "pep-0572"
    title: str
    text: str
    source: str  # path or URL the document came from
    metadata: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrievable unit of text. This is what gets embedded and indexed."""

    chunk_id: str  # f"{doc_id}::{index}"
    doc_id: str
    title: str
    section: str  # heading path, e.g. "Specification > Scope of the target"
    text: str
    index: int  # position of the chunk within its document
    metadata: dict[str, str] = Field(default_factory=dict)

    def embedding_text(self) -> str:
        """Text used for embedding and keyword search.

        Prepending the document title and section ("contextual chunk headers")
        helps retrieval: a chunk that only says "this proposal adds a new
        operator" becomes findable by the query "walrus operator PEP 572".
        """
        header = f"{self.title}"
        if self.section:
            header += f" > {self.section}"
        return f"{header}\n\n{self.text}"


class RetrievedChunk(BaseModel):
    """A chunk plus the score that got it retrieved."""

    chunk: Chunk
    score: float
    # Which retriever(s) found it -- handy for debugging hybrid search.
    retriever: str = ""


class Citation(BaseModel):
    number: int  # the [n] marker used in the answer text
    chunk_id: str
    doc_id: str
    title: str
    section: str
    snippet: str


class Answer(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    contexts: list[RetrievedChunk]
    # Per-stage latency in milliseconds plus token usage; returned to the
    # client so performance is observable without extra tooling.
    timings_ms: dict[str, float] = Field(default_factory=dict)
    usage: dict[str, int] = Field(default_factory=dict)
