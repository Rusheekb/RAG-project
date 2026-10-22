"""Shared fixtures: a tiny in-memory RAG stack that needs no network or API key."""

import pytest
from qdrant_client import QdrantClient

from rag.embeddings import HashingEmbedder
from rag.generation.llm import FakeLLM
from rag.ingest.chunking import chunk_documents
from rag.models import Chunk, Document
from rag.pipeline import RAGPipeline
from rag.retrieval.retriever import Retriever
from rag.vectorstore import QdrantVectorStore

DOCS = [
    Document(
        doc_id="walrus",
        title="PEP 572: Assignment Expressions",
        source="walrus.md",
        text="# Abstract\n\nThe := operator assigns to a name inside an expression. "
        "It became known as the walrus operator.\n\n# Scope\n\nIt cannot be used "
        "unparenthesized at the top level of an expression statement.",
    ),
    Document(
        doc_id="style",
        title="PEP 8: Style Guide",
        source="style.md",
        text="# Indentation\n\nUse 4 spaces per indentation level.\n\n# Line length\n\n"
        "Limit all lines to a maximum of 79 characters.",
    ),
    Document(
        doc_id="fstrings",
        title="PEP 498: Literal String Interpolation",
        source="fstrings.md",
        text="# Abstract\n\nAn f-string is a string literal prefixed with f that "
        "contains expressions inside braces.",
    ),
]


@pytest.fixture
def chunks() -> list[Chunk]:
    return chunk_documents(DOCS, chunk_size=200, chunk_overlap=20)


@pytest.fixture
def retriever(chunks) -> Retriever:
    embedder = HashingEmbedder(dim=128)
    store = QdrantVectorStore(QdrantClient(location=":memory:"), "test")
    store.recreate(dim=embedder.dim)
    store.add(chunks, embedder.embed_documents([c.embedding_text() for c in chunks]))
    return Retriever(chunks, embedder, store, reranker=None, candidate_k=10)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def pipeline(retriever, fake_llm) -> RAGPipeline:
    return RAGPipeline(retriever, fake_llm, top_k=3, mode="hybrid", rerank=False)
