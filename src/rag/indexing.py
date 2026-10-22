"""Offline indexing: load -> chunk -> embed -> store.

This runs once (or whenever the corpus changes), not per query. The chunks are
also written to a JSONL file: it is the source of truth for chunk text and lets
us rebuild the in-memory BM25 index at startup without touching the vector DB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rag.config import Settings
from rag.embeddings import Embedder
from rag.ingest.chunking import chunk_documents
from rag.ingest.loaders import load_directory
from rag.models import Chunk
from rag.vectorstore import QdrantVectorStore


@dataclass
class IndexStats:
    documents: int
    chunks: int
    avg_chunk_chars: float


def build_index(settings: Settings, embedder: Embedder, store: QdrantVectorStore) -> IndexStats:
    docs = load_directory(settings.corpus_dir)
    if not docs:
        raise FileNotFoundError(f"No supported documents found in {settings.corpus_dir}")

    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
    vectors = embedder.embed_documents([chunk.embedding_text() for chunk in chunks])

    store.recreate(dim=vectors.shape[1])
    store.add(chunks, vectors)
    save_chunks(chunks, settings.chunks_path)
    write_manifest(settings)

    return IndexStats(
        documents=len(docs),
        chunks=len(chunks),
        avg_chunk_chars=round(sum(len(c.text) for c in chunks) / len(chunks), 1),
    )


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build the index first: `rag ingest`")
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate(json.loads(line)) for line in f if line.strip()]


# The manifest records how the index was built. Querying with a different
# embedding model than the one used at indexing time silently returns garbage
# (the vectors live in different spaces), so we fail loudly instead.
def write_manifest(settings: Settings) -> None:
    manifest = {
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
    settings.manifest_path.write_text(json.dumps(manifest, indent=2))


def check_manifest(settings: Settings) -> None:
    if not settings.manifest_path.exists():
        raise FileNotFoundError("No index found. Build it first: `rag ingest`")
    built_with = json.loads(settings.manifest_path.read_text())["embedding_model"]
    if built_with != settings.embedding_model:
        raise ValueError(
            f"Index was built with embedding model {built_with!r} but the current setting is "
            f"{settings.embedding_model!r}. Re-run `rag ingest` or change RAG_EMBEDDING_MODEL."
        )
