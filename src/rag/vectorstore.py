"""Store chunk embeddings in Qdrant and search them by cosine similarity.

Qdrant is a production vector database. Its Python client can also run *embedded*
(in-process, persisted to a local folder) which is what we use by default -- no
server to start. Point `RAG_QDRANT_URL` at a server (see docker-compose.yml) and the
exact same code talks to it instead.

Why a vector database rather than `numpy` and a for-loop? For a few thousand
chunks brute force is fine; with millions you need approximate nearest-neighbour
indexes (Qdrant uses HNSW), filtering on metadata, and persistence.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag.models import Chunk


def make_client(url: str | None, path: Path) -> QdrantClient:
    if url:
        return QdrantClient(url=url)
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


class QdrantVectorStore:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    def recreate(self, dim: int) -> None:
        """Drop and recreate the collection (ingestion always rebuilds from scratch)."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    def add(self, chunks: list[Chunk], vectors: np.ndarray, batch_size: int = 256) -> None:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            points = [
                PointStruct(
                    # Qdrant ids must be ints or UUIDs; derive a stable UUID from chunk_id.
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                    vector=vectors[start + i].tolist(),
                    payload={"chunk_id": chunk.chunk_id},
                )
                for i, chunk in enumerate(batch)
            ]
            self.client.upsert(self.collection, points=points)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Return the top-k (chunk_id, cosine_similarity) pairs."""
        response = self.client.query_points(
            self.collection, query=query_vector.tolist(), limit=k, with_payload=True
        )
        return [(point.payload["chunk_id"], point.score) for point in response.points]

    def count(self) -> int:
        return self.client.count(self.collection).count
