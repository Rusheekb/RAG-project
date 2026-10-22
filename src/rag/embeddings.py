"""Turn text into vectors.

An embedding model maps text to a point in a high-dimensional space where
semantically similar texts land close together. We compare points with cosine
similarity, so every embedder here returns L2-normalised vectors (then cosine
similarity is just a dot product).

`Embedder` is a Protocol (an interface): any class with these methods works. That
lets tests swap in `HashingEmbedder`, which needs no model download.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    """Local ONNX embedding model via `fastembed` -- fast on CPU, no PyTorch needed.

    The default, BAAI/bge-small-en-v1.5, is a 384-dimensional model (~130 MB) that
    scores well on the MTEB retrieval benchmark for its size. BGE models are
    trained with an instruction prefix for queries; fastembed's `query_embed`
    adds it for us, which is why queries and documents use different methods.
    """

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # lazy: model loads only when needed

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)
        self.dim = len(self.embed_query("probe"))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self._model.embed(texts, batch_size=64)), dtype=np.float32)
        return _normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.array(next(iter(self._model.query_embed(text))), dtype=np.float32)
        return _normalize(vector[None, :])[0]


class HashingEmbedder:
    """A deterministic, dependency-free embedder for tests and offline demos.

    Each token is hashed into one of `dim` buckets ("the hashing trick"). It only
    captures word overlap -- no semantics -- so never use it for real retrieval.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"\w+", text.lower()):
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
            vector[bucket] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack([self._embed(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._embed(text)[None, :])[0]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def make_embedder(model_name: str) -> Embedder:
    """`"hashing"` selects the offline test embedder; anything else is a fastembed model."""
    if model_name == "hashing":
        return HashingEmbedder()
    return FastEmbedEmbedder(model_name)
