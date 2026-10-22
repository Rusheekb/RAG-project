"""Central configuration.

Every knob in the system lives here so experiments are reproducible: change a value
in `.env` (prefixed with RAG_) instead of editing code. pydantic-settings reads
environment variables and validates their types for us.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["dense", "sparse", "hybrid"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # --- Paths -----------------------------------------------------------------
    corpus_dir: Path = Path("data/corpus")
    storage_dir: Path = Path("storage")

    # --- Chunking --------------------------------------------------------------
    # Sizes are in characters. ~1,000 chars is roughly 200-250 tokens of English.
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # --- Embeddings & vector store ---------------------------------------------
    # "hashing" = offline test embedder (no download, keyword-overlap only).
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    collection_name: str = "documents"
    # If set, talk to a Qdrant server (e.g. the one in docker-compose).
    # If unset, Qdrant runs embedded and persists to `storage_dir / "qdrant"`.
    qdrant_url: str | None = None

    # --- Retrieval -------------------------------------------------------------
    retrieval_mode: RetrievalMode = "hybrid"
    # How many candidates each retriever returns before fusion / reranking.
    candidate_k: int = 20
    # How many chunks finally go into the prompt.
    top_k: int = 5
    # Reciprocal Rank Fusion constant (60 is the value from the original paper).
    rrf_k: int = 60

    # --- Reranking -------------------------------------------------------------
    use_reranker: bool = True
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- Generation ------------------------------------------------------------
    # "fake" = offline FakeLLM, handy for demos and tests without an API key.
    llm_model: str = "claude-opus-5-5"
    # Effort trades answer quality against latency/cost. Grounded Q&A over a few
    # chunks is not a hard reasoning task, so "low" is a sensible default.
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    llm_max_tokens: int = 4096

    # --- Evaluation ------------------------------------------------------------
    judge_model: str = "claude-opus-5-5"

    @property
    def chunks_path(self) -> Path:
        return self.storage_dir / "chunks.jsonl"

    @property
    def manifest_path(self) -> Path:
        return self.storage_dir / "manifest.json"

    @property
    def qdrant_path(self) -> Path:
        return self.storage_dir / "qdrant"


@lru_cache
def get_settings() -> Settings:
    return Settings()
