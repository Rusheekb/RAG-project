"""HTTP API (FastAPI).

    GET  /              minimal web UI
    GET  /health        liveness + index size
    POST /query         full answer as JSON
    POST /query/stream  answer streamed as Server-Sent Events (SSE)

Run with:  rag serve   (or: uvicorn rag.api:app --reload)
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag.config import RetrievalMode, get_settings
from rag.models import Answer
from rag.pipeline import RAGPipeline

logger = logging.getLogger("rag.api")
STATIC_DIR = Path(__file__).parent / "static"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: RetrievalMode | None = None
    rerank: bool | None = None

    def overrides(self) -> dict:
        return {"top_k": self.top_k, "mode": self.mode, "rerank": self.rerank}


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Build the app. Tests pass a pipeline with fakes; production builds it at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Loading models takes a few seconds, so do it once at startup, not per request.
        app.state.pipeline = pipeline or RAGPipeline.from_settings(get_settings())
        yield

    app = FastAPI(title="RAG API", version="0.1.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "chunks": len(request.app.state.pipeline.retriever.chunks)}

    @app.post("/query", response_model=Answer)
    def query(body: QueryRequest, request: Request) -> Answer:
        try:
            return request.app.state.pipeline.ask(body.question, **body.overrides())
        except Exception as exc:  # surface a clean error instead of a stack trace
            logger.exception("query failed")
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/query/stream")
    def query_stream(body: QueryRequest, request: Request) -> StreamingResponse:
        pipeline: RAGPipeline = request.app.state.pipeline

        def events() -> Iterator[str]:
            try:
                for event in pipeline.stream(body.question, **body.overrides()):
                    yield _sse(event["type"], event)
            except Exception as exc:
                logger.exception("stream failed")
                yield _sse("error", {"type": "error", "message": str(exc)})

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def _sse(event: str, data: dict) -> str:
    """Format one Server-Sent Event: an `event:` line, a `data:` line, a blank line."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# `uvicorn rag.api:app` looks for this module-level object.
app = create_app()
