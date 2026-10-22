FROM python:3.12-slim

# uv: fast, reproducible installs from uv.lock
COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"

# Install dependencies first so this layer is cached when only the code changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY data ./data
RUN uv sync --frozen --no-dev

# Model weights are downloaded on first use and cached here (mount a volume to keep them).
ENV HF_HOME=/app/.cache/huggingface FASTEMBED_CACHE_PATH=/app/.cache/fastembed

EXPOSE 8000
# Build the index on startup (fast for this corpus), then serve.
CMD ["sh", "-c", "rag ingest && rag serve --host 0.0.0.0 --port 8000"]
