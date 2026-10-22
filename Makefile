# Common tasks. Run `make help` to list them.
.PHONY: help install test lint format index serve ask eval eval-full demo-offline docker-up

help:  ## Show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## Install dependencies (incl. dev tools) into .venv
	uv sync

test:  ## Run the test suite
	uv run pytest

lint:  ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-format and auto-fix lint issues
	uv run ruff format .
	uv run ruff check --fix .

index:  ## Build the search index from data/corpus
	uv run rag ingest

serve:  ## Start the API + web UI on http://127.0.0.1:8000
	uv run rag serve --reload

eval:  ## Retrieval eval (free, no API key)
	uv run rag eval

eval-full:  ## Retrieval + end-to-end eval with LLM judge (needs ANTHROPIC_API_KEY)
	uv run rag eval --generation

# Runs the whole system with no downloads and no API key: keyword-hash embeddings,
# no reranker, and a fake LLM. Useful to check the plumbing, useless for quality.
OFFLINE = RAG_EMBEDDING_MODEL=hashing RAG_USE_RERANKER=false RAG_LLM_MODEL=fake RAG_STORAGE_DIR=storage-offline
demo-offline:  ## Ingest + eval + one question, fully offline
	$(OFFLINE) uv run rag ingest
	$(OFFLINE) uv run rag eval --out-dir data/eval/results/offline
	$(OFFLINE) uv run rag ask "How many spaces per indentation level?"

docker-up:  ## Run API + Qdrant server with docker compose
	docker compose up --build
