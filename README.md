# RAG over Python Enhancement Proposals

A Retrieval-Augmented Generation (RAG) system built like a production service rather than a notebook demo. It
answers questions about 22 Python Enhancement Proposals (PEPs) with **cited** answers, and it comes with an
**evaluation harness** that measures how much each design choice actually helps.

```text
$ rag ask "How can I make zip fail when the inputs have different lengths?"

Pass strict=True. With strict=True, zip raises a ValueError if the arguments are
exhausted at different lengths [1]. The error is raised at the point where
iteration would normally stop [1].

[1] PEP 618: Add Optional Length-Checking To zip — Specification
retrieval 38 ms · rerank 61 ms · first token 912 ms · total 2140 ms
```
<sub>Illustrative output: the exact wording and timings depend on your run.</sub>

## Highlights

- **Hybrid retrieval**: dense vector search (BGE embeddings in Qdrant) plus **BM25 written from scratch**, fused with
  **Reciprocal Rank Fusion**.
- **Two-stage ranking**: a cross-encoder reranker re-scores the top 20 candidates before the best 5 go into the prompt.
- **Grounded, cited generation**: Claude answers only from the retrieved sources, cites them as `[n]`, and replies with a
  fixed "I don't know" sentence when the sources don't contain the answer. Retrieved text is treated as untrusted
  input to limit prompt injection.
- **Evaluation harness**:
  - a hand-written golden set of 34 questions, each tied to a verbatim evidence quote
  - Hit@k and MRR for every retrieval strategy
  - an **LLM-as-judge** (structured outputs) that grades faithfulness and correctness
  - checks that the system abstains on unanswerable questions
- **Built to be run and operated**:
  - a FastAPI service that streams answers over **Server-Sent Events**, plus a small web UI
  - per-stage latency and token usage in every response
  - a CLI, Docker and docker-compose (with a Qdrant server), and GitHub Actions CI
- **Testable without a network**: the embedder, the vector store and the LLM all sit behind interfaces, so the
  42 tests and the CI smoke test run with no model downloads and no API key.

## Architecture

```mermaid
flowchart LR
    subgraph Offline indexing
        A[PEP .rst files] --> B[Loaders<br/>RST → Markdown headings]
        B --> C[Structure-aware chunker<br/>1000 chars, 150 overlap]
        C --> D[BGE-small embeddings]
        D --> E[(Qdrant)]
        C --> F[(chunks.jsonl)]
    end
    subgraph Online query
        Q[Question] --> G[Dense search]
        Q --> H[BM25 search]
        E --> G
        F --> H
        G --> I[RRF fusion<br/>top 20]
        H --> I
        I --> J[Cross-encoder rerank<br/>top 5]
        J --> K[Prompt with numbered sources]
        K --> L[Claude, streamed]
        L --> M[Answer + citations + timings]
    end
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design decisions and trade-offs.

## Results

> **TODO (owner):** run `make eval-full` with your API key and paste the two tables it prints here.
> Numbers in this section must come from your own run.

Retrieval on the 30 answerable golden questions, k = 5 (`make eval`, no API key needed):

| Retrieval config | Hit@1 | Hit@3 | Hit@5 | MRR | Doc Hit@5 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| sparse (BM25) | | | | | | | |
| dense | | | | | | | |
| hybrid (RRF) | | | | | | | |
| dense + rerank | | | | | | | |
| hybrid + rerank | | | | | | | |

End-to-end on all 34 questions, graded by an LLM judge (`make eval-full`):

| Metric | Value |
|---|---|
| Correctness | |
| Faithfulness | |
| Abstention accuracy (unanswerable) | |
| Citation rate | |
| Latency p50 / p95 | |

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
make install                 # create .venv and install dependencies
cp .env.example .env         # then add your ANTHROPIC_API_KEY
make index                   # chunk + embed the corpus (downloads ~200 MB of models on first run)
uv run rag retrieve "What is the walrus operator?"   # inspect retrieval, no API key needed
uv run rag ask "What is the walrus operator?"        # full RAG answer
make serve                   # web UI at http://127.0.0.1:8000, API docs at /docs
make eval                    # compare retrieval strategies
make eval-full               # plus answer quality with an LLM judge
```

No API key yet? `make demo-offline` runs the whole pipeline with stand-in components to check that everything is
wired up.

Docker: `docker compose up --build` starts the API and a Qdrant server.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/query` | `{"question": "...", "top_k": 5, "mode": "hybrid", "rerank": true}` → answer, citations, contexts, timings, token usage |
| `POST` | `/query/stream` | Same input. Returns SSE events: `sources`, then `token` events, then `done` |
| `GET` | `/health` | Liveness check and index size |

## Project layout

```text
src/rag/
  config.py            every tunable setting (env vars prefixed RAG_)
  models.py            Document → Chunk → RetrievedChunk → Answer
  ingest/              loaders (md, rst, txt, pdf) and the chunker
  embeddings.py        fastembed (ONNX) + an offline hashing embedder
  vectorstore.py       Qdrant wrapper (embedded or server)
  retrieval/           bm25.py, fusion.py (RRF), rerank.py, retriever.py
  generation/          prompts.py, llm.py (Claude + fake), citations.py
  pipeline.py          retrieve → prompt → generate → cite
  api.py, static/      FastAPI + streaming web UI
  cli.py               rag ingest | retrieve | ask | serve | eval
  eval/                golden dataset, metrics, LLM judge, runner
tests/                 42 tests, no network required
data/corpus/           22 PEPs (public domain)
data/eval/             golden question set
```

## Use your own documents

Put `.md`, `.rst`, `.txt` or `.pdf` files in a folder, set `RAG_CORPUS_DIR=path/to/folder` and run `make index`.
To evaluate on them, write a `questions.jsonl` in the same format as `data/eval/questions.jsonl`.

## Learning resources

This repo is also a learning project. [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md) walks through it module by module,
with experiments, exercises and interview questions. The git history is meant to be read in order too.

## License

Code: MIT. Corpus: the PEPs are placed in the public domain (some also under CC0-1.0) by their authors.
