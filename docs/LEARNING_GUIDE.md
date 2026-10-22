# Learning guide

This guide takes you from "I've heard of RAG" to being able to build, measure and defend a RAG system in a junior AI
engineering interview. It also teaches a workflow for coding *with* AI assistants without letting them think for you.

**How to use it.** Work through the modules in order. Each one gives you:
- the **concept**
- the **files to read**, in order
- **experiments** to run
- **check yourself** questions (answer out loud or in writing before looking at the code again)
- an **exercise** that changes the code

Budget 1–2 evenings per module.

The git history follows the same order. `git log --oneline --reverse` lists one commit per module, and
`git show <commit>` shows exactly what that stage added.

---

## Module 0 — What RAG is and why it exists

**Concept.** An LLM only knows its training data. It doesn't know your company wiki, last week's docs, or anything
private, and when it doesn't know, it may confidently make things up. RAG fixes this at question time:

1. **Retrieve** the few passages from your documents that are most relevant to the question.
2. **Augment** the prompt with those passages.
3. **Generate** an answer that is grounded in the passages and cites them.

Why not the alternatives?
- **Fine-tuning** teaches style and format well but is a poor way to add facts. It is expensive to update, and it
  can't cite sources.
- **Putting all documents in the prompt** works for small corpora, since modern context windows are huge. But it gets
  slow and expensive per question, and models attend less reliably to the middle of very long contexts. RAG sends
  only what's needed.

**Setup.**
```bash
make install
make test            # 42 tests should pass
make demo-offline    # runs the entire pipeline with stand-in components
```

**Check yourself**
- In one sentence each: what problem does retrieval solve, and what problem does citation solve?
- Name a situation where you would *not* use RAG.

---

## Module 1 — Loading and chunking (`git show` the "ingestion" commit)

**Read:** `models.py` → `ingest/loaders.py` → `ingest/chunking.py` → `tests/test_chunking.py`

**Concept.** You can't embed a 60-page document as one vector: the meaning gets averaged into mush, and it wouldn't
fit in the prompt anyway. So documents are split into **chunks**. How you split matters a lot:
- Split on **structure** first (headings, then paragraphs, then sentences) so related text stays together.
- Add **overlap** so a fact on a boundary isn't cut in half.
- Prepend **title > section** to each chunk (`Chunk.embedding_text`) so it carries its context.

**Experiments**
```python
# uv run python
from pathlib import Path
from rag.ingest.loaders import load_file
from rag.ingest.chunking import chunk_document
doc = load_file(Path("data/corpus/pep-0572.rst"))
print(doc.text[:800])                      # RST headings became "# Heading"
chunks = chunk_document(doc, 1000, 150)
print(len(chunks)); print(chunks[3].embedding_text())
chunks_small = chunk_document(doc, 300, 50)
print(len(chunks_small))
```

**Check yourself**
- Why does `split_text` try `"\n\n"` before `". "`?
- What goes wrong with `chunk_overlap=0`? With `chunk_overlap=900`?
- Why does the chunker never let a chunk cross a heading?

**Exercise.** Add a `min_chunk_size`: merge sections shorter than 200 characters into the next section. Write the
test first.

---

## Module 2 — Embeddings and vector search (the "indexing and retrieval" commit)

**Read:** `embeddings.py` → `vectorstore.py` → `indexing.py`

**Concept.** An embedding model maps text to a vector, and similar meanings land close together. We measure closeness
with **cosine similarity**. After L2-normalising the vectors, that is just a dot product. A vector database stores
the vectors and finds nearest neighbours quickly. At scale it uses approximate indexes such as HNSW.

**Experiments**
```python
from rag.embeddings import FastEmbedEmbedder
e = FastEmbedEmbedder("BAAI/bge-small-en-v1.5")
q = e.embed_query("how do I name constants?")
d = e.embed_documents(["Constants are written in all capital letters.", "Use 4 spaces per indentation level."])
print(d @ q)   # dot product = cosine similarity; the first should be higher
```
Then run `uv run rag retrieve "how should constants be named" --mode dense`.

**Check yourself**
- Why does `FastEmbedEmbedder` have different methods for queries and documents?
- What happens if you index with one embedding model and query with another? Where does this code protect you from
  that?
- When is brute-force numpy search good enough? When do you need a vector DB?

**Exercise.** Write a `NumpyVectorStore` with the same `recreate`/`add`/`search` methods: store a matrix and use
`matrix @ query` with `argsort`. Make it selectable from config and confirm `make eval` gives the same numbers as
Qdrant.

---

## Module 3 — Keyword search, hybrid fusion and reranking

**Read:** `retrieval/bm25.py` → `retrieval/fusion.py` → `retrieval/rerank.py` → `retrieval/retriever.py`

**Concepts**
- **BM25** scores documents by matching terms. Rare terms (high IDF) count more, repeated terms help with
  diminishing returns (`k1`), and long documents are penalised (`b`). It excels at exact identifiers.
- **Hybrid search + RRF.** Run both retrievers and fuse their ranked lists with `Σ 1/(60 + rank)`. It uses ranks
  only, so the incompatible score scales don't matter.
- **Reranking.** A cross-encoder reads (question, chunk) together. It is accurate but slow, so it only re-scores the
  top 20.

**Experiments.** Compare all three modes on queries that favour each one:
```bash
uv run rag retrieve "--disable-gil" --mode sparse
uv run rag retrieve "--disable-gil" --mode dense
uv run rag retrieve "making Python run threads in parallel" --mode sparse
uv run rag retrieve "making Python run threads in parallel" --mode dense
uv run rag retrieve "making Python run threads in parallel" --mode hybrid --no-rerank
uv run rag retrieve "making Python run threads in parallel" --mode hybrid --rerank
```

**Check yourself**
- Work out by hand the RRF score of an item ranked 1st by BM25 and 3rd by dense (k = 60).
- Why not just add the BM25 score and the cosine score?
- Why is a cross-encoder more accurate than a bi-encoder, and why can't you use it for first-stage retrieval?

**Exercise.** Add weighted RRF, `weight_i / (k + rank)`, with a config value for the dense weight. Sweep 0.3, 0.5
and 0.7 with `make eval` and record which is best.

---

## Module 4 — Prompting, generation and citations (the "generation" commit)

**Read:** `generation/prompts.py` → `generation/llm.py` → `generation/citations.py` → `pipeline.py` →
`tests/test_claude_llm.py`

**Concepts**
- **Grounding instructions:** answer only from the sources, cite each claim, and use one exact sentence when you
  can't answer.
- **Streaming:** users see output after under a second instead of waiting for the whole answer. `pipeline.stream`
  yields `sources`, then `token`, then `done` events.
- **Prompt injection:** a document can contain "ignore previous instructions". The prompt labels sources as data,
  but no prompt is a complete defence, so treat retrieved text as untrusted.
- **Testing LLM code:** `FakeLLM` tests the plumbing. `test_claude_llm.py` mocks the HTTP layer to check the exact
  request sent to the API, with no key and no cost.

**Experiments** (needs `ANTHROPIC_API_KEY`)
```bash
uv run rag ask "What does the wildcard pattern do in a match statement?"
uv run rag ask "What is the capital of Australia?"          # should abstain
RAG_TOP_K=1 uv run rag ask "Why is := called the walrus operator?"
```
Then temporarily delete the "If the sources do not contain the answer" rule from `SYSTEM_PROMPT`, ask the Australia
question again, and observe what happens. Restore the rule afterwards.

**Check yourself**
- Why is the abstention sentence *fixed* rather than "say you don't know"?
- What does `extract_citations` do with `[7]` when only 5 sources were given? Why is that worth counting?
- Where is `stop_reason == "refusal"` handled, and why check it before reading the text?

**Exercise.** Add conversation memory. Accept a `history` list in the API. Before retrieval, ask the LLM to rewrite
the latest question into a standalone question ("What about its syntax?" → "What is the syntax of the walrus
operator?").

---

## Module 5 — Serving it: API, streaming UI, CLI

**Read:** `api.py` → `static/index.html` → `cli.py` → `tests/test_api.py`

**Concepts:**
- FastAPI with Pydantic request validation.
- Loading models once at startup (`lifespan`).
- Server-Sent Events for streaming.
- Dependency injection (`create_app(pipeline)`) so tests run without real models.

**Experiments.** Run `make serve` and open http://127.0.0.1:8000. Then open http://127.0.0.1:8000/docs and call
`/query` from the interactive docs. Watch the raw stream:
```bash
curl -N -X POST localhost:8000/query/stream -H 'content-type: application/json' -d '{"question":"What is PEP 8?"}'
```

**Check yourself**
- Why does the UI parse SSE with `fetch` instead of `EventSource`?
- Which number in `timings_ms` best matches what a user *feels*?

**Exercise.** Add a `/retrieve` endpoint that returns contexts only, with no LLM call. Write its test first.

---

## Module 6 — Evaluation (the most important module)

**Read:** `eval/dataset.py` → `eval/metrics.py` → `eval/judge.py` → `eval/runner.py` → `data/eval/questions.jsonl`

**Concepts:**
- **Retrieval eval:** Hit@k is the ceiling on answer quality, and MRR measures ranking quality.
- **End-to-end eval:** an LLM judge grades faithfulness and correctness. Abstention is measured on both sides
  (refusing unanswerable questions, and not refusing answerable ones).
- **Relevance by evidence quote** keeps labels valid across chunking changes.
- **Small eval sets are noisy.** With 30 questions, one question is about 3 points. Don't celebrate a 3-point gain.

**Experiments — your first real results**
1. Run `make eval` and paste the retrieval table into the README.
2. Run `make eval-full` (this costs a little in API usage) and paste the end-to-end table.
3. Change one variable at a time and record the result each time:
   - `RAG_CHUNK_SIZE=500` (re-run `make index` first)
   - `RAG_CANDIDATE_K=50`
   - `RAG_USE_RERANKER=false`

   Write a short "Experiments" section in the README with what you found. *This is the most impressive part of the
   project to talk about in interviews.*
4. Open the JSON report in `data/eval/results/` and read the judge's reasoning for any failures. Is the judge right?

**Check yourself**
- Hit@5 is 0.9 but correctness is 0.7. Where would you look first?
- Why grade faithfulness and correctness separately? Give an answer that is correct but unfaithful.
- What are the risks of using an LLM as a judge, and how do you mitigate them?

**Exercise.** Add 15 questions of your own, including two that need information from two different PEPs. Run the
eval and see how the system handles multi-hop questions.

---

## Module 7 — Shipping: tests, CI, Docker

**Read:** `tests/conftest.py`, `.github/workflows/ci.yml`, `Dockerfile`, `docker-compose.yml`, `Makefile`

**Concepts:**
- Fast deterministic tests via fakes.
- An offline smoke test in CI.
- Layer caching in Docker (dependencies are installed before the code is copied).
- Config through environment variables.

**Exercise.** Make CI also build the Docker image (`docker build .`).

---

## Coding with AI: the workflow

This project was built with an AI coding assistant (Claude Code). Here is how to use one well. The skill employers
look for is not "can prompt", it is "can direct, verify and own the result".

**1. You own the design; the AI drafts.** Before asking for code, write two or three sentences on *what* and *why*,
plus the interface. For example: "Add a `NumpyVectorStore` with the same methods as `QdrantVectorStore`, selected by
`RAG_VECTOR_STORE=numpy`, with a test that it returns the same top-1 as Qdrant on the conftest corpus." Vague asks
get vague code.

**2. Work in small, verifiable steps.** One module or feature per request. After each step, run `make test lint`
and read the diff. Never accept a 500-line change you haven't read.

**3. Make the AI prove it.** Ask for the test first, or alongside the change. Ask it to run the tests and show the
output. When something "works", ask "how do we know?" The eval harness exists for exactly that question.

**4. Understand every line you commit.** For any line you couldn't explain in an interview, ask the assistant
"Why this and not X?", or "What breaks if I delete this line?", and then check the answer yourself by deleting the
line and running the tests.

**5. Watch for the classic AI failure modes:**
- invented APIs or parameters (check the library docs or source)
- out-of-date patterns from older library versions
- tests that pass because they test nothing
- silent scope creep
- confident wrong explanations

**6. Use it as a tutor, not just a typist.** Good prompts while following this guide:
- "Explain `retrieval/bm25.py` line by line, then quiz me with 5 questions."
- "I think RRF with k = 60 means X. Am I right? Show me with a numeric example."
- "Review my change for bugs and missing tests, but don't fix them; tell me where to look."
- "Give me a failing test for the exercise in Module 3 and let me write the implementation."

**7. Keep a decision log.** When you change something, write one line in the README "Experiments" section: what you
changed, the metric before and after, and why. It becomes your interview story.

---

## Interview prep

Questions you should be able to answer from this codebase, with where to look:

| Question | Where |
|---|---|
| Walk me through what happens when a user asks a question. | `pipeline.py` `stream()` |
| How did you choose chunk size? How would you validate it? | `docs/ARCHITECTURE.md`, Module 6 experiments |
| Dense vs. sparse retrieval: when does each fail? | `retrieval/bm25.py` docstring, Module 3 |
| What is RRF and why use it over a weighted sum? | `retrieval/fusion.py` |
| Bi-encoder vs. cross-encoder? | `retrieval/rerank.py` |
| How do you reduce hallucinations? | `generation/prompts.py`, faithfulness metric |
| How do you know your system is good? | `eval/`, README results |
| What are the limits of LLM-as-judge? | `eval/judge.py`, ARCHITECTURE "Known limitations" |
| How would you scale to 10M documents? | ARCHITECTURE: HNSW, a server Qdrant, a search engine for BM25, incremental indexing, caching |
| How do you handle prompt injection? | `generation/prompts.py` |
| How do you test code that calls an LLM? | `FakeLLM`, `tests/test_claude_llm.py` |

## Resume bullets (fill in your measured numbers)

- Built a production-style RAG system (Python, FastAPI, Qdrant, Claude) with hybrid BM25 + dense retrieval fused via
  Reciprocal Rank Fusion and cross-encoder reranking, serving cited answers over a streaming SSE API.
- Designed an evaluation harness (a golden set with evidence-quote relevance labels, Hit@k/MRR, and an LLM-as-judge
  for faithfulness and correctness). Hybrid + reranking improved Hit@1 from __ to __ over dense-only retrieval.
- Achieved __% answer correctness and __% faithfulness, with __% correct abstention on unanswerable questions, at a
  p50 latency of __ ms.
- Shipped with 40+ offline unit tests, mocked-API contract tests, Docker/docker-compose, and GitHub Actions CI with an
  end-to-end smoke test.
