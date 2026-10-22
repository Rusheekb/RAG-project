# Architecture and design decisions

This document explains *why* the system is built the way it is. Every decision below is a reasonable answer to the
interview question "why did you do X instead of Y?"

## The two halves of a RAG system

1. **Offline indexing** (`rag ingest`, see `indexing.py`) runs once per corpus change:
   load → chunk → embed → store.
2. **Online querying** (`pipeline.py`) runs per question:
   retrieve → rerank → build prompt → generate → extract citations.

Keep them separate. Indexing is slow, batchy and can fail and be retried. Querying must be fast and must never
re-embed the corpus.

## Loading: normalise early

The loaders turn every format (Markdown, reStructuredText, text, PDF) into plain text with Markdown-style headings.
PEP preamble metadata (author, status, Python version) goes into a summary line at the top of the document so those
facts can be retrieved too. The `Copyright` section is identical in every PEP, so it is dropped as noise.

*Trade-off:* PDFs lose their structure (`pypdf` gives plain text per page). Layout-aware parsers exist, but they are
heavy dependencies.

## Chunking: structure-aware recursive splitting

`ingest/chunking.py` works in three steps:

1. Split the document at headings and keep the heading path (`Specification > Exceptional cases`).
2. Inside each section, split recursively: paragraphs first, then lines, then sentences, then words.
3. Pack the pieces into chunks of up to 1,000 characters, with a 150-character overlap between neighbouring chunks.

Why:
- **Never cross a section boundary.** A chunk that mixes the end of "Rationale" with the start of "Rejected Ideas" is
  hard to retrieve for either topic.
- **Contextual chunk headers.** `Chunk.embedding_text()` prepends `title > section` before embedding and keyword
  indexing. A chunk whose text only says "this operator…" can then still match "walrus operator PEP 572".
- **Overlap** keeps a fact that straddles a boundary retrievable from at least one chunk.
- **Size.** About 1,000 characters (roughly 250 tokens) is a common sweet spot. Smaller chunks give more precise
  retrieval but less context per chunk. Larger chunks dilute the embedding. *Measure it:* change `RAG_CHUNK_SIZE`,
  re-index, and re-run `make eval`.

## Embeddings: small, local, strong

`BAAI/bge-small-en-v1.5` through `fastembed` (ONNX runtime):
- It runs on CPU in milliseconds with no PyTorch install (the Docker image stays small).
- It is a 384-dimensional model that does well on the MTEB retrieval benchmark for its size.
- It is asymmetric: queries get an instruction prefix and documents don't. That is why `Embedder` has separate
  `embed_query` and `embed_documents` methods.

*Alternative:* a hosted embedding API (Voyage, OpenAI and others) gives better quality with zero ops, but costs money
per token, adds a network hop, and sends your data to a third party.

Vectors are L2-normalised, so cosine similarity equals the dot product.

`indexing.py` writes a **manifest** that records which embedding model built the index. If you query with a
different model, the system fails loudly. Otherwise the query and document vectors would live in different spaces
and retrieval would silently return garbage.

## Vector store: Qdrant, embedded by default

`QdrantClient(path=...)` runs in-process with no server, and the same code talks to a Qdrant server when
`RAG_QDRANT_URL` is set (docker-compose). At about 1,100 chunks, brute-force numpy would also be fine. Qdrant is here
for what you need at scale:
- HNSW approximate nearest-neighbour search
- payload filtering
- persistence
- running as a separate service

## Hybrid retrieval: BM25 + dense, fused with RRF

Dense retrieval matches meaning ("how should I name constants?" finds "written in all capital letters"). It is weak
on exact tokens: `__aenter__`, `--disable-gil`, "PEP 604". BM25 is the opposite. Their failures barely overlap, so
combining them helps.

**Why Reciprocal Rank Fusion?** BM25 scores (0–30+) and cosine similarities (−1 to 1) are not comparable, so a
weighted sum needs per-corpus normalisation and tuning. RRF uses only ranks, `Σ 1/(k + rank)`, so it needs no tuning.
It is also the default hybrid method in most vector databases.

BM25 is implemented from scratch in about 50 lines (`retrieval/bm25.py`) so every term in the formula is visible. It
rebuilds in memory at startup in well under a second. For millions of documents you would use a search engine
(Elasticsearch/OpenSearch) or Qdrant's sparse vectors instead.

## Reranking: two-stage retrieval

Bi-encoders (embeddings) score the query and the chunk *independently*. That makes them fast, because chunk vectors
are precomputed, but less accurate. A cross-encoder reads `(query, chunk)` *together* and scores relevance directly.
It is far more accurate and far too slow to run over the whole corpus.

Recipe: retrieve 20 candidates cheaply, rerank them with `ms-marco-MiniLM-L-6-v2`, and keep the top 5. The latency
cost shows up as `timings_ms.rerank`. Whether it pays off is a question for `make eval`.

## Generation: grounded prompt, cited answers

`generation/prompts.py`:
- Sources go inside `<source id="n" title=… section=…>` XML tags. Claude follows XML structure well, and numeric ids
  make citations checkable.
- **Answer only from the sources; cite every claim.** `citations.py` maps `[n]` back to chunks. Out-of-range numbers
  are hallucinated citations, so they are counted in the eval.
- **A fixed abstention sentence** (`NO_ANSWER`) makes "I don't know" machine-detectable. The eval can then measure
  both correct refusals (unanswerable questions) and false refusals (answerable ones).
- **Prompt-injection hygiene.** Retrieved text is labelled as reference material, never instructions. Treat every
  document as untrusted input.

`generation/llm.py`:
- **Always stream.** Time-to-first-token is what users perceive, and streaming avoids HTTP timeouts on long outputs.
- **Adaptive thinking with low effort.** Grounded Q&A over five chunks is not a hard reasoning task. Effort is the
  main quality-vs-latency/cost knob (`RAG_LLM_EFFORT`).
- **Refusal handling.** The code checks `stop_reason == "refusal"` before trusting the output, and opts into
  server-side fallbacks.
- **`LLM` is a Protocol.** `FakeLLM` drives tests, CI and the offline demo.

## Evaluation: measure, don't guess

`eval/` is what separates an engineering project from a demo.

**Golden set.** `data/eval/questions.jsonl` has 30 answerable questions and 4 unanswerable ones.
- Questions are paraphrased so they don't copy the source wording. That way dense retrieval actually has to
  understand them.
- **Relevance is defined by a verbatim evidence quote, not by chunk id.** A chunk is relevant if it comes from the
  expected document and contains the quote. The labels survive re-chunking, so you can compare chunk sizes on the
  same dataset.
- A test (`test_golden_dataset_evidence_exists_in_corpus`) fails if a quote ever stops matching.

**Retrieval metrics** (free, deterministic, fast to iterate on):
- **Hit@k** answers "did the evidence reach the prompt?" It is the ceiling on answer quality.
- **MRR** rewards ranking the evidence first.
- **Doc Hit@k** separates "found the right PEP but the wrong passage" from "lost completely".

**End-to-end metrics** come from an LLM judge (`eval/judge.py`):
- **Binary** faithful and correct verdicts. Binary verdicts are more reliable than 1–10 scales.
- **Reasoning before the verdict.**
- **Structured outputs** parse straight into a Pydantic model.
- Faithfulness (no hallucination) and correctness (matches the reference) fail independently, so they are reported
  separately. For example, a correct answer can come from the model's memory rather than the sources.

**Known limitations of this eval:**
- 34 questions gives wide confidence intervals. One question is about 3 percentage points.
- The judge is an LLM. Spot-check its reasoning, which is saved in the JSON report.
- Single-evidence questions don't test multi-hop reasoning.

## Observability

Every answer carries `timings_ms` and `usage`:
- `timings_ms`: retrieval, rerank, generation, time_to_first_token, total
- `usage`: input and output tokens

That is enough to spot regressions and estimate cost per query without extra tooling. In production you would export
these as OpenTelemetry spans or metrics.

## What I would add next

- **Query rewriting / HyDE** for vague or conversational questions, and multi-turn chat with question condensation.
- **Metadata filters** (for example, only PEPs with `Status: Final`) using Qdrant payload filters.
- **Semantic caching** of answers for repeated questions.
- **Prompt caching** for long shared prefixes (this system prompt is too short to benefit today).
- **Incremental indexing**: hash documents and re-embed only the ones that changed.
- **A larger, partly synthetic eval set**, generated by an LLM from chunks and then human-reviewed.
- **Async API + concurrency limits**, rate limiting and auth.
