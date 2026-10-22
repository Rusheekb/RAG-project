"""Command-line interface.

rag ingest                      build the index from data/corpus
rag retrieve "question"         show retrieved chunks (no API key needed)
rag ask "question"              full RAG answer, streamed
rag serve                       start the API + web UI
rag eval                        retrieval eval (add --generation for end-to-end)
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from rag.config import RetrievalMode, get_settings

app = typer.Typer(help="A production-style RAG system.", no_args_is_help=True)
console = Console()


@app.command()
def ingest() -> None:
    """Load, chunk, embed and index every document in the corpus directory."""
    from rag.embeddings import make_embedder
    from rag.indexing import build_index
    from rag.vectorstore import QdrantVectorStore, make_client

    settings = get_settings()
    start = time.perf_counter()
    with console.status(f"Loading embedding model {settings.embedding_model}..."):
        embedder = make_embedder(settings.embedding_model)
    store = QdrantVectorStore(
        make_client(settings.qdrant_url, settings.qdrant_path), settings.collection_name
    )
    with console.status("Chunking and embedding documents..."):
        stats = build_index(settings, embedder, store)
    console.print(
        f"[green]Indexed {stats.chunks} chunks from {stats.documents} documents[/green] "
        f"(avg {stats.avg_chunk_chars:.0f} chars/chunk) in {time.perf_counter() - start:.1f}s"
    )


@app.command()
def retrieve(
    question: str,
    mode: RetrievalMode = typer.Option(None, help="dense | sparse | hybrid"),
    k: int = typer.Option(None, help="number of chunks to return"),
    rerank: bool = typer.Option(None, "--rerank/--no-rerank"),
) -> None:
    """Show which chunks would be sent to the LLM. Great for debugging retrieval."""
    from rag.generation.llm import FakeLLM
    from rag.pipeline import RAGPipeline

    pipeline = RAGPipeline.from_settings(get_settings(), llm=FakeLLM())
    results = pipeline.retrieve(question, top_k=k, mode=mode, rerank=rerank)

    table = Table(title=f"Top {len(results)} chunks", show_lines=True)
    table.add_column("#", justify="right")
    table.add_column("score", justify="right")
    table.add_column("source")
    table.add_column("text")
    for i, r in enumerate(results, start=1):
        source = f"{r.chunk.title}\n[dim]{r.chunk.section}[/dim]"
        table.add_row(str(i), f"{r.score:.3f}", source, r.chunk.text[:400])
    console.print(table)
    console.print(f"[dim]timings: {pipeline.retriever.last_timings_ms}[/dim]")


@app.command()
def ask(question: str) -> None:
    """Answer a question with citations, streaming the answer to the terminal."""
    from rag.pipeline import RAGPipeline

    pipeline = RAGPipeline.from_settings(get_settings())
    for event in pipeline.stream(question):
        if event["type"] == "token":
            console.print(event["text"], end="", markup=False, highlight=False)
        elif event["type"] == "done":
            answer = event["answer"]
            console.print("\n")
            for c in answer["citations"]:
                console.print(f"[cyan][{c['number']}][/cyan] {c['title']} — {c['section']}")
            t = answer["timings_ms"]
            console.print(
                f"[dim]retrieval {t.get('retrieval')} ms · rerank {t.get('rerank', '-')} ms · "
                f"first token {t.get('time_to_first_token')} ms · total {t.get('total')} ms · "
                f"tokens {answer['usage']}[/dim]"
            )


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Start the HTTP API and web UI."""
    import uvicorn

    uvicorn.run("rag.api:app", host=host, port=port, reload=reload)


@app.command("eval")
def evaluate(
    dataset: Path = typer.Option(Path("data/eval/questions.jsonl")),
    generation: bool = typer.Option(
        False, "--generation", help="Also run the end-to-end eval (calls Claude, costs tokens)."
    ),
    out_dir: Path = typer.Option(Path("data/eval/results")),
) -> None:
    """Evaluate retrieval strategies, and optionally end-to-end answer quality."""
    from rag.eval.dataset import load_dataset
    from rag.eval.runner import (
        generation_table,
        retrieval_table,
        run_generation_eval,
        run_retrieval_eval,
        to_dict,
    )
    from rag.generation.llm import FakeLLM
    from rag.pipeline import RAGPipeline

    settings = get_settings()
    examples = load_dataset(dataset)
    report: dict = {"settings": json.loads(settings.model_dump_json()), "dataset": str(dataset)}

    pipeline = RAGPipeline.from_settings(settings, llm=None if generation else FakeLLM())
    with console.status("Running retrieval eval..."):
        retrieval = run_retrieval_eval(pipeline.retriever, examples, k=settings.top_k)
    report["retrieval"] = [to_dict(r) for r in retrieval]
    markdown = "## Retrieval\n\n" + retrieval_table(retrieval)

    if generation:
        from rag.eval.judge import ClaudeJudge

        with console.status(f"Generating and judging {len(examples)} answers..."):
            per_example, summary = run_generation_eval(
                pipeline, examples, ClaudeJudge(settings.judge_model)
            )
        report["generation"] = {
            "summary": to_dict(summary),
            "examples": [to_dict(r) for r in per_example],
        }
        markdown += "\n\n## End-to-end\n\n" + generation_table(summary)

    console.print(Markdown(markdown))
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out_dir / f"eval-{stamp}.json").write_text(json.dumps(report, indent=2))
    (out_dir / f"eval-{stamp}.md").write_text(markdown + "\n")
    console.print(f"[dim]Saved results to {out_dir}/eval-{stamp}.(json|md)[/dim]")


if __name__ == "__main__":
    app()
