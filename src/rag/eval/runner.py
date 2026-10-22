"""Run evaluations and produce report tables.

Two independent evaluations:

1. Retrieval eval (free, no API key): run every retrieval configuration over the
   golden set and compute Hit@k / MRR / latency. This is how you *prove* that
   hybrid search or reranking helps instead of assuming it.
2. End-to-end eval (calls Claude): generate answers, then grade them with an
   LLM judge for faithfulness and correctness, and check abstention behaviour on
   unanswerable questions.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Protocol

from rag.config import RetrievalMode
from rag.eval.dataset import EvalExample, is_relevant
from rag.eval.metrics import hit_at_k, mrr, percentile
from rag.generation.prompts import NO_ANSWER
from rag.models import RetrievedChunk
from rag.pipeline import RAGPipeline
from rag.retrieval.retriever import Retriever

# --------------------------------------------------------------------------- retrieval


@dataclass
class RetrievalResult:
    config: str
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float
    doc_hit_at_5: float  # right document, even if not the exact passage
    p50_ms: float
    p95_ms: float


RETRIEVAL_CONFIGS: list[tuple[RetrievalMode, bool]] = [
    ("sparse", False),
    ("dense", False),
    ("hybrid", False),
    ("dense", True),
    ("hybrid", True),
]


def run_retrieval_eval(
    retriever: Retriever,
    dataset: list[EvalExample],
    configs: list[tuple[RetrievalMode, bool]] = RETRIEVAL_CONFIGS,
    k: int = 5,
) -> list[RetrievalResult]:
    examples = [ex for ex in dataset if ex.answerable]
    results = []
    for mode, rerank in configs:
        if rerank and retriever.reranker is None:
            continue
        relevance, doc_hits, latencies = [], [], []
        for ex in examples:
            start = time.perf_counter()
            retrieved = retriever.retrieve(ex.question, top_k=k, mode=mode, rerank=rerank)
            latencies.append((time.perf_counter() - start) * 1000)
            relevance.append([is_relevant(r.chunk, ex) for r in retrieved])
            doc_hits.append([r.chunk.doc_id == ex.expected_doc for r in retrieved])
        results.append(
            RetrievalResult(
                config=f"{mode}{' + rerank' if rerank else ''}",
                hit_at_1=hit_at_k(relevance, 1),
                hit_at_3=hit_at_k(relevance, 3),
                hit_at_5=hit_at_k(relevance, 5),
                mrr=mrr(relevance),
                doc_hit_at_5=hit_at_k(doc_hits, 5),
                p50_ms=percentile(latencies, 50),
                p95_ms=percentile(latencies, 95),
            )
        )
    return results


def retrieval_table(results: list[RetrievalResult]) -> str:
    lines = [
        "| Retrieval config | Hit@1 | Hit@3 | Hit@5 | MRR | Doc Hit@5 | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.config} | {r.hit_at_1:.2f} | {r.hit_at_3:.2f} | {r.hit_at_5:.2f} | "
            f"{r.mrr:.3f} | {r.doc_hit_at_5:.2f} | {r.p50_ms:.0f} | {r.p95_ms:.0f} |"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- end to end


class Judge(Protocol):
    def grade(self, question: str, reference: str, answer: str, contexts: list[RetrievedChunk]): ...


@dataclass
class ExampleResult:
    id: str
    question: str
    answerable: bool
    answer: str
    abstained: bool
    cited: bool  # cites at least one valid source
    invalid_citations: int  # [n] markers pointing at sources that don't exist
    faithful: bool | None = None
    correct: bool | None = None
    judge_reasoning: str = ""
    latency_ms: float = 0.0
    tokens: dict[str, int] = field(default_factory=dict)


@dataclass
class GenerationSummary:
    n_answerable: int
    n_unanswerable: int
    correctness: float  # share of answerable questions answered correctly
    faithfulness: float  # share of answers fully supported by sources
    citation_rate: float  # share of non-abstaining answers with >=1 valid citation
    false_abstention_rate: float  # answerable questions the system refused
    abstention_accuracy: float  # unanswerable questions correctly refused
    invalid_citations: int
    p50_latency_ms: float
    p95_latency_ms: float
    avg_input_tokens: float
    avg_output_tokens: float


def run_generation_eval(
    pipeline: RAGPipeline, dataset: list[EvalExample], judge: Judge
) -> tuple[list[ExampleResult], GenerationSummary]:
    from rag.generation.citations import cited_numbers

    results = []
    for ex in dataset:
        answer = pipeline.ask(ex.question)
        numbers = cited_numbers(answer.answer)
        result = ExampleResult(
            id=ex.id,
            question=ex.question,
            answerable=ex.answerable,
            answer=answer.answer,
            abstained=NO_ANSWER.lower().rstrip(".") in answer.answer.lower(),
            cited=bool(answer.citations),
            invalid_citations=sum(1 for n in numbers if not 1 <= n <= len(answer.contexts)),
            latency_ms=answer.timings_ms.get("total", 0.0),
            tokens=answer.usage,
        )
        if ex.answerable and not result.abstained:
            verdict = judge.grade(
                ex.question, ex.reference_answer or "", answer.answer, answer.contexts
            )
            result.faithful, result.correct = verdict.faithful, verdict.correct
            result.judge_reasoning = verdict.reasoning
        elif ex.answerable:  # declined a question it should have answered
            result.faithful, result.correct = True, False
        results.append(result)

    return results, summarize(results)


def summarize(results: list[ExampleResult]) -> GenerationSummary:
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    attempted = [r for r in results if not r.abstained]
    graded = [r for r in answerable if r.faithful is not None]
    latencies = [r.latency_ms for r in results]

    def share(items: list, predicate) -> float:
        return round(sum(1 for i in items if predicate(i)) / len(items), 3) if items else 0.0

    return GenerationSummary(
        n_answerable=len(answerable),
        n_unanswerable=len(unanswerable),
        correctness=share(answerable, lambda r: r.correct),
        faithfulness=share(graded, lambda r: r.faithful),
        citation_rate=share(attempted, lambda r: r.cited),
        false_abstention_rate=share(answerable, lambda r: r.abstained),
        abstention_accuracy=share(unanswerable, lambda r: r.abstained),
        invalid_citations=sum(r.invalid_citations for r in results),
        p50_latency_ms=round(percentile(latencies, 50), 1),
        p95_latency_ms=round(percentile(latencies, 95), 1),
        avg_input_tokens=_avg([r.tokens.get("input_tokens", 0) for r in results]),
        avg_output_tokens=_avg([r.tokens.get("output_tokens", 0) for r in results]),
    )


def generation_table(summary: GenerationSummary) -> str:
    rows = [
        ("Correctness (LLM judge vs. reference)", f"{summary.correctness:.0%}"),
        ("Faithfulness (claims supported by sources)", f"{summary.faithfulness:.0%}"),
        ("Citation rate", f"{summary.citation_rate:.0%}"),
        ("Abstention accuracy (unanswerable questions)", f"{summary.abstention_accuracy:.0%}"),
        ("False abstention rate", f"{summary.false_abstention_rate:.0%}"),
        ("Invalid citations", str(summary.invalid_citations)),
        ("Latency p50 / p95", f"{summary.p50_latency_ms:.0f} / {summary.p95_latency_ms:.0f} ms"),
        (
            "Avg tokens in / out",
            f"{summary.avg_input_tokens:.0f} / {summary.avg_output_tokens:.0f}",
        ),
    ]
    lines = ["| Metric | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)


def to_dict(obj) -> dict:
    return asdict(obj)


def _avg(values: list[int]) -> float:
    return round(sum(values) / len(values), 1) if values else 0.0
