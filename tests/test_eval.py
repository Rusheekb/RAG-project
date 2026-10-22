from pathlib import Path

import pytest

from rag.eval.dataset import EvalExample, is_relevant, load_dataset
from rag.eval.judge import Verdict
from rag.eval.metrics import hit_at_k, mrr, percentile
from rag.eval.runner import run_generation_eval, run_retrieval_eval
from rag.generation.llm import FakeLLM
from rag.generation.prompts import NO_ANSWER
from rag.ingest.chunking import chunk_documents
from rag.ingest.loaders import load_directory
from rag.pipeline import RAGPipeline

WALRUS = EvalExample(
    id="w",
    question="what is the walrus operator",
    answerable=True,
    expected_doc="walrus",
    evidence="known as the walrus operator",
    reference_answer=":=",
)
UNANSWERABLE = EvalExample(id="u", question="capital of Australia", answerable=False)


def test_hit_at_k_and_mrr():
    ranked = [[False, True, False], [True, False, False], [False, False, False]]
    assert hit_at_k(ranked, 1) == pytest.approx(1 / 3)
    assert hit_at_k(ranked, 2) == pytest.approx(2 / 3)
    assert mrr(ranked) == pytest.approx((1 / 2 + 1) / 3)


def test_percentile():
    assert percentile(list(range(1, 101)), 50) == pytest.approx(50.5)
    assert percentile([], 95) == 0.0


def test_relevance_requires_doc_and_evidence(chunks):
    walrus_chunk = next(c for c in chunks if "walrus operator" in c.text)
    assert is_relevant(walrus_chunk, WALRUS)
    assert not is_relevant(walrus_chunk, UNANSWERABLE)


def test_run_retrieval_eval(retriever):
    results = run_retrieval_eval(retriever, [WALRUS, UNANSWERABLE], k=3)
    assert [r.config for r in results] == ["sparse", "dense", "hybrid"]  # no reranker
    assert results[0].hit_at_1 == 1.0


class AlwaysPassJudge:
    def grade(self, question, reference, answer, contexts):
        return Verdict(reasoning="ok", faithful=True, correct=True)


def test_run_generation_eval(retriever):
    class AbstainOnAustralia(FakeLLM):
        def stream(self, system, user):
            self.reply = NO_ANSWER if "Australia" in user else None
            return super().stream(system, user)

    pipeline = RAGPipeline(retriever, AbstainOnAustralia(), top_k=2, rerank=False)
    results, summary = run_generation_eval(pipeline, [WALRUS, UNANSWERABLE], AlwaysPassJudge())
    assert [r.abstained for r in results] == [False, True]
    assert summary.correctness == 1.0
    assert summary.abstention_accuracy == 1.0
    assert summary.citation_rate == 1.0


def test_golden_dataset_evidence_exists_in_corpus():
    """Guards against dataset rot: every evidence quote must exist in some chunk."""
    root = Path(__file__).resolve().parents[1]
    chunks = chunk_documents(load_directory(root / "data/corpus"), 1000, 150)
    for example in load_dataset(root / "data/eval/questions.jsonl"):
        if example.answerable:
            assert any(is_relevant(c, example) for c in chunks), example.id
