"""LLM-as-judge for answer quality.

Retrieval metrics tell us whether the evidence reached the prompt. They say
nothing about whether the *answer* is right. Grading free text by hand doesn't
scale, so we ask a strong model to grade it against a rubric.

Design choices that make LLM judges more trustworthy:
- Binary pass/fail questions instead of 1-10 scores (scores drift and cluster).
- Ask for the reasoning *before* the verdict, so the verdict follows from it.
- Structured outputs: the response is parsed straight into a Pydantic model,
  so there is no fragile string parsing.
- Two separate criteria, because they fail independently:
    faithful -> every claim is supported by the retrieved sources (no hallucination)
    correct  -> the answer agrees with the human-written reference answer
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from rag.generation.prompts import format_sources
from rag.models import RetrievedChunk

JUDGE_SYSTEM = """You are a strict evaluator of a question-answering system. \
You will see retrieved sources, a question, a reference answer written by a human, \
and the system's answer. Grade the system's answer on two criteria:

1. faithful: every factual claim in the answer is supported by the sources. \
Citation markers like [1] are not claims. An answer that declines to answer is faithful.
2. correct: the answer agrees with the reference answer on the key facts. Extra correct \
detail is fine; missing the key fact or contradicting it is not.

Think it through in `reasoning` first, then give the verdicts."""


class Verdict(BaseModel):
    reasoning: str = Field(description="Brief step-by-step justification.")
    faithful: bool
    correct: bool


class ClaudeJudge:
    _BETAS = ["server-side-fallback-2026-07-01"]

    def __init__(self, model: str):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model

    def grade(
        self, question: str, reference: str, answer: str, contexts: list[RetrievedChunk]
    ) -> Verdict:
        prompt = (
            f"{format_sources(contexts)}\n\n"
            f"<question>{question}</question>\n"
            f"<reference_answer>{reference}</reference_answer>\n"
            f"<system_answer>{answer}</system_answer>"
        )
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_format=Verdict,
            thinking={"type": "adaptive"},
            output_config={"effort": "medium"},
            betas=self._BETAS,
            fallbacks="default",
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"Judge returned no verdict (stop_reason={response.stop_reason})")
        return response.parsed_output
