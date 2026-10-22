"""LLM clients.

`LLM` is a small interface so the pipeline never imports the Anthropic SDK
directly. `ClaudeLLM` is the real implementation; `FakeLLM` lets tests and the
offline demo run without an API key.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from rag.config import Settings


class RefusalError(RuntimeError):
    """The model declined to answer (stop_reason == "refusal")."""


@dataclass
class LLMStream:
    """Iterate over `text_chunks` to stream; `usage` is filled once iteration ends."""

    text_chunks: Iterator[str]
    usage: dict[str, int] = field(default_factory=dict)


class LLM(Protocol):
    def stream(self, system: str, user: str) -> LLMStream: ...


class ClaudeLLM:
    """Claude via the official `anthropic` SDK, always streamed.

    Streaming means the user sees the first words in well under a second instead
    of waiting for the whole answer, and avoids HTTP timeouts on long outputs.
    """

    # Opt into server-side refusal fallbacks: if a safety classifier declines the
    # request, the API re-runs it on Anthropic's recommended fallback model.
    _BETAS = ["server-side-fallback-2026-07-01"]

    def __init__(self, model: str, effort: str = "low", max_tokens: int = 4096, client=None):
        import anthropic  # lazy: only needed when actually calling Claude

        # Anthropic() reads ANTHROPIC_API_KEY from the environment. Tests inject a client.
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def stream(self, system: str, user: str) -> LLMStream:
        result = LLMStream(text_chunks=iter(()))

        def generate() -> Iterator[str]:
            with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                betas=self._BETAS,
                fallbacks="default",
            ) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()

            # Always check stop_reason before trusting the content.
            if final.stop_reason == "refusal":
                raise RefusalError("The model declined to answer this request.")
            result.usage.update(
                input_tokens=final.usage.input_tokens,
                output_tokens=final.usage.output_tokens,
            )

        result.text_chunks = generate()
        return result


class FakeLLM:
    """Deterministic stand-in: "answers" with the first sentence of source [1].

    Useful for tests and for exercising the API/UI without an API key. It does
    not understand anything -- it only proves the plumbing works.
    """

    def __init__(self, reply: str | None = None):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def stream(self, system: str, user: str) -> LLMStream:
        self.calls.append((system, user))
        text = self.reply if self.reply is not None else _first_sentence_of_source_1(user)
        words = text.split(" ")
        chunks = iter([w if i == 0 else " " + w for i, w in enumerate(words)])
        return LLMStream(text_chunks=chunks, usage={"input_tokens": 0, "output_tokens": 0})


def _first_sentence_of_source_1(prompt: str) -> str:
    match = re.search(r'<source id="1"[^\n]*\n(.*?)</source>', prompt, flags=re.DOTALL)
    if not match:
        from rag.generation.prompts import NO_ANSWER

        return NO_ANSWER
    sentence = match.group(1).strip().split(". ")[0].replace("\n", " ").strip().rstrip(".")
    return f"{sentence} [1]."


def make_llm(settings: Settings) -> LLM:
    """`"fake"` selects the offline FakeLLM; anything else is a Claude model id."""
    if settings.llm_model == "fake":
        return FakeLLM()
    return ClaudeLLM(settings.llm_model, settings.llm_effort, settings.llm_max_tokens)
