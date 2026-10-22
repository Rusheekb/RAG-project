"""Turn "[n]" markers in the model's answer into structured citations."""

from __future__ import annotations

import re

from rag.models import Citation, RetrievedChunk

# Matches "[1]", "[2, 3]" and "[1,2]". Adjacent markers like "[1][2]" match twice.
_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def cited_numbers(answer: str) -> list[int]:
    """Source numbers cited in the answer, in order of first appearance."""
    seen: list[int] = []
    for match in _MARKER.finditer(answer):
        for part in match.group(1).split(","):
            number = int(part)
            if number not in seen:
                seen.append(number)
    return seen


def extract_citations(answer: str, contexts: list[RetrievedChunk]) -> list[Citation]:
    """Map cited numbers back to chunks. Out-of-range numbers (hallucinated
    citations) are dropped -- and are worth tracking as a quality signal."""
    citations = []
    for number in cited_numbers(answer):
        if 1 <= number <= len(contexts):
            chunk = contexts[number - 1].chunk
            citations.append(
                Citation(
                    number=number,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    section=chunk.section,
                    snippet=chunk.text[:300],
                )
            )
    return citations
