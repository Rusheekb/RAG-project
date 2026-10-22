"""The evaluation dataset ("golden set").

Each example names the document that answers it and an `evidence` string: a short
verbatim quote from that document. A retrieved chunk counts as *relevant* when it
comes from the expected document and contains the evidence. Defining relevance by
quote rather than by chunk id means the dataset stays valid when you change the
chunk size -- so you can actually compare chunking strategies.

Unanswerable questions (`answerable: false`) test that the system says "I don't
know" instead of making something up.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel

from rag.models import Chunk


class EvalExample(BaseModel):
    id: str
    question: str
    answerable: bool
    expected_doc: str | None = None
    evidence: str | None = None
    reference_answer: str | None = None


def load_dataset(path: Path) -> list[EvalExample]:
    with path.open(encoding="utf-8") as f:
        return [EvalExample.model_validate(json.loads(line)) for line in f if line.strip()]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_relevant(chunk: Chunk, example: EvalExample) -> bool:
    if not example.answerable or chunk.doc_id != example.expected_doc:
        return False
    return _normalize(example.evidence or "") in _normalize(chunk.text)
