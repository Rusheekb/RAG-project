"""Load files from disk into `Document` objects.

Every loader normalises its format into plain text whose headings use Markdown
syntax ("# Title", "## Section"). That way the chunker only has to understand one
heading style, no matter whether the source was Markdown, reStructuredText or PDF.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from rag.models import Document

SUPPORTED_SUFFIXES = {".md", ".markdown", ".rst", ".txt", ".pdf"}

# reStructuredText underlines headings with a repeated punctuation character.
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
# PEP files start with an RFC-822 style header block: "Title: Assignment Expressions".
_PREAMBLE_LINE = re.compile(r"^([A-Za-z][A-Za-z-]*):\s*(.*)$")
# Sections that are identical boilerplate in every PEP and only add noise to the index.
_DROP_SECTIONS = {"copyright"}


def load_directory(directory: Path) -> list[Document]:
    """Load every supported file under `directory` (recursively), sorted for determinism."""
    paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
    return [load_file(p) for p in paths]


def load_file(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".rst":
        return _load_rst(path)
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix in SUPPORTED_SUFFIXES:
        return _load_markdown_or_text(path)
    raise ValueError(f"Unsupported file type: {path}")


def _load_markdown_or_text(path: Path) -> Document:
    text = path.read_text(encoding="utf-8")
    first_heading = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    title = first_heading.group(1).strip() if first_heading else path.stem
    return Document(doc_id=path.stem, title=title, text=text, source=str(path))


def _load_pdf(path: Path) -> Document:
    from pypdf import PdfReader  # imported lazily: only needed for PDFs

    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n\n".join(pages)
    title = (reader.metadata.title if reader.metadata else None) or path.stem
    return Document(doc_id=path.stem, title=title, text=text, source=str(path))


def _load_rst(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    metadata, body = _parse_preamble(raw)

    if "PEP" in metadata:  # a Python Enhancement Proposal
        number = int(metadata["PEP"])
        title = f"PEP {number}: {metadata.get('Title', path.stem)}"
        summary = ", ".join(
            f"{key}: {metadata[key]}"
            for key in ("Author", "Status", "Type", "Created", "Python-Version")
            if key in metadata
        )
        body = f"{title}\n\n{summary}\n\n{body}"
    else:
        title = path.stem

    text = _rst_to_markdown_headings(body)
    return Document(doc_id=path.stem, title=title, text=text, source=str(path), metadata=metadata)


def _parse_preamble(raw: str) -> tuple[dict[str, str], str]:
    """Split a PEP-style "Key: value" header block from the body.

    Header values can wrap onto indented continuation lines, which we join.
    Files without a preamble are returned unchanged.
    """
    lines = raw.splitlines()
    metadata: dict[str, str] = {}
    last_key = None
    body_start = len(lines)
    for index, line in enumerate(lines):
        if not line.strip():
            body_start = index + 1
            break
        match = _PREAMBLE_LINE.match(line)
        if match:
            last_key = match.group(1)
            metadata[last_key] = match.group(2).strip()
        elif line.startswith((" ", "\t")) and last_key:
            metadata[last_key] += " " + line.strip()
        else:  # not a preamble after all
            return {}, raw
    return metadata, "\n".join(lines[body_start:])


def _rst_to_markdown_headings(text: str) -> str:
    """Rewrite RST headings as Markdown headings and drop boilerplate sections.

    RST has no fixed heading levels: the first underline character seen is level 1,
    the next new one is level 2, and so on. We reproduce that rule.
    """
    lines = text.splitlines()
    level_for_char: dict[str, int] = {}
    out: list[str] = []
    dropping_level: int | None = None

    for heading, level, raw_lines in _iter_rst_blocks(lines, level_for_char):
        if heading is None:
            if dropping_level is None:
                out.extend(raw_lines)
            continue
        # A heading at the same or higher level ends a dropped section.
        if dropping_level is not None and level <= dropping_level:
            dropping_level = None
        if heading.lower() in _DROP_SECTIONS:
            dropping_level = level
            continue
        if dropping_level is None:
            out.append(f"{'#' * level} {heading}")
    return "\n".join(out).strip() + "\n"


def _iter_rst_blocks(
    lines: list[str], level_for_char: dict[str, int]
) -> Iterator[tuple[str | None, int, list[str]]]:
    """Yield (heading, level, []) for headings and (None, 0, [line]) for other lines."""
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        # Optional overline: "=====\nTitle\n=====".
        if _RST_UNDERLINE.match(line) and i + 2 < len(lines) and _RST_UNDERLINE.match(lines[i + 2]):
            heading, char, consumed = lines[i + 1].strip(), line.strip()[0] * 2, 3
        elif line.strip() and _RST_UNDERLINE.match(nxt) and len(nxt.strip()) >= len(line.strip()):
            heading, char, consumed = line.strip(), nxt.strip()[0], 2
        else:
            yield None, 0, [line]
            i += 1
            continue
        level = level_for_char.setdefault(char, len(level_for_char) + 1)
        yield heading, level, []
        i += consumed
