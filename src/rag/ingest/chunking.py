"""Split documents into chunks small enough to embed and to fit in a prompt.

Strategy (structure-aware recursive splitting):

1. Split the document into sections at Markdown headings, remembering the heading
   path ("Specification > Exceptional cases") so each chunk knows where it came from.
2. Inside each section, split recursively: try paragraph breaks first, then line
   breaks, then sentence ends, then spaces. Only fall back to a finer separator
   when a piece is still too big. This keeps semantically related text together.
3. Greedily merge the small pieces back into chunks of up to `chunk_size`
   characters, carrying `chunk_overlap` characters of context from the previous
   chunk so a fact that straddles a boundary is not lost.
"""

from __future__ import annotations

import re

from rag.models import Chunk, Document

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ")


def chunk_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, chunk_size, chunk_overlap))
    return chunks


def chunk_document(doc: Document, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    for section_path, body in split_sections(doc.text):
        for piece in split_text(body, chunk_size, chunk_overlap):
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::{index}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=" > ".join(section_path),
                    text=piece,
                    index=index,
                    metadata={"source": doc.source},
                )
            )
    return chunks


def split_sections(text: str) -> list[tuple[list[str], str]]:
    """Return (heading_path, body) pairs. Sections with an empty body are skipped."""
    sections: list[tuple[list[str], str]] = []
    path: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((list(path), body))
        buffer.clear()

    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            flush()
            level, heading = len(match.group(1)), match.group(2).strip()
            # Truncate the path to the parent level, then descend into this heading.
            path[:] = path[: level - 1] + [heading]
        else:
            buffer.append(line)
    flush()
    return sections


def split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: tuple[str, ...] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Recursively split `text` into chunks no longer than `chunk_size` characters."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Pick the coarsest separator that actually occurs in the text.
    sep_index = next((i for i, s in enumerate(separators) if s in text), None)
    if sep_index is None:
        # No separator left: hard-cut by characters (rare: e.g. a giant URL).
        step = chunk_size - chunk_overlap
        return [text[i : i + chunk_size] for i in range(0, len(text), step)]

    sep = separators[sep_index]
    finer = separators[sep_index + 1 :]

    # Break into pieces, recursing into any piece that is still too large.
    pieces: list[str] = []
    for part in text.split(sep):
        if len(part) > chunk_size:
            pieces.extend(split_text(part, chunk_size, chunk_overlap, finer))
        elif part.strip():
            pieces.append(part)

    return _merge(pieces, sep, chunk_size, chunk_overlap)


def _merge(pieces: list[str], sep: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Greedily pack pieces into chunks, overlapping consecutive chunks."""
    chunks: list[str] = []
    window: list[str] = []
    window_len = 0

    for piece in pieces:
        added = len(piece) + (len(sep) if window else 0)
        if window and window_len + added > chunk_size:
            chunks.append(sep.join(window).strip())
            # Keep trailing pieces as overlap, as long as they fit in the overlap
            # budget and leave room for the incoming piece.
            while window and (
                window_len > chunk_overlap or window_len + len(sep) + len(piece) > chunk_size
            ):
                window_len -= len(window[0]) + (len(sep) if len(window) > 1 else 0)
                window.pop(0)
            added = len(piece) + (len(sep) if window else 0)
        window.append(piece)
        window_len += added

    if window:
        chunks.append(sep.join(window).strip())
    return [c for c in chunks if c]
