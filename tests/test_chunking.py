import pytest

from rag.ingest.chunking import chunk_document, split_sections, split_text
from rag.models import Document


def test_split_sections_tracks_heading_path():
    text = "intro\n# A\nbody a\n## A1\nbody a1\n# B\nbody b"
    sections = split_sections(text)
    assert sections == [
        ([], "intro"),
        (["A"], "body a"),
        (["A", "A1"], "body a1"),
        (["B"], "body b"),
    ]


def test_split_sections_skips_empty_sections():
    assert split_sections("# Only a heading\n# Another\ntext") == [(["Another"], "text")]


def test_short_text_is_a_single_chunk():
    assert split_text("hello world", chunk_size=100, chunk_overlap=10) == ["hello world"]


def test_chunks_respect_max_size():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(20))
    chunks = split_text(text, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_consecutive_chunks_overlap():
    sentences = ". ".join(f"Sentence number {i}" for i in range(60))
    chunks = split_text(sentences, chunk_size=200, chunk_overlap=60)
    # The end of each chunk should reappear at the start of the next one.
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev.split(". ")[-1] in nxt


def test_no_text_is_lost():
    words = [f"w{i}" for i in range(500)]
    chunks = split_text(" ".join(words), chunk_size=120, chunk_overlap=20)
    joined = " ".join(chunks)
    assert all(w in joined for w in words)


def test_hard_cut_when_no_separator():
    chunks = split_text("x" * 250, chunk_size=100, chunk_overlap=10)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks).count("x") >= 250


def test_chunk_document_assigns_ids_and_sections():
    doc = Document(doc_id="d", title="T", source="s", text="# H1\nalpha\n# H2\nbeta")
    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=10)
    assert [c.chunk_id for c in chunks] == ["d::0", "d::1"]
    assert [c.section for c in chunks] == ["H1", "H2"]
    assert chunks[0].embedding_text().startswith("T > H1")


def test_overlap_must_be_smaller_than_size():
    doc = Document(doc_id="d", title="T", source="s", text="text")
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=100, chunk_overlap=100)
