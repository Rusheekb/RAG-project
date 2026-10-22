from rag.ingest.loaders import load_directory, load_file

PEP = """PEP: 999
Title: An Example
  Proposal
Author: Someone
Status: Final
Python-Version: 3.99

Abstract
========

Short abstract.

Details
-------

Some details.

Copyright
=========

This document has been placed in the public domain.
"""


def test_rst_pep_is_parsed(tmp_path):
    path = tmp_path / "pep-0999.rst"
    path.write_text(PEP)
    doc = load_file(path)
    assert doc.doc_id == "pep-0999"
    assert doc.title == "PEP 999: An Example Proposal"  # wrapped header line joined
    assert doc.metadata["Status"] == "Final"
    assert "# Abstract" in doc.text and "## Details" in doc.text  # RST -> Markdown headings
    assert "Python-Version: 3.99" in doc.text  # metadata summary kept searchable
    assert "public domain" not in doc.text  # boilerplate section dropped


def test_markdown_title_from_first_heading(tmp_path):
    (tmp_path / "notes.md").write_text("# My Notes\n\nbody")
    (tmp_path / "ignored.bin").write_bytes(b"\x00")
    docs = load_directory(tmp_path)
    assert [d.title for d in docs] == ["My Notes"]
