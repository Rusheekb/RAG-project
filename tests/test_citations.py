from rag.generation.citations import cited_numbers, extract_citations


def test_cited_numbers_handles_common_formats():
    assert cited_numbers("A [2]. B [1][3]. C [2, 4]. D [1,5].") == [2, 1, 3, 4, 5]


def test_out_of_range_citations_are_dropped(pipeline):
    contexts = pipeline.retrieve("walrus")
    citations = extract_citations("Fact [1]. Made up [99].", contexts)
    assert [c.number for c in citations] == [1]
    assert citations[0].chunk_id == contexts[0].chunk.chunk_id
