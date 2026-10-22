import pytest


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_every_mode_finds_the_walrus_chunk(retriever, mode):
    results = retriever.retrieve("walrus operator", top_k=2, mode=mode, rerank=False)
    assert results[0].chunk.doc_id == "walrus"
    assert results[0].retriever == mode


def test_top_k_limits_results(retriever):
    assert len(retriever.retrieve("expressions", top_k=1, mode="hybrid")) == 1


def test_reranker_reorders_candidates(retriever):
    class PreferStyleGuide:
        def score(self, query, documents):
            return [1.0 if "Style Guide" in d else 0.0 for d in documents]

    retriever.reranker = PreferStyleGuide()
    results = retriever.retrieve("walrus operator", top_k=3, mode="hybrid", rerank=True)
    assert results[0].chunk.doc_id == "style"
    assert results[0].retriever == "hybrid+rerank"
    assert "rerank" in retriever.last_timings_ms
