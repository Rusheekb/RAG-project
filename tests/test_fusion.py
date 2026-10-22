import pytest

from rag.retrieval.fusion import reciprocal_rank_fusion


def test_items_ranked_well_by_both_lists_win():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert [item for item, _ in fused][:2] in (["a", "b"], ["b", "a"])
    assert {item for item, _ in fused} == {"a", "b", "c", "d"}


def test_rrf_score_formula():
    fused = dict(reciprocal_rank_fusion([["a"], ["b", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 61)
