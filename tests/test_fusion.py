from __future__ import annotations

import pytest

from civilrag.retrieval.fusion import reciprocal_rank_fusion


def test_article_in_both_lists_beats_one_first_in_only_one():
    fused = reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]])
    assert fused[0][0] == 2


def test_scores_follow_the_formula():
    fused = dict(reciprocal_rank_fusion([[7], [7]], k=60))
    assert fused[7] == pytest.approx(2 / 61)


def test_smaller_k_rewards_top_ranks_more():
    gap_k60 = dict(reciprocal_rank_fusion([[1, 2]], k=60))
    gap_k1 = dict(reciprocal_rank_fusion([[1, 2]], k=1))
    assert gap_k1[1] / gap_k1[2] > gap_k60[1] / gap_k60[2]


def test_ties_break_by_article_number():
    assert [n for n, _ in reciprocal_rank_fusion([[9], [3]])] == [3, 9]


def test_empty_input():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_contains_the_union_of_all_lists():
    fused = {n for n, _ in reciprocal_rank_fusion([[1, 2], [3], [2, 4]])}
    assert fused == {1, 2, 3, 4}
