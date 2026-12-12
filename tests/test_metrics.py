from __future__ import annotations

import pytest

from civilrag.retrieval.metrics import QuestionResult, hit_at, recall_at, reciprocal_rank, summarize, summarize_by_type


def qr(retrieved, gold=(5,), type_="plain"):
    return QuestionResult(id="q", type=type_, gold=tuple(gold), retrieved=tuple(retrieved))


def test_recall_at_k():
    r = qr([9, 8, 5, 1])
    assert recall_at(r, 1) == 0.0
    assert recall_at(r, 3) == 1.0


def test_recall_with_several_gold_articles_is_a_share():
    assert recall_at(qr([5, 9, 1], gold=(5, 1, 2)), 3) == pytest.approx(2 / 3)


def test_reciprocal_rank():
    assert reciprocal_rank(qr([9, 5])) == 0.5
    assert reciprocal_rank(qr([9, 8])) == 0.0
    assert reciprocal_rank(qr([*range(20, 40), 5])) == 0.0  # rank 21 is past k=10


def test_summarize():
    s = summarize([qr([5]), qr([1, 2, 3, 4, 5, 6])])
    assert s["n"] == 2
    assert s["recall@1"] == 0.5
    assert s["recall@5"] == 1.0
    assert s["mrr@10"] == pytest.approx((1 + 1 / 5) / 2)


def test_summarize_empty():
    assert summarize([])["n"] == 0


def test_by_type_splits_groups():
    by = summarize_by_type([qr([5], type_="plain"), qr([1], type_="colloquial")])
    assert by["plain"]["recall@1"] == 1.0
    assert by["colloquial"]["recall@1"] == 0.0


def test_hit_counts_any_gold_article():
    r = qr([9, 1, 5], gold=(5, 1, 2))
    assert hit_at(r, 1) == 0.0
    assert hit_at(r, 2) == 1.0
    assert recall_at(r, 2) == pytest.approx(1 / 3)


def test_summarize_reports_hits():
    s = summarize([qr([5], gold=(5, 6)), qr([1])])
    assert s["hit@1"] == 0.5
    assert s["recall@1"] == 0.25
