"""Reciprocal Rank Fusion (Cormack, Clarke and Buettcher, SIGIR 2009)."""

from __future__ import annotations

from collections.abc import Sequence

RRF_K = 60  # the constant used in the RRF paper


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Merge several ranked lists of article numbers into one.

    Each article scores the sum of 1 / (k + rank) over the lists it appears in, so an article
    ranked well by two retrievers beats one ranked first by only one of them. Only ranks are used,
    never the raw scores, so BM25 and cosine similarity need no common scale and no training.
    Ties are broken by article number so results are repeatable.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, number in enumerate(ranking, start=1):
            scores[number] = scores.get(number, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
