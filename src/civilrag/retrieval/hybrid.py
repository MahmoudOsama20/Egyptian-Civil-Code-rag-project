"""Hybrid search: BM25 and dense rankings merged with Reciprocal Rank Fusion."""

from __future__ import annotations

from civilrag.retrieval.base import Searcher
from civilrag.retrieval.fusion import RRF_K, reciprocal_rank_fusion


class HybridSearcher:
    """Asks each retriever for its top ``depth`` articles, then fuses the rankings."""

    def __init__(self, sparse: Searcher, dense: Searcher, *, depth: int = 50, rrf_k: int = RRF_K):
        self.sparse = sparse
        self.dense = dense
        self.depth = depth
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        rankings = [
            [number for number, _ in self.sparse.search(query, k=self.depth)],
            [number for number, _ in self.dense.search(query, k=self.depth)],
        ]
        return reciprocal_rank_fusion(rankings, k=self.rrf_k)[:k]
