"""The one interface every retriever shares, so they can be swapped and combined."""

from __future__ import annotations

from typing import Protocol


class Searcher(Protocol):
    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top-k (article_number, score), best first."""
        ...
