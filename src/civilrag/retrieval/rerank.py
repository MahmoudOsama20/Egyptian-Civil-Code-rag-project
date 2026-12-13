"""Cross-encoder reranking: read the question and each candidate article together, then reorder.

A bi-encoder (step 3) embeds the question and the article separately and compares two vectors.
A cross-encoder reads both in one pass, so it can check whether the article actually answers the
question, but it costs one model call per candidate. That is why it only reorders the top few
candidates from a cheaper retriever.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol

from civilrag.extract.schema import Article
from civilrag.retrieval.base import Searcher
from civilrag.retrieval.embed import document_text

DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"


class PairScorer(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """One relevance score per document; higher is more relevant."""
        ...


class CrossEncoderScorer:
    """Runs a sentence-transformers CrossEncoder. The model downloads on first use."""

    def __init__(self, model_id: str = DEFAULT_RERANKER, *, max_length: int = 512, batch_size: int = 8):
        self.model_id = model_id
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder  # heavy import, so done lazily

            self._model = CrossEncoder(self.model_id, max_length=self.max_length)
        return self._model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        scores = self._load().predict([(query, d) for d in documents], batch_size=self.batch_size)
        return [float(s) for s in scores]


class RerankSearcher:
    """Takes the top ``pool`` candidates from a first-stage searcher and reorders them by the scorer.

    Records the time each rerank takes, so the evaluation can report seconds per question.
    """

    def __init__(self, first_stage: Searcher, scorer: PairScorer, articles: Sequence[Article], *, pool: int = 20):
        self.first_stage = first_stage
        self.scorer = scorer
        self.pool = pool
        self._text = {a.article_number: document_text(a) for a in articles}
        self.timings: list[float] = []

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        candidates = [number for number, _ in self.first_stage.search(query, k=self.pool)]
        started = time.perf_counter()
        scores = self.scorer.score(query, [self._text[n] for n in candidates])
        self.timings.append(time.perf_counter() - started)
        # Stable sort: ties keep the first-stage order.
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda item: -item[1])
        return ranked[:k]
