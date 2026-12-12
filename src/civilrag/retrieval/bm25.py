"""BM25 keyword search over the articles (BM25S)."""

from __future__ import annotations

from collections.abc import Sequence

import bm25s

from civilrag.extract.schema import Article
from civilrag.retrieval.tokenize import TOKENIZERS


def article_search_text(article: Article) -> str:
    """The text that is indexed: the Arabic heading path plus the normalized article text."""
    return f"{article.path_ar} {article.text_ar_norm}"


class BM25Index:
    """BM25 over articles. Repealed articles are left out: their text is only a repeal note."""

    def __init__(self, articles: Sequence[Article], tokenizer: str = "stem", *, include_repealed: bool = False):
        if tokenizer not in TOKENIZERS:
            raise ValueError(f"unknown tokenizer {tokenizer!r}; choose from {sorted(TOKENIZERS)}")
        self.tokenizer_name = tokenizer
        self._tokenize = TOKENIZERS[tokenizer]()
        self._numbers = [a.article_number for a in articles if include_repealed or not a.is_repealed]
        kept = [a for a in articles if include_repealed or not a.is_repealed]
        self._retriever = bm25s.BM25()
        self._retriever.index([self._tokenize(article_search_text(a)) for a in kept], show_progress=False)

    def __len__(self) -> int:
        return len(self._numbers)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top-k (article_number, score), best first. Words the index has never seen are ignored."""
        tokens = self._tokenize(query)
        known = [t for t in tokens if t in self._retriever.vocab_dict]
        if not known:
            return []
        k = min(k, len(self._numbers))
        indices, scores = self._retriever.retrieve([known], k=k, show_progress=False)
        return [(self._numbers[int(i)], float(s)) for i, s in zip(indices[0], scores[0], strict=True) if s > 0]
