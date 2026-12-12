"""Load the extracted corpus."""

from __future__ import annotations

from pathlib import Path

from civilrag.extract.schema import Article

DEFAULT_CORPUS = Path("data/corpus/articles.jsonl")


def load_articles(path: str | Path = DEFAULT_CORPUS) -> list[Article]:
    """Read articles.jsonl, ordered by article number."""
    with Path(path).open(encoding="utf-8") as fh:
        articles = [Article.model_validate_json(line) for line in fh if line.strip()]
    return sorted(articles, key=lambda a: a.article_number)
