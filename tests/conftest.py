"""Shared paths and fixtures for the test suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "raw" / "Egyptian Civil Code.pdf"
CORPUS_DIR = ROOT / "data" / "corpus"
CORRECTIONS = ROOT / "data" / "corrections.csv"
SOURCE_ISSUES = ROOT / "data" / "source_issues.json"
GOLDEN = Path(__file__).parent / "golden" / "articles.json"

needs_corpus = pytest.mark.skipif(
    not (CORPUS_DIR / "articles.jsonl").exists(),
    reason="corpus not built: run `python -m civilrag.extract` (needs data/raw/Egyptian Civil Code.pdf)",
)


@pytest.fixture(scope="session")
def articles():
    from civilrag.extract.schema import Article

    with (CORPUS_DIR / "articles.jsonl").open(encoding="utf-8") as fh:
        return [Article.model_validate_json(line) for line in fh]


@pytest.fixture(scope="session")
def by_number(articles):
    return {a.article_number: a for a in articles}


@pytest.fixture(scope="session")
def report():
    return json.loads((CORPUS_DIR / "extraction_report.json").read_text(encoding="utf-8"))
