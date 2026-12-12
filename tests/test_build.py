"""End-to-end: rebuilding from the PDF reproduces the corpus byte for byte."""

from __future__ import annotations

import pytest

from civilrag.extract.build import build
from conftest import CORPUS_DIR, CORRECTIONS, PDF, SOURCE_ISSUES

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not PDF.exists(), reason="needs data/raw/Egyptian Civil Code.pdf"),
]


def test_rebuild_is_deterministic_and_matches_the_corpus(tmp_path):
    build(PDF, tmp_path, CORRECTIONS, SOURCE_ISSUES)
    for name in ("articles.jsonl", "issuance_law.jsonl", "extraction_report.json"):
        assert (tmp_path / name).read_bytes() == (CORPUS_DIR / name).read_bytes(), name
