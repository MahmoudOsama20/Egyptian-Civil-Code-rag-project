"""Run a retrieval pipeline over a question file and score it."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from civilrag.retrieval.bm25 import BM25Index
from civilrag.retrieval.metrics import QuestionResult
from civilrag.retrieval.router import parse_article_request

REQUIRED_FIELDS = ("id", "type", "question", "gold_articles")
QUESTION_TYPES = ("article_number", "legal_terms", "plain", "colloquial")


def load_questions(path: str | Path, valid_articles: set[int] | None = None) -> list[dict]:
    """Read a .jsonl question file and check it: fields present, ids unique, gold numbers real."""
    questions: list[dict] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            q = json.loads(line)
            missing = [f for f in REQUIRED_FIELDS if f not in q]
            if missing:
                raise ValueError(f"{path}:{line_no}: missing {missing}")
            if q["id"] in seen:
                raise ValueError(f"{path}:{line_no}: duplicate id {q['id']!r}")
            seen.add(q["id"])
            if q["type"] not in QUESTION_TYPES:
                raise ValueError(f"{path}:{line_no}: type {q['type']!r} not in {QUESTION_TYPES}")
            if not q["gold_articles"]:
                raise ValueError(f"{path}:{line_no}: {q['id']} has no gold_articles")
            if valid_articles is not None:
                bad = [g for g in q["gold_articles"] if g not in valid_articles]
                if bad:
                    raise ValueError(f"{path}:{line_no}: {q['id']} gold articles not in corpus: {bad}")
            questions.append(q)
    return questions


def make_pipeline(
    index: BM25Index, valid_articles: set[int], *, use_router: bool = True
) -> Callable[[str], tuple[list[int], bool]]:
    """Question -> (ranked article numbers, answered_by_router). The router goes first, search is the fallback."""

    def run(question: str) -> tuple[list[int], bool]:
        if use_router:
            named = parse_article_request(question, valid_articles)
            if named:
                return named, True
        return [number for number, _ in index.search(question, k=10)], False

    return run


def run_questions(questions: Sequence[dict], pipeline: Callable[[str], tuple[list[int], bool]]) -> list[QuestionResult]:
    results = []
    for q in questions:
        retrieved, routed = pipeline(q["question"])
        results.append(
            QuestionResult(
                id=q["id"],
                type=q["type"],
                gold=tuple(q["gold_articles"]),
                retrieved=tuple(retrieved),
                routed=routed,
            )
        )
    return results
