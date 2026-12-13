"""Checks on the evaluation question files themselves."""

from __future__ import annotations

import hashlib
import json

import pytest

from civilrag.retrieval.evaluate import QUESTION_TYPES, load_questions
from conftest import ROOT, needs_corpus

EVAL = ROOT / "data" / "eval"
SETS = ["dev_v0.jsonl", "dev_v1.jsonl", "test_v1.jsonl"]


def read(name):
    with (EVAL / name).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@pytest.mark.parametrize("name", SETS)
def test_set_loads_and_types_are_known(name):
    rows = load_questions(EVAL / name)
    assert rows
    assert {r["type"] for r in rows} <= set(QUESTION_TYPES)


@pytest.mark.parametrize("name", ["dev_v1.jsonl", "test_v1.jsonl"])
def test_v1_rows_record_origin_and_confidence(name):
    for r in read(name):
        assert r["origin"] in {"web", "drafted", "human"}, r["id"]
        assert r["confidence"] in {"high", "check"}, r["id"]
        if r["origin"] == "web":
            assert r["source"] and r["source"].startswith("https://"), r["id"]


def test_dev_and_test_share_no_question():
    dev = {r["question"].strip() for r in read("dev_v1.jsonl")}
    test = {r["question"].strip() for r in read("test_v1.jsonl")}
    assert not dev & test


def test_test_set_is_unchanged():
    """The held-out set is frozen: editing it must be a deliberate, reviewed change to this hash."""
    expected = (EVAL / "test_v1.sha256").read_text(encoding="utf-8").strip()
    assert hashlib.sha256((EVAL / "test_v1.jsonl").read_bytes()).hexdigest() == expected


def test_out_of_scope_rows():
    rows = read("out_of_scope_v1.jsonl")
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["split"] for r in rows} == {"dev", "test"}
    assert all(r["reason"] for r in rows)


@needs_corpus
@pytest.mark.parametrize("name", SETS)
def test_gold_articles_exist_and_are_in_force(name, articles):
    in_force = {a.article_number for a in articles if not a.is_repealed}
    for r in read(name):
        missing = [g for g in r["gold_articles"] if g not in in_force]
        assert not missing, f"{name} {r['id']}: {missing} not in force"
