"""Invariants of the built corpus (data/corpus/*.jsonl).

These run against the extractor's output, so they catch regressions that unit
tests on synthetic input cannot: a page that stops parsing, a heading that leaks
into an article, a correction that stops matching.
"""

from __future__ import annotations

import json
import re

import pytest

from civilrag.extract.normalize import load_corrections
from conftest import CORRECTIONS, GOLDEN, needs_corpus

pytestmark = needs_corpus

REPEALED = set(range(54, 81)) | set(range(389, 418))
KNOWN_SOURCE_DEFECTS = {519, 970, 1022, 1060}  # see data/source_issues.json
ARABIC = re.compile(r"[ء-ي]")
LATIN = re.compile(r"[A-Za-z]")


def in_force(articles):
    return [a for a in articles if not a.is_repealed]


def test_every_article_number_exactly_once(articles):
    assert [a.article_number for a in articles] == list(range(1, 1150))


def test_repealed_articles_are_exactly_the_repealed_ranges(articles):
    assert {a.article_number for a in articles if a.is_repealed} == REPEALED


def test_repealed_articles_carry_the_repeal_note(articles):
    for a in articles:
        if a.is_repealed:
            assert a.repeal_note_ar and a.repeal_note_en
            assert not a.paragraphs_ar and not a.paragraphs_en


def test_in_force_articles_have_text_in_both_languages(articles):
    for a in in_force(articles):
        assert a.text_ar.strip(), a.article_number
        assert a.text_en.strip(), a.article_number


def test_scripts_do_not_leak_between_languages(articles):
    for a in in_force(articles):
        assert not LATIN.search(a.text_ar), a.article_number
        assert not ARABIC.search(a.text_en), a.article_number


def test_no_broken_glyph_markers_left(articles):
    for a in articles:
        assert "�" not in a.text_ar + a.text_en, a.article_number


# English list markers ("a) ...", "...; c) if he ...") have no opening bracket.
EN_LIST_ITEM = re.compile(r"(?:^|(?<=\s))[a-z0-9]{1,4}\)(?=\s)")


def test_brackets_are_balanced(articles):
    for a in in_force(articles):
        for p in a.paragraphs_ar + [EN_LIST_ITEM.sub("", p) for p in a.paragraphs_en]:
            assert p.count("(") == p.count(")"), (a.article_number, p[:60])


def test_arabic_and_english_lengths_agree(articles):
    """Arabic is usually 0.6-1.0x the English length; outliers are known source defects."""
    for a in in_force(articles):
        if a.article_number in KNOWN_SOURCE_DEFECTS:
            continue
        ratio = len(a.text_ar) / len(a.text_en)
        assert 0.35 <= ratio <= 1.6, (a.article_number, round(ratio, 2))


def test_known_source_defects_are_flagged(by_number):
    for n in KNOWN_SOURCE_DEFECTS:
        assert by_number[n].source_notes, n


def test_every_article_sits_in_the_hierarchy(articles):
    for a in in_force(articles):
        assert a.hierarchy.part is not None, a.article_number
        assert a.path_en and a.path_ar, a.article_number


def test_search_text_is_normalised(articles):
    for a in articles:
        assert not re.search(r"[ً-ٰٟـ٠-٩أإآى]", a.text_ar_norm), a.article_number


def test_cross_references_point_at_other_real_articles(articles):
    for a in articles:
        assert a.cross_refs == sorted(set(a.cross_refs))
        assert all(1 <= n <= 1149 and n != a.article_number for n in a.cross_refs)


def test_corrections_leave_no_trace_of_the_wrong_form(articles):
    rules = load_corrections(CORRECTIONS)
    for a in articles:
        for r in rules:
            assert not r.pattern().search(a.text_ar), (a.article_number, r.wrong)


def test_every_correction_rule_is_used(articles, report):
    """A rule that matches nothing is stale (or was written wrong)."""
    used = set(report["corrections_applied"])
    issuance = (CORRECTIONS.parent / "corpus" / "issuance_law.jsonl").read_text(encoding="utf-8")
    for r in load_corrections(CORRECTIONS):
        key = f"{r.wrong}→{r.right}"
        assert key in used or key in issuance, f"unused correction {key}"


def test_report_is_clean(report):
    assert report["articles"] == 1149
    assert report["missing_numbers"] == [] and report["duplicate_numbers"] == []
    assert report["missing_glyph_markers"]["left_after_corrections"] == 0


def test_citations(by_number):
    assert by_number[147].citation == "Egyptian Civil Code, Article 147"
    assert by_number[147].citation_ar == "القانون المدني المصري، المادة 147"


GOLDEN_ARTICLES = json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else []


@pytest.mark.parametrize("expected", GOLDEN_ARTICLES, ids=lambda g: f"article-{g['article_number']}")
def test_golden_articles(by_number, expected):
    """Articles checked by eye against the rendered PDF pages (see tests/golden/README.md)."""
    actual = by_number[expected["article_number"]].model_dump()
    for field, value in expected.items():
        assert actual[field] == value, field
