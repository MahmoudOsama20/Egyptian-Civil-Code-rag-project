"""Paragraph clean-up, search normalisation and reviewed corrections."""

from __future__ import annotations

import pytest

from civilrag.extract.normalize import (
    Correction,
    apply_corrections,
    canonical_enumerator_ar,
    clean_ar_paragraph,
    clean_en_paragraph,
    fix_stranded_period,
    load_corrections,
    normalize_ar_for_search,
    parse_int,
    repair_brackets,
    split_inline_list_ar,
    to_western_digits,
)
from conftest import CORRECTIONS


@pytest.mark.parametrize(
    ("raw", "fixed"),
    [
        (")١) نص", "(١) نص"),  # closer exported in place of the opener
        ("(أ( نص", "(أ) نص"),  # opener exported in place of the closer
        ("نص (سليم) هنا", "نص (سليم) هنا"),  # balanced text is untouched
        ("نص ) آخر", "نص ) آخر"),  # a lone bracket has no partner to repair against
    ],
)
def test_repair_brackets(raw, fixed):
    assert repair_brackets(raw) == fixed


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("( ١ ) يجوز", "(١) يجوز"),
        ("١) يجوز", "(١) يجوز"),
        ("( أولا ( يجوز", "(أولا) يجوز"),
        ("( جـ( يجوز", "(جـ) يجوز"),
        ("يجوز للمدين", "يجوز للمدين"),
    ],
)
def test_enumerators_are_canonical(raw, canonical):
    assert clean_ar_paragraph(raw) == canonical


def test_canonical_enumerator_only_touches_the_start():
    assert canonical_enumerator_ar("نص (١) آخر") == "نص (١) آخر"


def test_stranded_period_moves_after_the_year():
    assert fix_stranded_period("ابتداء من ١٥ أكتوبر سنة .١٩٤٩") == "ابتداء من ١٥ أكتوبر سنة ١٩٤٩."
    assert fix_stranded_period("في ١٢/٣/١٩٦٤.") == "في ١٢/٣/١٩٦٤."


def test_inline_numbered_list_is_split_and_periods_moved_back():
    text = "١- قيمة المبيع من ذلك الوقت ٢- .قيمة الثمار. ٣- المصروفات"
    assert split_inline_list_ar(text) == ["١- قيمة المبيع من ذلك الوقت.", "٢- قيمة الثمار.", "٣- المصروفات"]


def test_inline_list_needs_a_numbered_run_from_one():
    assert split_inline_list_ar("نص فيه ٢- شيء و٣- آخر") == ["نص فيه ٢- شيء و٣- آخر"]
    assert split_inline_list_ar("١- بند واحد فقط") == ["١- بند واحد فقط"]


def test_clean_en_paragraph_drops_bullets():
    assert clean_en_paragraph("* The lessee is bound ") == "The lessee is bound"


def test_search_normalisation():
    assert normalize_ar_for_search("الإلتزامُ") == "الالتزام"
    assert normalize_ar_for_search("مادة ١٤٧") == "ماده 147"
    assert normalize_ar_for_search("على  تـــطبيق") == "علي تطبيق"


def test_digits():
    assert to_western_digits("١٠٢٢") == "1022"
    assert parse_int("١٤٧") == 147


def test_corrections_replace_whole_words_only():
    rules = [Correction("يترل", "ينزل", ""), Correction("المر�ن", "المرتهن", "")]
    text, used = apply_corrections("لا يجوز أن يترل عن حقه ولا يترلون", rules)
    assert text == "لا يجوز أن ينزل عن حقه ولا يترلون"
    assert used == {"يترل→ينزل": 1}
    text, _ = apply_corrections("للمر�ن والدائن المر�ن", rules)
    assert text == "للمر�ن والدائن المرتهن"  # "للمر�ن" needs its own rule


def test_corrections_file_is_well_formed():
    rules = load_corrections(CORRECTIONS)
    assert len(rules) >= 50
    wrongs = [r.wrong for r in rules]
    assert len(wrongs) == len(set(wrongs)), "duplicate rule"
    for r in rules:
        assert r.wrong != r.right
        assert r.note, f"rule {r.wrong!r} has no note explaining the evidence"
    assert "اختراع" not in wrongs  # a real word that merely contains the corrupted pattern
