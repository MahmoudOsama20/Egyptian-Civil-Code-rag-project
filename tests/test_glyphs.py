"""Visual-order -> logical-order reconstruction, on synthetic glyphs.

The PDF draws Arabic left to right as it appears on the page, so each test lays
glyphs out the way the page shows them and checks the logical text we rebuild.
"""

from __future__ import annotations

from civilrag.extract.glyphs import Glyph, rebuild_ltr, rebuild_rtl, script_counts

BASELINE = 700.0


def visual(*texts: str, start: float = 0.0, width: float = 5.0, baseline: float = BASELINE) -> list[Glyph]:
    """Glyphs placed left to right, as they are drawn on the page."""
    return [
        Glyph(text=t, x0=start + i * width, x1=start + (i + 1) * width, baseline=baseline, top=842 - baseline - 10)
        for i, t in enumerate(texts)
    ]


def test_arabic_word_is_read_right_to_left():
    assert rebuild_rtl(visual("ة", "د", "ا", "م")) == "مادة"


def test_lam_alef_ligature_glyph_is_kept_whole():
    # One glyph carries two code points; reversing code points would give "كال".
    assert rebuild_rtl(visual("لا", "ك")) == "كلا"


def test_numbers_inside_arabic_read_left_to_right():
    assert rebuild_rtl(visual("١", "٤", "٧", " ", "ة", "د", "ا", "م")) == "مادة ١٤٧"


def test_dates_keep_their_separators():
    glyphs = visual("١", "٢", "/", "٣", "/", "١", "٩", "٦", "٤", " ", "ي", "ف")
    assert rebuild_rtl(glyphs) == "في ١٢/٣/١٩٦٤"


def test_latin_inside_arabic_reads_left_to_right():
    assert rebuild_rtl(visual("A", "B", "C", " ", "ن", "و", "ن", "ا", "ق")) == "قانون ABC"


def test_brackets_are_unmirrored():
    # On the page the opening bracket of "(١)" sits at the right edge, drawn as ")".
    assert rebuild_rtl(visual("ص", "ن", " ", "(", "١", ")")) == "(١) نص"


def test_combining_mark_attaches_to_the_letter_under_it():
    # Tanween over the alef, drawn slightly higher and with no width of its own.
    glyphs = [*visual("ا", "ب"), Glyph("ً", x0=0.5, x1=0.5, baseline=BASELINE + 3, top=130)]
    assert rebuild_rtl(glyphs) == "باً"


def test_lines_are_grouped_by_baseline_not_box_top():
    line = visual("ب", "ا")
    taller = [Glyph(g.text, g.x0, g.x1, g.baseline, g.top - 4) for g in visual("ت", start=10)]
    assert rebuild_rtl(line + taller) == "تاب"


def test_lines_are_joined_top_to_bottom():
    first = visual("ة", "د", "ا", "م", baseline=700)
    second = visual("ص", "ن", baseline=685)
    assert rebuild_rtl(second + first) == "مادة نص"


def test_bidi_control_characters_are_dropped():
    assert rebuild_rtl(visual("م", "‏")) == "م"


def test_english_lines_read_left_to_right():
    first = visual(*"Article", baseline=700)
    second = visual(*"147", baseline=685)
    assert rebuild_ltr(second + first) == "Article 147"


def test_script_counts():
    assert script_counts("مادة 12 Art") == (4, 3)
