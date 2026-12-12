# Extraction report: Egyptian Civil Code PDF → corpus

This report covers Phase 1A: turning `data/raw/Egyptian Civil Code.pdf` (170 pages,
SHA-256 `2d6419fb…915eebf`) into `data/corpus/articles.jsonl`. It records what the
extractor does, what was wrong with the source, how each problem is handled, and
what is still known to be imperfect.

## Results

| | |
|---|---|
| Articles | 1,149 (numbers 1–1149, none missing, none duplicated) |
| In force / repealed | 1,093 / 56 (ranges 54–80 and 389–417) |
| Promulgation law | Articles 1–2 and the closing formula, kept in `issuance_law.jsonl` |
| Reviewed corrections | 60 rules, 110 substitutions (109 in 92 articles, 1 in the promulgation law) |
| Broken-glyph words restored | 39 of 39 |
| Article-level source issues | 1 misplaced pair of paragraphs moved, 3 articles flagged |
| Arabic and English paragraph counts equal | 92.5% of in-force articles; the rest differ because the translation splits or joins sentences |
| Article length | Arabic median 40 words (95th percentile 100, max 261); English median 57 (max 370) |
| Explicit cross-references | 85 in 52 articles |
| Build time | about 25 s, deterministic (a rebuild is byte-identical) |

One article is therefore one retrieval chunk: even the longest fits comfortably in
an embedding model's context.

## How the extractor works

1. **Read the PDF's tag structure.** The PDF is tagged: each article is a table
   row (`TR`) whose English cell and Arabic cell (`TH`/`TD`) contain paragraphs
   (`P › Span`) that point at the glyphs drawn on the page. Reading this tree pairs
   the two languages by construction instead of guessing columns from coordinates.
2. **Rebuild logical text from glyph positions** (`glyphs.py`). The PDF draws Arabic
   in visual order, so `pdftotext` and naive extractors return reversed words,
   split the lam-alef ligature ("ال" for "لا") and reverse numbers ("٧٤١" for
   "١٤٧"). The extractor groups glyphs into lines by baseline, reads each line right
   to left, keeps ligature glyphs whole, re-attaches diacritics to the letter under
   them, flips digit and Latin runs back to left-to-right and un-mirrors brackets.
3. **Segment rows** (`segment.py`) into the promulgation law, structural headings,
   article headers, repeal rows and body text, tracking the hierarchy
   (part › book › chapter › section › sub-section › topic).
4. **Clean paragraphs** (`normalize.py`): repair brackets, write enumerators one way
   ("(١)"), re-join sentences split across lines or pages, split numbered lists held
   in one paragraph, drop a paragraph the PDF prints twice.
5. **Apply reviewed fixes**: `data/source_issues.json` (article-level) and
   `data/corrections.csv` (word-level). Every change is counted per article and in
   `extraction_report.json`.
6. **Validate and write**: each record is a pydantic `Article`; output is sorted
   JSONL plus the report.

## What was wrong with the source, and how it is handled

| Problem in the PDF | Example | Handling | Scale |
|---|---|---|---|
| Arabic stored in visual order | "ال" for "لا", "٧٤١" for "١٤٧" in plain text tools | rebuilt from glyph positions | all Arabic text |
| Diacritics drawn slightly above the line | tanween split onto its own "line" | lines grouped by baseline; marks attached by position | throughout |
| Brackets exported inconsistently | ")١)", "(أ(" | unmatched brackets paired; one enumerator style | throughout |
| Ligatures drawn as tiny images (a box on the page) | "للمر□ن" for "للمرتهن", "حكم □ائي" for "حكم نهائي" | the image becomes "�" in the text, then corrections keyed on the marked word restore it | 39 words in 39 articles |
| "نز" printed as "تر" inside words (visible on the page) | "يترل" for "ينزل", "التراع" for "النزاع", "بترح" for "بنزح" | whole-word corrections | 21 rules, 55 words |
| Other typos | "العاقر" for "العقار" (×9), "نصرف" for "ينصرف" (Art. 145), "٥١ أكتوبر" for "١٥ أكتوبر" (promulgation law) | whole-word or phrase corrections | 8 rules, 16 words |
| Paragraphs printed under the wrong article | Art. 1022's (٢) and (٣) inside Art. 1021; the PDF highlights them and Art. 1022's English in yellow | moved (`source_issues.json`); (١) is missing and flagged | 1 |
| Arabic text missing or different from the English | 519 and 1060 lack text present in the English; 970's Arabic has rules the English lacks | flagged in `source_notes` | 3 |
| Paragraph printed twice | Art. 879 (٣) repeats (٢) | dropped and logged | 1 |
| Numbered list inside one paragraph, periods displaced | Art. 443: "الوقت ٢- .قيمة" | split into items; each period moved back | 1 |
| Sentences split across lines and page breaks | Art. 148 (٢) continues on the next page | re-joined when a fragment continues the previous paragraph (no final punctuation before it, a lowercase English start, or an unnumbered Arabic fragment after a page break); never before an enumerator | throughout |
| Article header variants | "rticle 452", "Article1022", header fused with the first sentence | tolerant patterns plus a sequence check | 9 articles |
| Repealed ranges given as one row | "Articles 54-80 have been repealed" | one placeholder record per article, carrying the repeal note | 56 |
| Headings in one language only | SECOND PART has no Arabic; the Preliminary Chapter has no English; a topic on page 81 has no English | the Second Part's Arabic title and an English label for the Preliminary Chapter supplied and logged; the page-81 topic left without English and logged | 3 |

Article 145 shows why a cleaned corpus matters for retrieval: the source reads
"نصرف أثر العقد" (a non-word), so an exact search for "ينصرف أثر العقد" finds
nothing. The broken ligatures are worse: a naive
extraction turns "المرتهن" (mortgagee/pledgee), the key term of the
security-rights chapters, into "المرن" and its variants in 11 articles.

## Verification

* **87 unit, corpus and golden tests** (`pytest`, under a second) and one end-to-end
  test (`pytest -m slow`) that rebuilds from the PDF and requires byte-identical
  output.
* **Golden articles**: 18 articles on 8 pages (1, 7, 16, 57, 126, 147, 160, 164)
  were compared word for word with the rendered pages in both languages; Articles
  519 and 1060 were checked on pages 68 and 154 to confirm their defects are in the
  source, not the extractor. See `tests/golden/README.md`.
* **Corpus invariants** checked on every run: all numbers present once, repealed set
  exact, both languages present for every in-force article, no Latin letters in
  Arabic text and no Arabic in English, balanced brackets, no "�" left,
  Arabic/English length ratio between 0.35 and 1.6 except the flagged articles,
  every correction rule used at least once and no trace of a corrected form left.

## Known issues

* **More typos almost certainly remain.** Corrections were found by investigating
  flagged words and odd statistics, not by proofreading all 1,149 articles against
  an official copy. Examples left as printed: "الزم" for "ألزم" (Art. 443), "أن لم"
  for "إن لم" (Art. 226). Search normalisation (hamza, alef maqsura, taa marbuta,
  diacritics) absorbs many of these for retrieval.
* **Four articles carry `source_notes`** (519, 970, 1022, 1060). The API should show
  the note beside any answer that cites them, and the evaluation set should tag or
  avoid them.
* **The English translation can be older than the Arabic.** Article 970's Arabic
  includes later rules on state and public-sector property that the English lacks.
  Answers should quote the Arabic; the English is a convenience.
* **Cross-references** cover explicit numbers only ("المادة ٤٤٠", "Article 914");
  "the preceding article" is not resolved.
* **Dates** keep the order the page shows (for example "١٩٥٦/١١/٣").

## Implications for the next phases

* Index one article per chunk with `path_ar` prepended; run BM25 over
  `text_ar_norm`; always display `text_ar`.
* Include evaluation questions whose answers depend on corrected words (mortgage
  and pledge articles 1039–1126 use "المرتهن"). An ablation of raw `pdftotext` text
  against this corpus on Recall@5 would quantify what the cleaning is worth.
* Track `data/raw` and `data/corpus` with DVC; the checksum in the report pins the
  PDF version, and `pytest -m slow` can run in CI wherever the data is pulled.

## Adding a correction

1. Find the word in the corpus and check it against the rendered page and the
   English text.
2. Add a row to `data/corrections.csv` with the evidence in `note`. Rules match
   whole words; if the wrong form is also a real word, include enough neighbouring
   words to make the match unique (as with "ويوجه عام").
3. Rebuild and run `pytest`: the tests fail if the rule matches nothing or leaves
   the wrong form behind. If a golden article changes, recheck it against its page
   before running `python tests/golden/make_golden.py`.
