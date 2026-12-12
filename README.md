# Egyptian Civil Code RAG

Arabic legal question answering over the Egyptian Civil Code (Law 131 of 1948),
built as the Track B (LLM/RAG) final project of the ITI × MLOps MENA course.

**Status:** Phase 1A done: the source PDF is turned into a clean, tested,
bilingual corpus of all 1,149 articles. Retrieval, serving and the MLOps stack
come next (see the project plan).

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and the source PDF at
`data/raw/Egyptian Civil Code.pdf`. uv installs Python 3.12 and the exact
package versions pinned in `uv.lock`.

```bash
uv python install 3.12
uv sync --extra dev

uv run civilrag-extract   # PDF -> data/corpus/ (about 25 s)
uv run pytest             # unit, corpus and golden tests (about 1 s)
uv run pytest -m slow     # rebuild from the PDF and compare byte for byte
uv run ruff check src tests

uv run python scripts/eval_retrieval.py --show-misses --write-report   # score search on data/eval/dev_v0.jsonl
uv run python scripts/eval_retrieval.py --embedders bge-m3 --write-report   # add embeddings + hybrid (downloads the model)
```

Without uv: create a virtual environment with Python 3.10+, then
`pip install -e ".[dev]"` and run the same commands without `uv run`.

## What the extractor produces

| File | Contents |
|---|---|
| `data/corpus/articles.jsonl` | one record per article, 1,149 records (1,093 in force, 56 repealed) |
| `data/corpus/issuance_law.jsonl` | the promulgation law printed above Article 1 (Arabic only) |
| `data/corpus/extraction_report.json` | counts, source checksum, every correction and fix applied, warnings |

Each article record carries the Arabic and English text (whole and by
paragraph), its place in the code (`path_ar`, `path_en`), a normalised Arabic
field for keyword search (`text_ar_norm`), explicit cross-references, repeal
status, a citation string, and `source_notes` for the few articles whose source
text is known to be defective.

## How the data is kept honest

* `data/corrections.csv`: reviewed word-level fixes, one row each, with the
  evidence in the `note` column. Nothing is corrected silently: every
  substitution is counted per article and in the report.
* `data/source_issues.json`: reviewed fixes the PDF needs at article level
  (misplaced paragraphs) and flags for text that cannot be repaired from the PDF
  alone.
* `tests/golden/`: articles compared by eye with the rendered PDF pages.

The full write-up is in [reports/extraction.md](reports/extraction.md).

## Layout

```
src/civilrag/extract/   PDF -> corpus: glyphs, layout, normalize, segment, schema, build
src/civilrag/retrieval/ article lookup router, BM25, embeddings, hybrid (RRF), metrics
scripts/                evaluation scripts
data/eval/              dev questions with gold articles, and out-of-scope questions
data/raw/               source PDF (to be tracked by DVC)
data/corpus/            built corpus (to be tracked by DVC)
data/corrections.csv    reviewed word fixes
data/source_issues.json reviewed article-level fixes and flags
tests/                  unit, corpus, golden and end-to-end tests
reports/                write-ups
```
