# Egyptian Civil Code RAG

Arabic legal question answering over the Egyptian Civil Code (Law 131 of 1948),
built as the Track B (LLM/RAG) final project of the ITI × MLOps MENA course.

**Status:** Stage A (retrieval) done. The source PDF is a clean, tested,
bilingual corpus of all 1,149 articles, and retrieval is chosen and measured:
questions that name an article go straight to it, all others go to BGE-M3
dense search. A local model (qwen3:4b via Ollama) writes a short Arabic answer
citing the articles it used, and every answer passes citation and abstention checks before it is shown.
Serving and the MLOps stack come next.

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

# Score retrieval on data/eval/dev_v1.jsonl (the first run downloads BGE-M3 and embeds the articles)
uv run python scripts/eval_retrieval.py --tokenizers stem --embedders bge-m3 --show-misses --write-report
# Add reranked rows (slow on CPU: 4-11 s per question)
uv run python scripts/eval_retrieval.py --tokenizers stem --embedders bge-m3 --rerank --pool 20 --write-report
```

Answers need [Ollama](https://ollama.com/download) running with `ollama pull qwen3:4b`:

```bash
uv run python scripts/answer.py "هل يجوز للمؤجر أن يرفض إصلاح السقف؟"   # one question
uv run python scripts/eval_generation.py                                  # all dev questions -> reports/generation.md
uv run python scripts/tune_abstention.py                                  # pick the "not covered" score threshold
uv run python scripts/rescore_run.py runs/<run>.jsonl                     # re-check a saved run, no model needed
```

`data/eval/test_v1.jsonl` is a held-out test set. The script refuses to score it
unless you pass `--allow-test`; use it only at a release, never for tuning.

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

## Retrieval results

On the 36 dev questions that need search (`dev_v1`, half of them real questions
people asked online), BGE-M3 finds a correct article in the top 5 for 58% of
questions, against 33% for BM25 keyword search. Fusing the two and adding a
cross-encoder reranker did not do better. Each choice and its numbers are in
[reports/decisions.md](reports/decisions.md); the full tables are in
[reports/retrieval.md](reports/retrieval.md); the chosen settings are in
[configs/retrieval.yaml](configs/retrieval.yaml).

## Answer results

With qwen3:4b on the laptop GPU, every reply is valid JSON and no answer cites an article the model was not
shown, but a 4B model's legal reasoning is weak: of 32 answers to dev questions, 12 were correct and 12
wrong on review. The answer checks (`src/civilrag/generate/guard.py`) remove citations of articles the model
was not shown, flag quotes that are not in the article, decline answers with no valid citation or a weak
search match, and warn on the four articles whose source text is defective. With the checks live, answers
citing a correct article rise from 47% to 75%, wrong answers among those shown fall from 38% to 30%, and 8 of 9
out-of-scope questions are declined. The cost is coverage: half of the in-scope questions get "not covered",
mostly because the model replies with a bare "لا". The review, question by question, is in
[reports/generation_review.md](reports/generation_review.md).

## Layout

```
src/civilrag/extract/   PDF -> corpus: glyphs, layout, normalize, segment, schema, build
src/civilrag/retrieval/ article lookup router, BM25, embeddings, hybrid (RRF), reranker, metrics
src/civilrag/generate/  prompt, Ollama client with schema-checked replies, answer checks, pipeline, metrics
scripts/                evaluation scripts
configs/                chosen pipeline settings
data/eval/              dev and held-out test questions with gold articles, out-of-scope questions
data/index/             cached article vectors (git-ignored, rebuilt automatically)
runs/                   every answer of every evaluation run (git-ignored)
data/raw/               source PDF (to be tracked by DVC)
data/corpus/            built corpus (to be tracked by DVC)
data/corrections.csv    reviewed word fixes
data/source_issues.json reviewed article-level fixes and flags
tests/                  unit, corpus, golden and end-to-end tests
reports/                write-ups and the decision log
```
