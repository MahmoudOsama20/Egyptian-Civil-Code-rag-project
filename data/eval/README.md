# Evaluation questions

`dev_v0.jsonl` holds the first 20 dev questions, one JSON object per line:

```json
{"id": "q01", "type": "article_number", "question": "ماذا تنص المادة ١٤٧؟", "gold_articles": [147]}
```

- `type`: `article_number`, `legal_terms`, `plain` or `colloquial`.
- `gold_articles`: the article numbers that answer the question (at least one).
- Write each question from a real situation before rereading the article, so it does not copy the article's wording.

Check a file and score it with `uv run python scripts/eval_retrieval.py`.

`out_of_scope_v0.jsonl` holds questions the Civil Code does not answer (criminal penalties, company registration).
They have no gold articles, so `eval_retrieval.py` does not read them; step 6 uses them to check that the system declines.

## Version 1 (step 4)

| File | Questions | Use |
|---|---|---|
| `dev_v1.jsonl` | 39 (the 20 of v0 plus 19 from the web) | tuning and comparing pipelines |
| `test_v1.jsonl` | 21 (19 from the web, 2 article-number) | held out: score only at a release, with `--allow-test` |
| `out_of_scope_v1.jsonl` | 17, each marked `dev` or `test` | abstention checks in step 6 |

Web questions are real questions people asked on Egyptian lawyer Q&A sites and in newspaper reader-question
columns, rewritten in our own words without names or personal details. `source` keeps the page each one came from.

- `origin`: `web`, `drafted` (written by Claude) or `human` (written by the project owner).
- `confidence`: `high` when the gold article plainly answers the question; `check` when a lawyer should confirm
  the gold set (the answer may also depend on another law, or another article may fit better).
- `test_v1.sha256` freezes the test file; `tests/test_eval_sets.py` fails if it changes.

The gold labels are a non-lawyer's reading of the code. Have a lawyer review the `check` items before step 8.
