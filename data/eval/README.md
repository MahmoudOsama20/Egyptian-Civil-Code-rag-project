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
