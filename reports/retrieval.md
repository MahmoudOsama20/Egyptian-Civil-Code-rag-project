# Retrieval results

Question file: `data/eval/dev_v0.jsonl` (20 questions). With 20 questions, one question is 5 points of Recall, so a one-question difference is noise.

Recall@k counts the share of a question's gold articles in the top k; Hit@k counts a question as found when any one gold article is there. The *search only* rows leave out questions the article lookup router answered, so they measure search alone; compare later search changes on those rows.

## Overall

| Pipeline | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| BM25 plain + router | 20 | 0.30 | 0.50 | 0.50 | 0.30 | 0.50 | 0.50 | 0.38 |
| BM25 plain, search only | 17 | 0.18 | 0.41 | 0.41 | 0.18 | 0.41 | 0.41 | 0.27 |
| BM25 stem + router | 20 | 0.30 | 0.50 | 0.55 | 0.30 | 0.50 | 0.55 | 0.39 |
| BM25 stem, search only | 17 | 0.18 | 0.41 | 0.47 | 0.18 | 0.41 | 0.47 | 0.28 |

## By question type

### BM25 plain + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 3 | 0.00 | 0.33 | 0.33 | 0.00 | 0.33 | 0.33 | 0.17 |
| legal_terms | 7 | 0.43 | 0.86 | 0.86 | 0.43 | 0.86 | 0.86 | 0.58 |
| plain | 7 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### BM25 stem + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 3 | 0.00 | 0.33 | 0.33 | 0.00 | 0.33 | 0.33 | 0.17 |
| legal_terms | 7 | 0.43 | 0.71 | 0.86 | 0.43 | 0.71 | 0.86 | 0.56 |
| plain | 7 | 0.00 | 0.14 | 0.14 | 0.00 | 0.14 | 0.14 | 0.05 |
