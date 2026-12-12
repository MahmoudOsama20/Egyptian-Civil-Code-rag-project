# Retrieval results

Question file: `data/eval/dev_v0.jsonl` (20 questions). With 20 questions, one question is 5 points of Recall, so a one-question difference is noise.

Recall@k counts the share of a question's gold articles in the top k; Hit@k counts a question as found when any one gold article is there. The *search only* rows leave out questions the article lookup router answered, so they measure search alone; compare search changes on those rows.

## Embedding models

| Key | Model | Dimensions | Time to embed all articles on this CPU |
|---|---|---|---|
| bge-m3 | `BAAI/bge-m3` | 1024 | 300 s (cache) |
| e5-large | `intfloat/multilingual-e5-large` | 1024 | 376 s (cache) |
| qwen3-0.6b | `Qwen/Qwen3-Embedding-0.6B` | 1024 | 1710 s (cache) |

Hybrid rows fuse BM25 (stem) with the dense model by Reciprocal Rank Fusion, k = 60, top 50 from each side.

## Overall

| Pipeline | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| BM25 plain + router | 20 | 0.30 | 0.50 | 0.50 | 0.30 | 0.50 | 0.50 | 0.38 |
| BM25 plain, search only | 17 | 0.18 | 0.41 | 0.41 | 0.18 | 0.41 | 0.41 | 0.27 |
| BM25 stem + router | 20 | 0.30 | 0.50 | 0.55 | 0.30 | 0.50 | 0.55 | 0.39 |
| BM25 stem, search only | 17 | 0.18 | 0.41 | 0.47 | 0.18 | 0.41 | 0.47 | 0.28 |
| bge-m3 dense + router | 20 | 0.60 | 0.90 | 0.93 | 0.60 | 0.90 | 0.95 | 0.73 |
| bge-m3 dense, search only | 17 | 0.53 | 0.88 | 0.92 | 0.53 | 0.88 | 0.94 | 0.68 |
| BM25 stem + bge-m3 (RRF) + router | 20 | 0.50 | 0.72 | 0.77 | 0.50 | 0.75 | 0.80 | 0.61 |
| BM25 stem + bge-m3 (RRF), search only | 17 | 0.41 | 0.67 | 0.73 | 0.41 | 0.71 | 0.76 | 0.54 |
| e5-large dense + router | 20 | 0.60 | 0.87 | 0.91 | 0.60 | 0.90 | 0.95 | 0.72 |
| e5-large dense, search only | 17 | 0.53 | 0.84 | 0.89 | 0.53 | 0.88 | 0.94 | 0.67 |
| BM25 stem + e5-large (RRF) + router | 20 | 0.45 | 0.72 | 0.82 | 0.45 | 0.75 | 0.85 | 0.56 |
| BM25 stem + e5-large (RRF), search only | 17 | 0.35 | 0.67 | 0.78 | 0.35 | 0.71 | 0.82 | 0.48 |
| qwen3-0.6b dense + router | 20 | 0.60 | 0.82 | 0.95 | 0.60 | 0.85 | 0.95 | 0.69 |
| qwen3-0.6b dense, search only | 17 | 0.53 | 0.78 | 0.94 | 0.53 | 0.82 | 0.94 | 0.63 |
| BM25 stem + qwen3-0.6b (RRF) + router | 20 | 0.45 | 0.72 | 0.77 | 0.45 | 0.75 | 0.80 | 0.56 |
| BM25 stem + qwen3-0.6b (RRF), search only | 17 | 0.35 | 0.67 | 0.73 | 0.35 | 0.71 | 0.76 | 0.48 |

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

### bge-m3 dense + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 3 | 0.00 | 0.33 | 0.56 | 0.00 | 0.33 | 0.67 | 0.12 |
| legal_terms | 7 | 0.86 | 1.00 | 1.00 | 0.86 | 1.00 | 1.00 | 0.89 |
| plain | 7 | 0.43 | 1.00 | 1.00 | 0.43 | 1.00 | 1.00 | 0.71 |

### BM25 stem + bge-m3 (RRF) + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 3 | 0.33 | 0.44 | 0.44 | 0.33 | 0.67 | 0.67 | 0.50 |
| legal_terms | 7 | 0.71 | 0.86 | 0.86 | 0.71 | 0.86 | 0.86 | 0.79 |
| plain | 7 | 0.14 | 0.57 | 0.71 | 0.14 | 0.57 | 0.71 | 0.30 |

### e5-large dense + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 3 | 0.00 | 0.11 | 0.39 | 0.00 | 0.33 | 0.67 | 0.15 |
| legal_terms | 7 | 0.71 | 1.00 | 1.00 | 0.71 | 1.00 | 1.00 | 0.83 |
| plain | 7 | 0.57 | 1.00 | 1.00 | 0.57 | 1.00 | 1.00 | 0.72 |

### BM25 stem + e5-large (RRF) + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 3 | 0.00 | 0.44 | 0.44 | 0.00 | 0.67 | 0.67 | 0.22 |
| legal_terms | 7 | 0.71 | 0.86 | 1.00 | 0.71 | 0.86 | 1.00 | 0.80 |
| plain | 7 | 0.14 | 0.57 | 0.71 | 0.14 | 0.57 | 0.71 | 0.27 |

### qwen3-0.6b dense + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 3 | 0.00 | 0.11 | 0.67 | 0.00 | 0.33 | 0.67 | 0.12 |
| legal_terms | 7 | 0.86 | 1.00 | 1.00 | 0.86 | 1.00 | 1.00 | 0.93 |
| plain | 7 | 0.43 | 0.86 | 1.00 | 0.43 | 0.86 | 1.00 | 0.56 |

### BM25 stem + qwen3-0.6b (RRF) + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 3 | 0.00 | 0.44 | 0.44 | 0.00 | 0.67 | 0.67 | 0.28 |
| legal_terms | 7 | 0.86 | 0.86 | 1.00 | 0.86 | 0.86 | 1.00 | 0.88 |
| plain | 7 | 0.00 | 0.57 | 0.57 | 0.00 | 0.57 | 0.57 | 0.18 |
