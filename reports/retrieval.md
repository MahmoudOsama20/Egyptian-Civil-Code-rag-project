# Retrieval results

Question file: `data/eval/dev_v1.jsonl` (39 questions). With 39 questions, one question is 3 points of Recall@k, so treat a one- or two-question difference as noise.

Recall@k counts the share of a question's gold articles in the top k; Hit@k counts a question as found when any one gold article is there. The *search only* rows leave out questions the article lookup router answered, so they measure search alone; compare search changes on those rows.

## Embedding models

| Key | Model | Dimensions | Time to embed all articles on this CPU |
|---|---|---|---|
| bge-m3 | `BAAI/bge-m3` | 1024 | 300 s (cache) |

Hybrid rows fuse BM25 (stem) with the dense model by Reciprocal Rank Fusion, k = 60, top 50 from each side.

## Reranker

`BAAI/bge-reranker-v2-m3` reorders the first-stage candidates. Time is the reranking alone, per question that used search, on this CPU.

| First stage | Candidates | Mean s | p95 s | Questions |
|---|---|---|---|---|
| bge-m3 dense | 10 | 4.03 | 5.73 | 36 |
| bge-m3 dense | 20 | 6.74 | 9.25 | 36 |
| bge-m3 dense | 30 | 11.15 | 15.03 | 36 |
| BM25 stem + bge-m3 (RRF) | 10 | 3.86 | 5.18 | 36 |
| BM25 stem + bge-m3 (RRF) | 20 | 6.60 | 8.84 | 36 |
| BM25 stem + bge-m3 (RRF) | 30 | 9.02 | 11.77 | 36 |

## Overall

| Pipeline | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| BM25 stem + router | 39 | 0.23 | 0.37 | 0.42 | 0.26 | 0.38 | 0.46 | 0.32 |
| BM25 stem, search only | 36 | 0.17 | 0.32 | 0.38 | 0.19 | 0.33 | 0.42 | 0.26 |
| bge-m3 dense + router | 39 | 0.36 | 0.59 | 0.62 | 0.38 | 0.62 | 0.67 | 0.49 |
| bge-m3 dense, search only | 36 | 0.31 | 0.56 | 0.59 | 0.33 | 0.58 | 0.64 | 0.44 |
| BM25 stem + bge-m3 (RRF) + router | 39 | 0.35 | 0.52 | 0.56 | 0.38 | 0.56 | 0.62 | 0.46 |
| BM25 stem + bge-m3 (RRF), search only | 36 | 0.29 | 0.48 | 0.52 | 0.33 | 0.53 | 0.58 | 0.42 |
| bge-m3 dense → rerank top 10 + router | 39 | 0.34 | 0.56 | 0.62 | 0.38 | 0.59 | 0.67 | 0.49 |
| bge-m3 dense → rerank top 10, search only | 36 | 0.29 | 0.52 | 0.59 | 0.33 | 0.56 | 0.64 | 0.44 |
| bge-m3 dense → rerank top 20 + router | 39 | 0.34 | 0.58 | 0.62 | 0.38 | 0.59 | 0.64 | 0.49 |
| bge-m3 dense → rerank top 20, search only | 36 | 0.29 | 0.54 | 0.58 | 0.33 | 0.56 | 0.61 | 0.44 |
| bge-m3 dense → rerank top 30 + router | 39 | 0.34 | 0.60 | 0.64 | 0.38 | 0.62 | 0.67 | 0.49 |
| bge-m3 dense → rerank top 30, search only | 36 | 0.29 | 0.57 | 0.61 | 0.33 | 0.58 | 0.64 | 0.45 |
| BM25 stem + bge-m3 (RRF) → rerank top 10 + router | 39 | 0.37 | 0.53 | 0.56 | 0.41 | 0.59 | 0.62 | 0.49 |
| BM25 stem + bge-m3 (RRF) → rerank top 10, search only | 36 | 0.31 | 0.50 | 0.52 | 0.36 | 0.56 | 0.58 | 0.45 |
| BM25 stem + bge-m3 (RRF) → rerank top 20 + router | 39 | 0.37 | 0.59 | 0.62 | 0.41 | 0.62 | 0.67 | 0.50 |
| BM25 stem + bge-m3 (RRF) → rerank top 20, search only | 36 | 0.31 | 0.55 | 0.59 | 0.36 | 0.58 | 0.64 | 0.46 |
| BM25 stem + bge-m3 (RRF) → rerank top 30 + router | 39 | 0.34 | 0.59 | 0.63 | 0.38 | 0.62 | 0.67 | 0.49 |
| BM25 stem + bge-m3 (RRF) → rerank top 30, search only | 36 | 0.29 | 0.56 | 0.60 | 0.33 | 0.58 | 0.64 | 0.45 |

## By question type

### BM25 stem + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 7 | 0.00 | 0.21 | 0.21 | 0.00 | 0.29 | 0.29 | 0.12 |
| legal_terms | 8 | 0.38 | 0.62 | 0.75 | 0.38 | 0.62 | 0.75 | 0.49 |
| plain | 21 | 0.14 | 0.24 | 0.29 | 0.19 | 0.24 | 0.33 | 0.22 |

### bge-m3 dense + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 7 | 0.00 | 0.21 | 0.31 | 0.00 | 0.29 | 0.43 | 0.08 |
| legal_terms | 8 | 0.75 | 0.88 | 0.94 | 0.75 | 0.88 | 1.00 | 0.80 |
| plain | 21 | 0.24 | 0.55 | 0.55 | 0.29 | 0.57 | 0.57 | 0.43 |

### BM25 stem + bge-m3 (RRF) + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 7 | 0.21 | 0.33 | 0.33 | 0.29 | 0.43 | 0.43 | 0.36 |
| legal_terms | 8 | 0.62 | 0.75 | 0.75 | 0.62 | 0.75 | 0.75 | 0.69 |
| plain | 21 | 0.19 | 0.43 | 0.50 | 0.24 | 0.48 | 0.57 | 0.33 |

### bge-m3 dense → rerank top 10 + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 7 | 0.05 | 0.31 | 0.31 | 0.14 | 0.43 | 0.43 | 0.26 |
| legal_terms | 8 | 0.75 | 0.75 | 0.94 | 0.75 | 0.75 | 1.00 | 0.79 |
| plain | 21 | 0.19 | 0.50 | 0.55 | 0.24 | 0.52 | 0.57 | 0.37 |

### bge-m3 dense → rerank top 20 + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 7 | 0.05 | 0.43 | 0.43 | 0.14 | 0.43 | 0.43 | 0.29 |
| legal_terms | 8 | 0.75 | 0.75 | 0.88 | 0.75 | 0.75 | 0.88 | 0.77 |
| plain | 21 | 0.19 | 0.50 | 0.52 | 0.24 | 0.52 | 0.57 | 0.37 |

### bge-m3 dense → rerank top 30 + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 7 | 0.05 | 0.43 | 0.43 | 0.14 | 0.43 | 0.43 | 0.29 |
| legal_terms | 8 | 0.75 | 0.75 | 0.88 | 0.75 | 0.75 | 0.88 | 0.77 |
| plain | 21 | 0.19 | 0.55 | 0.57 | 0.24 | 0.57 | 0.62 | 0.39 |

### BM25 stem + bge-m3 (RRF) → rerank top 10 + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 7 | 0.05 | 0.33 | 0.33 | 0.14 | 0.43 | 0.43 | 0.29 |
| legal_terms | 8 | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 |
| plain | 21 | 0.24 | 0.45 | 0.50 | 0.29 | 0.52 | 0.57 | 0.38 |

### BM25 stem + bge-m3 (RRF) → rerank top 20 + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 7 | 0.05 | 0.33 | 0.33 | 0.14 | 0.43 | 0.43 | 0.29 |
| legal_terms | 8 | 0.75 | 0.88 | 0.88 | 0.75 | 0.88 | 0.88 | 0.78 |
| plain | 21 | 0.24 | 0.50 | 0.57 | 0.29 | 0.52 | 0.62 | 0.39 |

### BM25 stem + bge-m3 (RRF) → rerank top 30 + router, by question type

| Question type | n | Recall@1 | Recall@5 | Recall@10 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|---|---|
| article_number | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| colloquial | 7 | 0.05 | 0.38 | 0.38 | 0.14 | 0.43 | 0.43 | 0.29 |
| legal_terms | 8 | 0.75 | 0.75 | 0.88 | 0.75 | 0.75 | 0.88 | 0.77 |
| plain | 21 | 0.19 | 0.55 | 0.57 | 0.24 | 0.57 | 0.62 | 0.38 |
