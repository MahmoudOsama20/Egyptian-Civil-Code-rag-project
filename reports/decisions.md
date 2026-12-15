# Decision log

One entry per decision that changes the pipeline: what was compared, the numbers, and what was chosen.
Numbers are "search only" rows (questions the article-number router did not answer).

## Step 3: which retriever (2026-12-12)

Question set: `dev_v0` (17 search questions; one question = 6 points).

| Pipeline | Recall@5 | MRR@10 |
|---|---|---|
| BM25 (stemmed) | 0.41 | 0.28 |
| BGE-M3 dense | **0.88** | **0.68** |
| multilingual-e5-large dense | 0.84 | 0.67 |
| Qwen3-Embedding-0.6B dense | 0.78 | 0.63 |
| BM25 + BGE-M3 (RRF, k = 60) | 0.67 | 0.54 |

Chosen: **BGE-M3 dense**. The three embedders are within noise of each other; BGE-M3 was best on both metrics,
handles long inputs and shares a family with the reranker. Fusion with BM25 lost to dense alone for all three
embedders: on everyday wording BM25 mostly adds wrong articles.

## Step 4: reranker (2026-12-13)

Question set: `dev_v1` (36 search questions, 19 of them real questions from the web; one question = 3 points).
The new set is harder: BM25 Hit@5 fell from 0.41 to 0.33.

| Pipeline | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Rerank s / question (mean, p95) |
|---|---|---|---|---|---|
| BM25 (stemmed) | 0.19 | 0.33 | 0.42 | 0.26 | – |
| BGE-M3 dense | 0.33 | **0.58** | 0.64 | 0.44 | – |
| BM25 + BGE-M3 (RRF) | 0.33 | 0.53 | 0.58 | 0.42 | – |
| BGE-M3 → rerank top 10 | 0.33 | 0.56 | 0.64 | 0.44 | 4.0, 5.7 |
| BGE-M3 → rerank top 20 | 0.33 | 0.56 | 0.61 | 0.44 | 6.7, 9.3 |
| BGE-M3 → rerank top 30 | 0.33 | 0.58 | 0.64 | 0.45 | 11.2, 15.0 |
| BM25 + BGE-M3 (RRF) → rerank top 20 | 0.36 | 0.58 | 0.64 | 0.46 | 6.6, 8.8 |

Chosen: **no reranker**. The roadmap rule was to keep it only if it gains more than one question; the best
reranked row gains one question at Hit@1 and none at Hit@5, at 4–15 s per question on the laptop CPU.
Hybrid is still below dense alone, so the step 3 choice stands. The reranker code stays: in step 6 its score
will be tested as an abstention signal.

What the misses show (read from `--show-misses`): in most misses the retriever lands in the right chapter but
returns a neighbouring article (prescription questions get articles 375–388 instead of 374; tort questions get
221–225, how damages are assessed, instead of 163). Colloquial questions are the weakest type (Hit@5 0.43 at
best). Two levers to test next, both cheaper than a cross-encoder:

1. **Query rewriting** (step 5, once a local model runs): turn the everyday question into legal terms before
   searching, or embed a hypothetical answer instead of the question (HyDE, Gao et al. 2022).
2. **Neighbour expansion**: also pass the articles next to each hit, since Civil Code articles in one section
   are read together.

Several of these misses are on `check` items, where another article may also be a correct answer. The gold
labels must not be changed to fit the retriever; they go to the lawyer review before step 8.

## Step 5: answer model and prompt (2026-12-13)

Question set: `dev_v1` (39 in scope) plus 9 dev out-of-scope questions. Reviewed by reading every answer
against its articles; details in `reports/generation_review.md`.

| Run | Setting | Result |
|---|---|---|
| 1 | qwen3:4b, prompt v1, thinking off | valid JSON 100%; of 32 answers 12 correct, 8 partly, 12 wrong; 7 safe abstentions; 7/9 out-of-scope declined; mean 4.9 s |
| 2 | qwen3:4b, prompt v2 (quote first), thinking off | worse: bare "لا" answers and wrong abstentions; stopped at question 29 |
| 3 | qwen3:4b, prompt v1, thinking on | about 160 s per answer, replies cut off at the token cap; stopped after 2 |

Chosen for development: **qwen3:4b, prompt v1, thinking off**. qwen3.5:4b (3.3-4.0 GB) was not tried because
it does not fit the 4 GB GPU; even qwen3:4b runs about 26% on the CPU. Answer quality is the open problem and
is decided by a model bake-off on a larger GPU, not on the laptop.

## Step 6: answer checks (2026-12-15)

Following citation-checking work such as ALCE (Gao et al. 2023), every answer now passes through
`src/civilrag/generate/guard.py` before it is shown:

1. A citation the model was not shown is removed; an article number named in the text but not shown is logged.
2. A quoted passage that does not appear in the shown articles is logged.
3. The system answers "not covered" when the model declines, when no valid citation is left, when the reply
   could not be parsed, or when the best search score is below `abstention.abstain_below`.
4. A cited article with a defect in the source PDF (519, 970, 1022, 1060) carries a warning.

**Threshold: 0.51** (`scripts/tune_abstention.py`, search only, dev questions). It sits in a gap between
scores: it declines 4 of 9 out-of-scope and 1 of 36 in-scope questions. The script's own pick, 0.524, sat on
a question's score and declined 2 more in-scope questions to catch 2 more out-of-scope ones, which the
no-citation rule already declines. The reranker score was not used: it gave no gain in step 4 and costs
4-15 s per question.

Result (run 4, checks live, details in `reports/generation_review.md`):

| | Run 1, no checks | Run 4, checks live |
|---|---|---|
| Answers citing a gold article | 0.47 | 0.75 |
| Citation precision | 0.37 | 0.57 |
| Answers citing an article not shown | 0 | 0 |
| Out-of-scope declined | 7/9 | 8/9 |
| Correct / wrong among answers shown | 38% / 38% | 50% / 30% |
| In-scope questions answered | 0.82 | 0.51 |

The roadmap's "done when" holds: no shown answer cites an article outside the retrieved set, and at least
4 of 5 out-of-scope questions are declined. The price is coverage: half of the in-scope questions now get
"not covered", mostly because the model replies with a bare "لا", which no check can turn into an answer.

Also in this step: the scripts check that Ollama is up before starting and stop after 3 failed calls in a
row, so a stopped server can no longer produce a run of fake declines.

Open:

- The 6 wrong answers all cite a real, shown article. Only a stronger model fixes them: the model bake-off on
  a larger GPU after step 7.
- The bare "لا" replies (13 of 48) are the main cost to coverage; also for the bake-off.
- The corpus does not record later court rulings: article 502(هـ) was partly struck down in 2021 (see d35 in
  the review). For the lawyer review before step 8.
- The low-score check runs after the model, so it saves no time. In step 7 it moves before the model call,
  where API latency matters.

