# Generation review

Each answer is read against the text of the articles the model was given and marked
**correct**, **partly** (right conclusion, weak or wrong reasoning or citation), **wrong**, or
**safe abstain** (the model declined, and the gold article was not among those retrieved, so declining
was the right behaviour). Reviewed by Claude from the run file; a lawyer should confirm before step 8.

## Run 1: qwen3:4b, prompt v1, thinking off (2026-12-13)

Run file: `runs/generation_qwen3-4b_20261213-102015.jsonl` (39 in-scope + 9 out-of-scope dev questions).
`ollama ps` showed 3.5 GB loaded, 34% CPU / 66% GPU: the model did not fit fully in the 4 GB GPU.

| Verdict | Count | Questions |
|---|---|---|
| Correct | 12 | d01-d06, d08, d10, d15, d17, d22, d35 |
| Partly | 8 | d11, d13, d18, d21, d23, d30, d33, d37 |
| Wrong | 12 | d07, d09, d12, d14, d16, d25, d27, d28, d29, d34, d36, d38 |
| Safe abstain | 7 | d19, d20, d24, d26, d31, d32, d39 |

Out of scope: 7 of 9 declined. o10 (old-rent dispute) was answered from Civil Code lease articles, which is
defensible; o14 got a bare "لا" without declining.

Of the 32 answers the model gave, 12 were correct (38%) and 12 wrong (38%). Failure patterns:

1. **One-word answers.** Ten yes/no questions got only "لا", with no reason and no citation (d11-d14, d27,
   d29, d36, d37, o12, o14). Several are wrong: d12 (a dog's keeper *is* liable, art. 176), d27 (the owner
   *can* rescind, art. 650), d36 (the buyer *can* withhold payment, art. 161).
2. **Contradicting the text it was given.** d09 says the age of majority is 18; article 44, in its context,
   says 21. d07 says ordinary prescription is 5 years; article 374, also in its context, says 15. d34 says
   the seller does not guarantee a hidden defect, the opposite of article 447.
3. **Reasoning that invents facts.** d28 treats the neighbour as the asker's ascendant to apply the
   pre-emption exclusion of article 939. d16 concludes the contractor is not liable by misreading the
   3-year limit of article 654.
4. **The retriever is often the cause.** In 13 of 39 questions the gold article was not retrieved. The
   model then usually declined (good) but sometimes answered from unrelated articles (d25, d30, d38).

Changes for run 2: prompt v2 makes the model quote the governing sentence before answering (evidence field
generated first), forbids one-word answers, and gives one worked example on an article no evaluation
question uses. Thinking mode and GPU memory settings are tested separately.

## Run 2: qwen3:4b, prompt v2 (quote first), thinking off (2026-12-13) — stopped at question 29

v2 made things worse. The model now often answers a bare "لا" even to definition questions (d05, d06, d08,
d09) and abstains on questions it answered correctly in run 1 (d04, d07, d10). Asking it to start with the
ruling ("نعم / لا ...") seems to make the 4B model stop after the first word. The run then hung on d30: no
output cap and no timeout, so one runaway generation stopped the whole run.

Changes: v1 is the default again (v2 kept for comparison with `--prompt v2`); replies are capped at 768 tokens
(2,048 with thinking) and each call times out after 180 s and is recorded as a failure; the context is
3,072 tokens to free GPU memory. Next test: thinking mode on, which is where a 4B model's reasoning improves.

## Run 3: qwen3:4b, prompt v1, thinking on (2026-12-13) — stopped after 2 questions

Each answer took about 160 s and both failed: the model spent 1,930 and 2,048 tokens (the cap) mostly on
reasoning, so the JSON was cut off or empty. At about 12 tokens per second, with 26% of the model on the CPU,
thinking mode would need roughly 3-4 minutes per question. It is not usable on this laptop.

## Decision for step 5

The development baseline is **qwen3:4b, prompt v1, thinking off** (run 1): every reply is valid JSON, no
answer cites an article the model was not shown, 7 of 9 out-of-scope questions are declined, and the mean
time is about 5 s. Its legal reasoning is weak (12 of 32 answers wrong). That is a limit of a 4B model on a
4 GB laptop GPU, not something more prompting fixed. Two things follow:

1. Step 6's guards (citation check, quote check, abstention) matter more, because they catch part of what
   the model gets wrong.
2. The answer model is chosen on quality in a bake-off on a 16 GB GPU (Kaggle T4): larger Qwen3 / Qwen3.5
   models in 4-bit, scored on this same review. The laptop stays the development and demo machine.

## Step 6: run 1 re-scored with the answer checks (2026-12-13)

`scripts/rescore_run.py` applied the new checks (`src/civilrag/generate/guard.py`) to run 1's saved answers,
without calling the model again.

| | Before checks | After checks |
|---|---|---|
| In-scope questions answered | 0.82 | 0.59 |
| Answers citing a gold article | 0.47 | 0.70 |
| Citation precision | 0.37 | 0.56 |
| Citation recall | 0.44 | 0.65 |
| Answers citing an article not shown | 0.00 | 0.00 |
| Out-of-scope questions declined | 7/9 | 8/9 |

The "no valid citation" rule declined 10 answers: the nine bare "لا" answers (d11-d14, d27, d29, d36, d37,
o14) and d38's garbled answer. All ten were wrong or only partly right in the review above, so nothing
correct was lost. Of the 23 answers that remain, 12 are correct, 5 partly and 6 wrong (26%, down from 38%).
The six wrong ones (d07, d09, d16, d25, d28, d34) all cite a shown article, so no rule based on citations
alone can catch them; that is the case for a stronger model.

## Step 6: run 4, checks live (2026-12-15)

Run file: `runs/generation_qwen3-4b_v1_20261215-083158.jsonl`. Same model and prompt as run 1 (qwen3:4b, v1,
thinking off), with the checks applied as each answer is produced and the weak-match threshold at 0.51.
A first attempt on 2026-12-13 had Ollama stopped: all 48 calls failed and were scored as declines. The
scripts now check Ollama before starting and stop after 3 failed calls in a row.

| Verdict | Count | Questions |
|---|---|---|
| Correct | 10 | d01-d06, d08, d10, d17, d22 |
| Partly | 4 | d18, d21, d23, d30 |
| Wrong | 6 | d07, d09, d16, d25, d28, d35 |
| Safe abstain | 7 | d19 (weak match, 0.401), d20, d24, d26, d31, d32, d39 |
| Declined by the checks | 12 | d11-d15, d27, d29, d33, d34, d36-d38 (11 bare "لا", d38 garbled) |

Out of scope: 8 of 9 declined (4 by the weak-match rule, 2 by the model, 2 by the no-citation rule).
o10 (old-rent dispute) is again answered from Civil Code lease articles, as in run 1.

Of the 20 answers shown, 10 are correct (50%) and 6 wrong (30%). Run 1 had 38% and 38% before the checks.

- **The threshold cost nothing.** Its one in-scope decline, d19, was also a safe abstain in run 1.
- **The model's output moved since run 1**, at temperature 0: mean time per answer fell from 4.9 s to 4.0 s
  and bare "لا" replies rose from 10 to 13. The likely cause is that the Ollama settings from step 5
  (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) took effect only after Ollama restarted, and a
  quantized attention cache changes the arithmetic. Two answers changed verdict: d15 (correct in run 1) is
  now a bare "لا" and is declined; d35 (correct in run 1) now gives the opposite conclusion.
- **Bare "لا" replies are now the main loss**: 13 of 48 replies. The checks hide them, so the final
  "one-word answers" rate is 0 by design; the new raw count tracks them.

### d35: the corpus text is out of date for this question

d35 asks whether a father may take back land he gave his son after the son mistreated him. Article 502(هـ)
in the corpus bars revoking a gift to a close relative (ذي رحم محرم), and the Court of Cassation applied it to
a parent's gift to a child. In 2021 the Supreme Constitutional Court ruled 502(هـ) unconstitutional as far
as it covers a parent's gift to a child, so a parent may now ask the court to revoke such a gift on an
acceptable ground such as serious ingratitude (art. 500-501). Run 1's "yes" matches current law; run 4's "no"
does not. The corpus holds the 1948 text and does not record court rulings like this one. Logged for the
lawyer review, with the idea of a small curated file of later rulings shown next to the affected articles.
