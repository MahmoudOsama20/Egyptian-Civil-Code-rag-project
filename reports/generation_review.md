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
