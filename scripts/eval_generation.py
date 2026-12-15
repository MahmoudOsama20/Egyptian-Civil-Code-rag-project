"""Answer the dev questions with the local model and score what can be scored automatically.

    uv run python scripts/eval_generation.py                     # dev_v1 + dev out-of-scope questions
    uv run python scripts/eval_generation.py --model qwen3:4b    # try another Ollama model
    uv run python scripts/eval_generation.py --limit 5           # quick smoke run

Writes runs/generation_<model>_<time>.jsonl (every answer, for review) and reports/generation.md
(the summary plus a review table for reading each answer against its article).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from civilrag.generate.llm import BackendUnavailable
from civilrag.generate.metrics import Scored, summarize
from civilrag.generate.pipeline import build_pipeline

METRICS = [
    ("valid_json", "Valid JSON"),
    ("gold_retrieved", "Gold article retrieved (in scope)"),
    ("answered_in_scope", "In-scope questions answered (not declined)"),
    ("answered_cites_gold", "Answers citing a gold article"),
    ("citation_precision", "Citation precision (cited articles that are gold)"),
    ("citation_recall", "Citation recall (gold articles that are cited)"),
    ("one_word_answers", "One- or two-word answers"),
    ("raw_one_word_answers", "Raw one- or two-word model replies, before the guard (count)"),
    ("raw_answers_citing_unseen", "Raw model answers citing an article not shown (before the guard)"),
    ("answers_citing_unseen", "Final answers citing an article not shown (must be 0)"),
    ("abstained_out_of_scope", "Out-of-scope questions declined"),
    ("dropped_citations", "Citations removed by the guard (count)"),
    ("unverified_quotes", "Quotes not found in the articles (count)"),
    ("abstained_low_score", "Declined for a low search score (count)"),
    ("abstained_no_citation", "Declined for having no valid citation (count)"),
    ("mean_seconds", "Mean seconds per answer"),
    ("p95_seconds", "p95 seconds per answer"),
]


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


MAX_FAILURES_IN_A_ROW = 3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default="data/eval/dev_v1.jsonl")
    ap.add_argument("--out-of-scope", default="data/eval/out_of_scope_v1.jsonl")
    ap.add_argument("--model", help="override the model in configs/generation.yaml")
    ap.add_argument("--prompt", help="prompt version, e.g. v1 or v2 (default: configs/generation.yaml)")
    ap.add_argument("--think", action="store_true", help="let the model reason before answering (slower)")
    ap.add_argument("--num-ctx", type=int, help="override the context window")
    ap.add_argument("--limit", type=int, help="answer only the first N in-scope questions")
    ap.add_argument("--report", default="reports/generation.md")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if "test" in Path(args.questions).name:
        ap.error("the test set is held out; use dev questions here")

    questions = [(q["id"], q["type"], q["question"], q["gold_articles"]) for q in read_jsonl(args.questions)]
    if args.limit:
        questions = questions[: args.limit]
    oos = [(q["id"], "out_of_scope", q["question"], []) for q in read_jsonl(args.out_of_scope) if q["split"] == "dev"]
    if args.limit:
        oos = oos[: max(1, args.limit // 4)]

    try:
        pipeline = build_pipeline(
            model=args.model, think=True if args.think else None, prompt_version=args.prompt, num_ctx=args.num_ctx
        )
    except BackendUnavailable as exc:
        sys.exit(f"error: {exc}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = f"{pipeline.model_name.replace(':', '-')}_{pipeline.prompt_version}{'_think' if args.think else ''}"
    run_path = Path("runs") / f"generation_{tag}_{stamp}.jsonl"
    run_path.parent.mkdir(exist_ok=True)

    scored: list[Scored] = []
    failures_in_a_row = 0
    with run_path.open("w", encoding="utf-8", newline="\n") as fh:
        for i, (qid, qtype, text, gold) in enumerate(questions + oos, 1):
            result = pipeline.answer(text)
            # A server that dies mid-run makes every later answer an error; stop instead of scoring them,
            # and leave the report untouched so a broken run never replaces a good one.
            failures_in_a_row = failures_in_a_row + 1 if result.raw.startswith("ERROR") else 0
            if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                sys.exit(
                    f"error: {MAX_FAILURES_IN_A_ROW} model calls in a row failed ({result.raw[:160]}). "
                    f"Stopped; {args.report} was not changed. Partial answers are in {run_path}."
                )
            row = Scored(qid, qtype, tuple(gold), result)
            scored.append(row)
            fh.write(json.dumps({"id": qid, "type": qtype, "gold": gold, **result.model_dump()}, ensure_ascii=False))
            fh.write("\n")
            flag = "ok " if result.parse_ok else "BAD"
            declined = f" declined({result.final.abstain_reason})" if result.final and result.final.abstained else ""
            print(
                f"[{i}/{len(questions) + len(oos)}] {flag} {qid} cited={row.cited} gold={gold}{declined} "
                f"{result.seconds:.1f}s"
            )

    summary = summarize(scored)
    table = "| Metric | Value |\n|---|---|\n" + "".join(
        f"| {label} | {summary[key]:.2f} |\n" if isinstance(summary[key], float) else f"| {label} | {summary[key]} |\n"
        for key, label in METRICS
        if key in summary
    )
    print("\n" + table)

    review = (
        "| id | type | gold | retrieved | cited | abstained | answer | verdict |\n|---|---|---|---|---|---|---|---|\n"
    )
    for r in scored:
        text = r.result.answer.answer if r.result.answer else "(could not parse) " + r.result.raw[:200]
        review += (
            f"| {r.id} | {r.type} | {list(r.gold)} | {r.result.retrieved} | {r.cited} | {r.abstained} "
            f"| {cell(text)} |  |\n"
        )
    report = (
        "# Generation results\n\n"
        f"Model `{pipeline.model_name}`, prompt `{pipeline.prompt_version}`, thinking {'on' if args.think else 'off'}, "
        f"top {pipeline.top_k} articles, "
        f"{summary['in_scope']} in-scope and {summary['out_of_scope']} out-of-scope dev questions. "
        f"Every answer is in `{run_path.as_posix()}`.\n\n"
        "These checks are automatic. They do not say whether an answer is legally right: that is the review "
        "table below, where each answer is read against the text of its cited articles and marked "
        "correct, partly or wrong.\n\n" + table + "\n## Review\n\n" + review
    )
    Path(args.report).write_text(report, encoding="utf-8", newline="\n")
    print(f"wrote {args.report} and {run_path}")


if __name__ == "__main__":
    main()
