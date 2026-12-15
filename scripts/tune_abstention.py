"""Choose the search-score threshold below which the system answers "not covered".

Uses only retrieval (no language model), so it takes about a minute. For every dev question that goes to search
(in scope) and every dev out-of-scope question, it records the best BGE-M3 cosine score, then lists thresholds
with how many of each group they would decline.

    uv run python scripts/tune_abstention.py
    uv run python scripts/tune_abstention.py --max-in-scope-loss 0.10

The suggested threshold declines as many out-of-scope questions as possible while declining at most
--max-in-scope-loss of the in-scope ones. Copy it into configs/retrieval.yaml (abstention.abstain_below).
"""

from __future__ import annotations

import argparse
import json
import sys

from civilrag.retrieval.corpus import load_articles
from civilrag.retrieval.embed import SPECS, DenseIndex, SentenceTransformerEmbedder
from civilrag.retrieval.router import parse_article_request


def read(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default="data/eval/dev_v1.jsonl")
    ap.add_argument("--out-of-scope", default="data/eval/out_of_scope_v1.jsonl")
    ap.add_argument("--embedder", default="bge-m3")
    ap.add_argument("--max-in-scope-loss", type=float, default=0.10)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    articles = load_articles("data/corpus/articles.jsonl")
    valid = {a.article_number for a in articles}
    index = DenseIndex(articles, SentenceTransformerEmbedder(SPECS[args.embedder]), args.embedder)

    def top(question: str) -> float:
        return index.search(question, k=1)[0][1]

    ins = [
        (q["id"], top(q["question"])) for q in read(args.questions) if not parse_article_request(q["question"], valid)
    ]
    oos = [(q["id"], top(q["question"])) for q in read(args.out_of_scope) if q["split"] == "dev"]

    print(f"{len(ins)} in-scope search questions, {len(oos)} out-of-scope dev questions\n")
    print("in scope    :", " ".join(f"{s:.3f}" for _, s in sorted(ins, key=lambda x: x[1])))
    print("out of scope:", " ".join(f"{s:.3f}" for _, s in sorted(oos, key=lambda x: x[1])), "\n")

    candidates = sorted({round(s, 3) for _, s in ins + oos})
    print("| threshold | out-of-scope declined | in-scope declined |\n|---|---|---|")
    best = None
    for t in candidates:
        lost = sum(s < t for _, s in ins) / len(ins)
        caught = sum(s < t for _, s in oos) / len(oos)
        print(f"| {t:.3f} | {caught:.2f} | {lost:.2f} |")
        if lost <= args.max_in_scope_loss and (best is None or caught > best[1]):
            best = (t, caught, lost)
    if best is None:
        print("\nNo threshold keeps in-scope losses within the limit; leave abstain_below: null.")
        return
    t, caught, lost = best
    print(
        f"\nSuggested abstain_below: {t:.3f} (declines {caught:.0%} of out-of-scope, {lost:.0%} of in-scope dev "
        "questions). With this few questions, treat it as a starting point."
    )


if __name__ == "__main__":
    main()
