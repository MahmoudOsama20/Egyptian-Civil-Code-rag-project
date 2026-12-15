"""Ask one question and print the cited answer.

uv run python scripts/answer.py "هل يجوز للمؤجر أن يرفض إصلاح السقف؟"
uv run python scripts/answer.py --model qwen3:4b "ما مدة التقادم؟"
"""

from __future__ import annotations

import argparse
import sys

from civilrag.generate.llm import BackendUnavailable
from civilrag.generate.pipeline import build_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--model", help="override the model in configs/generation.yaml")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic in the Windows console

    try:
        pipeline = build_pipeline(model=args.model)
    except BackendUnavailable as exc:
        sys.exit(f"error: {exc}")
    result = pipeline.answer(args.question)
    print(f"retrieved: {result.retrieved} ({'router' if result.routed else 'search'})")
    print(
        f"model: {result.model}, {result.seconds:.1f} s, tokens in/out: {result.prompt_tokens}/{result.output_tokens}"
    )
    if result.answer is None:
        print("could not parse the reply:\n" + result.raw)
        return
    print(f"cited: {result.answer.cited_articles}  abstained: {result.answer.abstained}\n")
    print(result.answer.answer)


if __name__ == "__main__":
    main()
