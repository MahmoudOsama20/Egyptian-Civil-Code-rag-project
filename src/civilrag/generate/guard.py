"""Checks applied to every model answer before it reaches a user.

1. Citation guard: an answer may only cite articles that were retrieved and shown to the model. Other numbers,
   in ``cited_articles`` or written in the text as "المادة N", are removed from the citations and logged.
2. Quote check: text the answer puts in quotation marks must appear in one of the shown articles.
3. Abstention: the answer is replaced by "not covered" when the model abstains, when search found nothing close
   enough (top score below a threshold tuned on dev questions), or when no valid citation is left.
4. Source notes: articles flagged during extraction (519, 970, 1022, 1060) carry a warning to the user.

Gao et al., "Enabling Large Language Models to Generate Text with Citations" (ALCE, EMNLP 2023) is the basis
for treating citations as something to verify, not to trust.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from civilrag.extract.normalize import normalize_ar_for_search, to_western_digits
from civilrag.extract.schema import Article
from civilrag.generate.schema import FinalAnswer, ModelAnswer

NOT_COVERED = "لا يوجد نص في المواد المعطاة يجيب عن هذا السؤال."
SOURCE_NOTE_WARNING = (
    "تنبيه: نص المادة {n} في المصدر المستخدم غير مكتمل أو يختلف عن الترجمة؛ راجع نسخة رسمية قبل الاعتماد عليها."
)

_ARTICLE_MENTION = re.compile(r"(?:الماد[ةه]|مادة)\s*(?:رقم\s*)?(\d{1,4})")
_QUOTED = re.compile(r"[\"«“]([^\"«»“”]{8,})[\"»”]")
_NON_WORD = re.compile(r"[^\w\s]")


def _comparable(text: str) -> str:
    text = normalize_ar_for_search(text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"\s+", " ", _NON_WORD.sub(" ", text)).strip()


def mentioned_articles(text: str) -> list[int]:
    return [int(n) for n in _ARTICLE_MENTION.findall(to_western_digits(text))]


def unverified_quotes(text: str, shown: Sequence[Article]) -> list[str]:
    """Quoted passages in the answer that appear in none of the shown articles."""
    haystack = [_comparable(a.text_ar) for a in shown]
    bad = []
    for quote in _QUOTED.findall(text):
        needle = _comparable(quote)
        if needle and not any(needle in h for h in haystack):
            bad.append(quote)
    return bad


def apply_guards(
    answer: ModelAnswer | None,
    retrieved: Sequence[int],
    articles: Mapping[int, Article],
    *,
    routed: bool,
    top_score: float | None,
    abstain_below: float | None,
) -> FinalAnswer:
    def declined(reason: str, events: list[str]) -> FinalAnswer:
        return FinalAnswer(
            answer=NOT_COVERED,
            cited_articles=[],
            abstained=True,
            abstain_reason=reason,
            guard_events=events,
            top_score=top_score,
        )

    if answer is None:
        return declined("unparsed", ["unparsed_reply"])
    # Questions that name an article are answered from that article, whatever the score.
    if not routed and abstain_below is not None and top_score is not None and top_score < abstain_below:
        return declined("low_retrieval_score", [f"top_score {top_score:.3f} < {abstain_below:.3f}"])
    if answer.abstained:
        return declined("model", [])

    shown = set(retrieved)
    events: list[str] = []
    cited = []
    for n in dict.fromkeys(answer.cited_articles):  # keep order, drop repeats
        if n in shown:
            cited.append(n)
        else:
            events.append(f"dropped_unseen_citation {n}")
    for n in dict.fromkeys(mentioned_articles(answer.answer)):
        if n not in shown:
            events.append(f"unseen_article_in_text {n}")
        elif n not in cited:
            cited.append(n)  # named in the text and shown: count it as cited
    if not cited:
        return declined("no_valid_citation", [*events, "no_valid_citation"])

    shown_articles = [articles[n] for n in retrieved if n in articles]
    events += [f"unverified_quote {q[:40]}" for q in unverified_quotes(answer.answer, shown_articles)]
    warnings = [SOURCE_NOTE_WARNING.format(n=n) for n in cited if articles.get(n) and articles[n].source_notes]
    return FinalAnswer(
        answer=answer.answer,
        cited_articles=cited,
        abstained=False,
        warnings=warnings,
        guard_events=events,
        top_score=top_score,
    )
