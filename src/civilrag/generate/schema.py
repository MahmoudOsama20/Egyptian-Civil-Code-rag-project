"""The shape every answer must have. The model is constrained to this JSON schema."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    article: int = Field(description="رقم المادة")
    quote: str = Field(description="الجملة من نص المادة التي تحكم السؤال، منقولة حرفيا")


class ModelAnswer(BaseModel):
    """What the language model returns.

    ``evidence`` comes first on purpose: Ollama generates fields in schema order, so the model copies the
    governing sentence from the article before it writes the answer (quote first, then answer).
    """

    evidence: list[Evidence] = Field(default_factory=list, description="الجمل التي تستند إليها الإجابة")
    answer: str = Field(description="إجابة قصيرة بالعربية تعتمد فقط على المواد المعطاة")
    cited_articles: list[int] = Field(description="أرقام المواد التي استندت إليها الإجابة")
    abstained: bool = Field(description="true إذا كانت المواد المعطاة لا تجيب عن السؤال")


class GenerationResult(BaseModel):
    """One answered question, with everything needed to audit it."""

    question: str
    retrieved: list[int]  # article numbers given to the model, in order
    routed: bool  # True when the article-number router chose the articles
    answer: ModelAnswer | None  # None when the reply could not be parsed
    raw: str  # the model's raw reply, kept for debugging
    parse_ok: bool
    model: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    seconds: float | None = None
