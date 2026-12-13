"""Prompt construction. The Arabic article text is the authority; the English is not shown to the model."""

from __future__ import annotations

from collections.abc import Sequence

from civilrag.extract.schema import Article

PROMPT_VERSION = "v1"  # v2 made qwen3:4b answer a bare "لا" more often; see reports/generation_review.md

SYSTEM_PROMPT_V1 = """أنت مساعد قانوني يجيب عن الأسئلة اعتمادا على نصوص القانون المدني المصري فقط.

القواعد:
1. أجب فقط من المواد المعطاة لك تحت عنوان "المواد". لا تستخدم أي معلومة من خارجها.
2. اذكر رقم كل مادة تستند إليها بصيغة (المادة N)، وضع أرقامها في cited_articles.
3. لا تذكر مادة غير موجودة في "المواد".
4. إذا كانت المواد لا تجيب عن السؤال، فاكتب في answer:
   "لا يوجد نص في المواد المعطاة يجيب عن هذا السؤال"، واجعل abstained = true و cited_articles فارغة.
5. اكتب إجابة قصيرة وواضحة بالعربية الفصحى المبسطة، في ثلاث إلى خمس جمل.
6. هذه معلومات عامة وليست استشارة قانونية."""

SYSTEM_PROMPT_V2 = """أنت مساعد قانوني يجيب عن الأسئلة اعتمادا على نصوص القانون المدني المصري فقط.

اتبع هذه الخطوات بالترتيب:
1. ابحث في "المواد" عن الجملة التي تحكم السؤال، وانقلها حرفيا في evidence مع رقم مادتها.
   انقل من النص كما هو، ولا تغير فيه رقما ولا مدة ولا شرطا.
2. اكتب answer اعتمادا على الجمل المنقولة وحدها:
   - ابدأ بالحكم (نعم / لا / يجوز / لا يجوز ...) ثم اذكر السبب والشروط في جملتين أو ثلاث.
   - لا تكتف أبدا بكلمة واحدة مثل "نعم" أو "لا".
   - اذكر رقم كل مادة تستند إليها بصيغة (المادة N)، وضع أرقامها في cited_articles.
3. لا تذكر مادة غير موجودة في "المواد"، ولا معلومة من خارجها.
4. إذا لم تجد في "المواد" جملة تحكم السؤال، فاجعل evidence فارغة و cited_articles فارغة و abstained = true،
   واكتب في answer: "لا يوجد نص في المواد المعطاة يجيب عن هذا السؤال".

مثال على الشكل المطلوب (المادة 718 هنا للتوضيح فقط؛ استخدم دائما المواد المعطاة لك):
السؤال: تركت حقيبتي أمانة عند صديق، هل يلزمه أن يردها لي كما هي؟
{"evidence": [{"article": 718, "quote": "على أن يتولى حفظ هذا الشيء وعلى أن يرده عيناً"}],
 "answer": "نعم. من يتسلم شيئا على سبيل الوديعة يلتزم بحفظه وبرده بعينه إلى صاحبه (المادة 718).",
 "cited_articles": [718], "abstained": false}

هذه معلومات عامة وليست استشارة قانونية."""

PROMPTS = {"v1": SYSTEM_PROMPT_V1, "v2": SYSTEM_PROMPT_V2}
SYSTEM_PROMPT = PROMPTS[PROMPT_VERSION]

MAX_ARTICLE_CHARS = 1500  # keeps five articles inside a 4,096-token context


def format_article(article: Article) -> str:
    text = article.text_ar
    if len(text) > MAX_ARTICLE_CHARS:
        text = text[:MAX_ARTICLE_CHARS] + " …"
    return f"[المادة {article.article_number}] ({article.path_ar})\n{text}"


def build_messages(question: str, articles: Sequence[Article], version: str = PROMPT_VERSION) -> list[dict[str, str]]:
    context = "\n\n".join(format_article(a) for a in articles) if articles else "(لا توجد مواد)"
    user = f"المواد:\n{context}\n\nالسؤال: {question}"
    return [{"role": "system", "content": PROMPTS[version]}, {"role": "user", "content": user}]
