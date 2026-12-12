"""Write tests/golden/articles.json from the current corpus.

Run this only after checking each listed article against its rendered PDF page:
the golden file is the record of what a human verified, not a snapshot of
whatever the extractor happens to produce today.

    python tests/golden/make_golden.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTICLES = [1, 60, 142, 143, 144, 145, 146, 147, 148, 443, 879, 1022, 1092, 1093, 1094, 1095, 1096, 1118]
FIELDS = [
    "article_number",
    "is_repealed",
    "path_en",
    "path_ar",
    "paragraphs_ar",
    "paragraphs_en",
    "repeal_note_ar",
    "repeal_note_en",
]

corpus = {}
with (ROOT / "data" / "corpus" / "articles.jsonl").open(encoding="utf-8") as fh:
    for line in fh:
        record = json.loads(line)
        corpus[record["article_number"]] = record

golden = [{f: corpus[n][f] for f in FIELDS} for n in ARTICLES]
out = Path(__file__).with_name("articles.json")
out.write_text(json.dumps(golden, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {len(golden)} articles to {out}")
