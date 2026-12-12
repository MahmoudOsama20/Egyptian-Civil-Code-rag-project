"""Dense retrieval: embed every article once, then search by cosine similarity.

With about 1,100 articles a NumPy matrix and one matrix-vector product is exact, instant and needs
no vector database.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from civilrag.extract.schema import Article

DEFAULT_CACHE_DIR = Path("data/index")
QWEN_TASK = "Given a legal question in Arabic, retrieve the article of the Egyptian Civil Code that answers it"


@dataclass(frozen=True)
class EmbedderSpec:
    """A model and the way it must be called: some embedders need a prefix on queries and documents."""

    key: str
    model_id: str
    query_prefix: str = ""
    document_prefix: str = ""
    max_seq_length: int = 512  # articles are short; a cap keeps CPU encoding fast


SPECS: dict[str, EmbedderSpec] = {
    spec.key: spec
    for spec in (
        EmbedderSpec("bge-m3", "BAAI/bge-m3"),
        # multilingual-e5 was trained with these exact prefixes and works worse without them.
        EmbedderSpec("e5-large", "intfloat/multilingual-e5-large", query_prefix="query: ", document_prefix="passage: "),
        # Qwen3-Embedding expects an instruction on the query side only, written exactly like this.
        EmbedderSpec("qwen3-0.6b", "Qwen/Qwen3-Embedding-0.6B", query_prefix=f"Instruct: {QWEN_TASK}\nQuery:"),
    )
}


class Embedder(Protocol):
    @property
    def identity(self) -> str:
        """Text that changes whenever the vectors would change (model, prefixes, length cap)."""
        ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Runs one of SPECS with the sentence-transformers library. The model downloads on first use."""

    def __init__(self, spec: EmbedderSpec, *, batch_size: int = 8, device: str | None = None):
        self.spec = spec
        self.batch_size = batch_size
        self._device = device
        self._model = None

    @property
    def identity(self) -> str:
        return json.dumps(asdict(self.spec), sort_keys=True, ensure_ascii=False)

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # heavy import, so done lazily

            self._model = SentenceTransformer(self.spec.model_id, device=self._device)
            self._model.max_seq_length = self.spec.max_seq_length
        return self._model

    def _encode(self, texts: Sequence[str], prefix: str, *, progress: bool = False) -> np.ndarray:
        vectors = self._load().encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,  # unit length, so a dot product is the cosine similarity
            show_progress_bar=progress,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.spec.query_prefix)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.spec.document_prefix, progress=True)


def document_text(article: Article) -> str:
    """What gets embedded: the heading path and the article text as written.

    Unlike BM25 this uses the original spelling, not the search-normalized form: embedding models
    were trained on ordinary Arabic and read it better than text with every ta marbuta turned into ha.
    """
    return f"{article.path_ar}\n{article.text_ar}"


def _fingerprint(embedder: Embedder, texts: Sequence[str]) -> str:
    digest = hashlib.sha256(embedder.identity.encode("utf-8"))
    for text in texts:
        digest.update(b"\x00")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


class DenseIndex:
    """Cosine-similarity search over article embeddings, cached on disk.

    The cache is keyed by a fingerprint of the model settings and every article text, so it is
    rebuilt automatically when the corpus, the model or its prefixes change, and reused otherwise.
    Repealed articles are left out, as in the BM25 index.
    """

    def __init__(
        self,
        articles: Sequence[Article],
        embedder: Embedder,
        name: str,
        *,
        cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
        include_repealed: bool = False,
    ):
        kept = [a for a in articles if include_repealed or not a.is_repealed]
        self.name = name
        self._embedder = embedder
        self._numbers = np.array([a.article_number for a in kept], dtype=np.int64)
        texts = [document_text(a) for a in kept]
        fingerprint = _fingerprint(embedder, texts)

        self.build_seconds: float | None = None
        self.loaded_from_cache = False
        self._matrix = self._load_cache(cache_dir, fingerprint)
        if self._matrix is None:
            started = time.perf_counter()
            self._matrix = embedder.encode_documents(texts)
            self.build_seconds = time.perf_counter() - started
            self._save_cache(cache_dir, fingerprint)
        else:
            self.loaded_from_cache = True
        self._fingerprint = fingerprint

    # -- cache ----------------------------------------------------------------------------------
    def _paths(self, cache_dir: str | Path) -> tuple[Path, Path]:
        # Not Path.with_suffix: it would treat ".6b" in "qwen3-0.6b" as a suffix and cut it off.
        base = Path(cache_dir)
        return base / f"{self.name}.npy", base / f"{self.name}.json"

    def _load_cache(self, cache_dir: str | Path | None, fingerprint: str) -> np.ndarray | None:
        if cache_dir is None:
            return None
        vectors_path, meta_path = self._paths(cache_dir)
        if not (vectors_path.exists() and meta_path.exists()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fingerprint:
            return None
        self.build_seconds = meta.get("build_seconds")
        return np.load(vectors_path)

    def _save_cache(self, cache_dir: str | Path | None, fingerprint: str) -> None:
        if cache_dir is None:
            return
        vectors_path, meta_path = self._paths(cache_dir)
        vectors_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(vectors_path, self._matrix)
        meta = {
            "fingerprint": fingerprint,
            "identity": self._embedder.identity,
            "articles": len(self._numbers),
            "dimensions": int(self._matrix.shape[1]),
            "build_seconds": self.build_seconds,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    # -- search ---------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._numbers)

    @property
    def dimensions(self) -> int:
        return int(self._matrix.shape[1])

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top-k (article_number, cosine similarity), best first."""
        query_vector = self._embedder.encode_queries([query])[0]
        scores = self._matrix @ query_vector
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(self._numbers[i]), float(scores[i])) for i in top]
