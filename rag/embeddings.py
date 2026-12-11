"""Embedding providers.

* GeminiEmbedder  - production. Uses the same google-genai SDK the project
                    already depends on (no extra API key or vendor).
* HashingEmbedder - offline, deterministic, lexical-only. For unit tests and
                    running without network. NOT semantic; do not ship it.
"""
import math
import time
import zlib
from collections import Counter

from .textutils import tokenize
from .vector_math import normalize


class Embedder:
    name = "base"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError


class GeminiEmbedder(Embedder):
    BATCH = 50  # API accepts up to 100 per request

    def __init__(self, api_key, model="gemini-embedding-001", dim=768):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required for the Gemini embedder.")
        from google import genai  # lazy import

        self._types = __import__("google.genai.types", fromlist=["types"])
        self.client = genai.Client(api_key=api_key)
        self.model, self.dim = model, dim
        self.name = f"gemini:{model}:{dim}"

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        out = []
        for i in range(0, len(texts), self.BATCH):
            batch = texts[i:i + self.BATCH]
            for attempt in range(5):
                try:
                    resp = self.client.models.embed_content(
                        model=self.model,
                        contents=batch,
                        config=self._types.EmbedContentConfig(
                            task_type=task_type, output_dimensionality=self.dim
                        ),
                    )
                    out.extend(e.values for e in resp.embeddings)
                    break
                except Exception as exc:  # retry rate limits / transient errors
                    transient = any(s in str(exc) for s in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                    if attempt == 4 or not transient:
                        raise
                    time.sleep(2 ** attempt)
        # Truncated (<3072-dim) Gemini embeddings are not unit length.
        return normalize(out)

    def embed_documents(self, texts):
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text):
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashingEmbedder(Embedder):
    """Signed feature-hashing of unigrams + bigrams (bag-of-words in disguise)."""

    def __init__(self, dim=1024):
        self.dim = dim
        self.name = f"hashing:{dim}"

    def _vec(self, text: str) -> list[float]:
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = [0.0] * self.dim
        for f, tf in Counter(feats).items():
            h = zlib.crc32(f.encode())
            sign = 1.0 if (zlib.crc32(f.encode() + b"#") & 1) else -1.0
            v[h % self.dim] += sign * (1.0 + math.log(tf))
        return v

    def embed_documents(self, texts):
        return normalize([self._vec(t) for t in texts])

    def embed_query(self, text):
        return normalize([self._vec(text)])[0]


def get_embedder(cfg) -> Embedder:
    if cfg.embedding_provider == "gemini":
        return GeminiEmbedder(cfg.gemini_api_key, cfg.embedding_model, cfg.embedding_dim)
    if cfg.embedding_provider == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {cfg.embedding_provider!r}")
