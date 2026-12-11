"""Central RAG configuration, read from environment variables (.env)."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class RAGConfig:
    kb_dir: Path
    index_dir: Path
    embedding_provider: str      # "gemini" (production) | "hashing" (offline/tests)
    embedding_model: str
    embedding_dim: int
    chunk_size: int              # max characters per chunk
    chunk_overlap: int           # characters carried into the next chunk
    top_k: int                   # chunks passed to the LLM
    candidate_k: int             # candidates per retriever before fusion
    min_score: float             # min dense cosine for a chunk to count as relevant
    mmr_lambda: float            # 1.0 = pure relevance, 0.0 = pure diversity
    groq_model: str
    groq_api_key: str | None
    gemini_api_key: str | None
    as_of: str | None = None     # ISO date for reproducible notice selection
    reranker: str = "none"       # optional cross_encoder; needs extra dependency/model


def _get(overrides, key, env, default, cast=str):
    if key in overrides and overrides[key] is not None:
        return overrides[key]
    raw = os.getenv(env)
    return cast(raw) if raw not in (None, "") else default


def load_config(**overrides) -> RAGConfig:
    """Build a config; keyword overrides win over env vars (handy for tests)."""
    provider = str(
        _get(overrides, "embedding_provider", "EMBEDDING_PROVIDER", "gemini")
    ).lower()
    # Cosine scores are not comparable across embedding models, so the
    # relevance threshold has a per-provider default. Tune it with eval_rag.py.
    default_min = 0.50 if provider == "gemini" else 0.12

    return RAGConfig(
        kb_dir=Path(_get(overrides, "kb_dir", "RAG_KB_DIR", BASE_DIR / "knowledge_base", Path)),
        index_dir=Path(_get(overrides, "index_dir", "RAG_INDEX_DIR", BASE_DIR / ".rag_index", Path)),
        embedding_provider=provider,
        embedding_model=_get(overrides, "embedding_model", "EMBEDDING_MODEL", "gemini-embedding-001"),
        embedding_dim=_get(overrides, "embedding_dim", "EMBEDDING_DIM", 768, int),
        chunk_size=_get(overrides, "chunk_size", "RAG_CHUNK_SIZE", 800, int),
        chunk_overlap=_get(overrides, "chunk_overlap", "RAG_CHUNK_OVERLAP", 120, int),
        top_k=_get(overrides, "top_k", "RAG_TOP_K", 4, int),
        candidate_k=_get(overrides, "candidate_k", "RAG_CANDIDATE_K", 20, int),
        min_score=_get(overrides, "min_score", "RAG_MIN_SCORE", default_min, float),
        mmr_lambda=_get(overrides, "mmr_lambda", "RAG_MMR_LAMBDA", 0.7, float),
        groq_model=_get(overrides, "groq_model", "GROQ_MODEL", "openai/gpt-oss-120b"),
        groq_api_key=_get(overrides, "groq_api_key", "GROQ_API_KEY", None),
        gemini_api_key=_get(overrides, "gemini_api_key", "GEMINI_API_KEY", None),
        as_of=_get(overrides, "as_of", "RAG_AS_OF", None),
        reranker=_get(overrides, "reranker", "RAG_RERANKER", "none"),
    )
