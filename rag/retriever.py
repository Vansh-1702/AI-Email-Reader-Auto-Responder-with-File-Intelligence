"""Hybrid retrieval: dense (embeddings) + sparse (BM25), merged with
Reciprocal Rank Fusion, then diversified with Maximal Marginal Relevance."""
from dataclasses import dataclass

from .bm25 import BM25
from .chunking import Chunk
from .textutils import tokenize
from .vector_math import dot

RRF_K = 60  # standard constant from the original RRF paper


@dataclass
class Hit:
    chunk: Chunk
    score: float   # ranking score used for ordering (RRF, or raw for single-mode)
    dense: float   # cosine similarity to the query (relevance signal)
    bm25: float    # raw BM25 score


class Retriever:
    def __init__(self, store, embedder, cfg):
        self.store, self.embedder, self.cfg = store, embedder, cfg
        self.bm25 = BM25([tokenize(c.embed_text) for c in store.chunks])
        self._reranker = None
        self._query_vectors = {}

    def _query_vector(self, query):
        if query not in self._query_vectors:
            if len(self._query_vectors) >= 128:
                self._query_vectors.pop(next(iter(self._query_vectors)))
            self._query_vectors[query] = self.embedder.embed_query(query)
        return self._query_vectors[query]

    @staticmethod
    def _rank(scores: list[float], n: int, positive_only=False) -> list[int]:
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:n]
        return [int(i) for i in order if not positive_only or scores[i] > 0]

    def retrieve(self, query: str, k: int | None = None, mode: str = "hybrid", mmr: bool = True) -> list[Hit]:
        if not len(self.store) or not query.strip():
            return []
        k = k or self.cfg.top_k
        n = self.cfg.candidate_k

        dense = self.store.similarities(self._query_vector(query))
        sparse = self.bm25.scores(tokenize(query))

        if mode == "dense":
            fused = {i: float(dense[i]) for i in self._rank(dense, n)}
        elif mode == "bm25":
            fused = {i: float(sparse[i]) for i in self._rank(sparse, n, positive_only=True)}
        elif mode == "hybrid":
            fused: dict[int, float] = {}
            for ranking in (self._rank(dense, n), self._rank(sparse, n, positive_only=True)):
                for rank, i in enumerate(ranking):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        ranked = sorted(fused, key=fused.get, reverse=True)
        use_reranker = self.cfg.reranker == "cross_encoder" and mode == "hybrid"
        if self.cfg.reranker not in {"none", "cross_encoder"}:
            raise ValueError("RAG_RERANKER must be none or cross_encoder")
        chosen = ranked if use_reranker else (self._mmr(ranked, fused, k) if mmr else ranked[:k])
        hits = [Hit(self.store.chunks[i], fused[i], float(dense[i]), float(sparse[i])) for i in chosen]
        if use_reranker and hits:
            if self._reranker is None:
                from .reranking import CrossEncoderReranker
                self._reranker = CrossEncoderReranker()
            hits = self._reranker.rank(query, hits, k)
        return hits

    def _mmr(self, ranked: list[int], fused: dict, k: int) -> list[int]:
        """Greedy MMR: reward relevance, penalise similarity to already-picked chunks."""
        if len(ranked) <= 1:
            return ranked
        # Min-max normalise relevance over the candidate pool. (Dividing by the
        # top score is wrong for RRF: its scores are so flat that every candidate
        # would look ~equally relevant and redundancy would dominate.)
        lo, hi = min(fused[i] for i in ranked), max(fused[i] for i in ranked)
        span = (hi - lo) or 1.0
        lam, picked, pool = self.cfg.mmr_lambda, [], list(ranked)
        while pool and len(picked) < k:
            def value(i):
                redundancy = max((dot(self.store.vectors[i], self.store.vectors[j]) for j in picked), default=0.0)
                return lam * ((fused[i] - lo) / span) - (1 - lam) * redundancy
            best = max(pool, key=value)
            picked.append(best)
            pool.remove(best)
        return picked
