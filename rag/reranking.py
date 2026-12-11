"""Optional learned relevance reranker, loaded only when explicitly enabled."""
class CrossEncoderReranker:
    def __init__(self):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Install requirements-reranker.txt to enable cross_encoder") from exc
        self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

    def rank(self, query, hits, k):
        scores = self.model.predict([(query, h.chunk.embed_text) for h in hits])
        return [hit for _, hit in sorted(zip(scores, hits), key=lambda pair: float(pair[0]), reverse=True)][:k]
