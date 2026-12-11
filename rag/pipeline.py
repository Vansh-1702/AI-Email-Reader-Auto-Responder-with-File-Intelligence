"""End-to-end RAG pipeline: ingestion + retrieval + grounded generation."""
import re
from dataclasses import dataclass, field

from .chunking import chunk_document
from .config import RAGConfig, load_config
from .embeddings import Embedder, get_embedder
from .generator import (CHAT_SYSTEM, CONDENSE_SYSTEM, EMAIL_SYSTEM, INSUFFICIENT,
                        GroqLLM, format_context)
from .loaders import load_documents
from .retriever import Hit, Retriever
from .store import VectorStore
from .notices import NoticeCatalog


@dataclass
class RAGAnswer:
    text: str
    grounded: bool                       # True only if a KB-backed answer was produced
    confidence: float = 0.0              # compatibility name: retrieval cosine, NOT a probability
    sources: list[dict] = field(default_factory=list)
    reason: str = ""                     # why it is not grounded (for logging/UI)


def build_email_query(subject: str, body: str, max_chars: int = 1200) -> str:
    """Turn a noisy email into a retrieval query: drop quoted replies/signatures."""
    lines = []
    for line in (body or "").splitlines():
        if line.strip().startswith(">"):
            continue
        if line.strip() == "--":  # conventional signature delimiter
            break
        lines.append(line)
    cleaned = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return f"{subject}\n{cleaned}"[:max_chars]


def _source_dicts(hits: list[Hit]) -> list[dict]:
    return [{"source": h.chunk.source, "section": h.chunk.heading, "score": round(h.dense, 3)} for h in hits]


class RAGPipeline:
    def __init__(self, cfg: RAGConfig | None = None, embedder: Embedder | None = None, llm=None):
        self.cfg = cfg or load_config()
        self._embedder, self._llm = embedder, llm
        self._store = None
        self._retriever = None

    # ---- lazy components --------------------------------------------
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder(self.cfg)
        return self._embedder

    @property
    def llm(self):
        if self._llm is None:
            self._llm = GroqLLM(self.cfg.groq_api_key, self.cfg.groq_model)
        return self._llm

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            self._store = VectorStore.load(self.cfg.index_dir)
        return self._store

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(self.store, self.embedder, self.cfg)
        return self._retriever

    @property
    def ready(self) -> bool:
        """True when an index exists (so callers can fall back gracefully)."""
        return len(self.store) > 0

    # ---- ingestion --------------------------------------------------
    def ingest(self, rebuild: bool = False) -> dict:
        """Incrementally (re)index the KB folder. Only changed files are re-embedded."""
        store = self.store
        docs = load_documents(self.cfg.kb_dir, self.cfg.as_of)
        stats = {"added": 0, "updated": 0, "removed": 0, "unchanged": 0, "chunks": 0}

        # Vectors from different embedding models are incompatible -> full rebuild.
        chunking = [self.cfg.chunk_size, self.cfg.chunk_overlap]
        if (rebuild or store.meta.get("embedder") not in (None, self.embedder.name)
                or store.meta.get("chunking", chunking) != chunking):
            store.clear()
        store.meta["embedder"] = self.embedder.name
        store.meta["chunking"] = chunking
        store.meta["notice_selection"] = NoticeCatalog(self.cfg.kb_dir).selection(self.cfg.as_of)

        current = {d.source for d in docs}
        for gone in set(store.meta["files"]) - current:
            store.remove_source(gone)
            stats["removed"] += 1

        for doc in docs:
            old = store.meta["files"].get(doc.source)
            if old == doc.sha256:
                stats["unchanged"] += 1
                continue
            if old:
                store.remove_source(doc.source)
                stats["updated"] += 1
            else:
                stats["added"] += 1
            chunks = chunk_document(doc.source, doc.text, self.cfg.chunk_size, self.cfg.chunk_overlap)
            if chunks:
                store.add(chunks, self.embedder.embed_documents([c.embed_text for c in chunks]))
            store.meta["files"][doc.source] = doc.sha256

        store.save()
        stats["chunks"] = len(store)
        self._retriever = None  # rebuild BM25 over the new chunk set
        return stats

    # ---- retrieval --------------------------------------------------
    def retrieve(self, query: str, **kwargs) -> list[Hit]:
        catalog = NoticeCatalog(self.cfg.kb_dir)
        prior = self.store.meta.get("notice_selection", {})
        if (catalog.digest or prior.get("registry_sha256")) and prior != catalog.selection(self.cfg.as_of):
            raise RuntimeError("Notice versions changed. Rebuild the active index with rag_ingest.py.")
        if self.ready and self.store.meta.get("embedder") != self.embedder.name:
            raise RuntimeError("Index/embedder mismatch. Run rag_ingest.py with the selected provider.")
        return self.retriever.retrieve(query, **kwargs)

    def _relevant(self, hits: list[Hit]) -> list[Hit]:
        return [h for h in hits if h.dense >= self.cfg.min_score]

    # ---- email drafting ---------------------------------------------
    def draft_email_reply(self, subject: str, body: str) -> RAGAnswer:
        hits = self.retrieve(build_email_query(subject, body))
        relevant = self._relevant(hits)
        confidence = max((h.dense for h in hits), default=0.0)
        if not relevant:
            return RAGAnswer("", False, confidence, [], "no relevant knowledge-base content")

        user = (
            f"<knowledge_base>\n{format_context(relevant)}\n</knowledge_base>\n\n"
            f"<email>\nSubject: {subject}\n\n{(body or '')[:6000]}\n</email>\n\n"
            "Draft the reply."
        )
        text = self.llm.complete(EMAIL_SYSTEM, user, temperature=0.3, max_tokens=3000)
        if not text or text.strip().startswith(INSUFFICIENT):
            return RAGAnswer("", False, confidence, _source_dicts(relevant), "model found the context insufficient")
        return RAGAnswer(text.strip(), True, confidence, _source_dicts(relevant))

    # ---- Q&A chat ---------------------------------------------------
    def _condense(self, question: str, history: list[tuple[str, str]]) -> str:
        if not history:
            return question
        convo = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in history[-3:])
        rewritten = self.llm.complete(
            CONDENSE_SYSTEM, f"{convo}\n\nLatest message: {question}", temperature=0, max_tokens=300
        )
        return rewritten.strip() or question

    def answer_question(self, question: str, history: list[tuple[str, str]] | None = None) -> RAGAnswer:
        standalone = self._condense(question, history or [])
        hits = self.retrieve(standalone)
        relevant = self._relevant(hits)
        confidence = max((h.dense for h in hits), default=0.0)
        if not relevant:  # abstain without spending an LLM call
            return RAGAnswer("I couldn't find that in the knowledge base.", False, confidence, [],
                             "no relevant knowledge-base content")

        user = f"<knowledge_base>\n{format_context(relevant)}\n</knowledge_base>\n\n<question>\n{standalone}\n</question>"
        text = self.llm.complete(CHAT_SYSTEM, user, temperature=0.2, max_tokens=2000)
        if not text or text.strip().startswith(INSUFFICIENT):
            return RAGAnswer("I couldn't find that in the knowledge base.", False, confidence,
                             _source_dicts(relevant), "model found the context insufficient")

        # Keep only the sources the answer actually cited (fall back to all).
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
        used = [h for i, h in enumerate(relevant, 1) if i in cited] or relevant
        return RAGAnswer(text.strip(), True, confidence, _source_dicts(used))
