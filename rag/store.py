"""Small demo vector store with portable JSON vectors and metadata.

Exact linear scan is appropriate for this small demonstration corpus. The
standard-library backend avoids mandatory native numeric extensions.
"""
import json
import os
from pathlib import Path

import math

from .chunking import Chunk
from .vector_math import similarities


class VectorStore:
    def __init__(self, index_dir):
        self.dir = Path(index_dir)
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []
        self.meta = {"embedder": None, "files": {}}  # files: source -> sha256

    # ---- persistence -------------------------------------------------
    @classmethod
    def load(cls, index_dir) -> "VectorStore":
        store = cls(index_dir)
        meta_p, chunks_p, vec_p = (store.dir / n for n in ("meta.json", "chunks.json", "vectors.json"))
        if meta_p.exists() and chunks_p.exists() and vec_p.exists():
            store.meta = json.loads(meta_p.read_text(encoding="utf-8"))
            store.chunks = [Chunk.from_dict(d) for d in json.loads(chunks_p.read_text(encoding="utf-8"))]
            store.vectors = json.loads(vec_p.read_text(encoding="utf-8"))
            store._validate_vectors(store.vectors, len(store.chunks))
        # Older vectors.npy indexes are deliberately not imported: rebuilding
        # them avoids loading a native extension on machines that block it.
        return store

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        payloads = {
            "chunks.json": json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False),
            "meta.json": json.dumps(self.meta, indent=2),
            "vectors.json": json.dumps(self.vectors, allow_nan=False),
        }
        # write-then-rename so a crash never leaves a half-written index
        for name, text in payloads.items():
            tmp = self.dir / (name + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, self.dir / name)

    # ---- mutation ----------------------------------------------------
    def clear(self):
        self.chunks, self.vectors = [], []
        self.meta["files"] = {}

    def remove_source(self, source: str):
        keep = [i for i, c in enumerate(self.chunks) if c.source != source]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = [self.vectors[i] for i in keep]
        self.meta["files"].pop(source, None)

    @staticmethod
    def _validate_vectors(vectors, expected):
        if not isinstance(vectors, list) or len(vectors) != expected:
            raise ValueError("chunks and vectors length mismatch")
        if vectors and not isinstance(vectors[0], list):
            raise ValueError("Vectors must contain lists")
        dim = len(vectors[0]) if vectors else 0
        for row in vectors:
            if not isinstance(row, list) or len(row) != dim or not dim:
                raise ValueError("Vectors must have equal nonzero dimensions")
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in row):
                raise ValueError("Vectors must contain finite numbers")

    def add(self, chunks: list[Chunk], vectors: list[list[float]]):
        if not chunks:
            return
        self._validate_vectors(vectors, len(chunks))
        if self.vectors and len(self.vectors[0]) != len(vectors[0]):
            raise ValueError("Vector dimension mismatch")
        self.vectors.extend([row.copy() for row in vectors])
        self.chunks.extend(chunks)

    # ---- query -------------------------------------------------------
    def __len__(self):
        return len(self.chunks)

    def similarities(self, qvec: list[float]) -> list[float]:
        """Cosine similarity to every chunk (vectors are unit length)."""
        if not len(self):
            return []
        return similarities(self.vectors, qvec)
