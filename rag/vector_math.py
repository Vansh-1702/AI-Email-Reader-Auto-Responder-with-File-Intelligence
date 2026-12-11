"""Small vector operations with a standard-library default.

Set RAG_VECTOR_BACKEND=numpy to explicitly opt into the optional accelerator.
The default never imports NumPy or loads its compiled extensions.
All public results are ordinary Python lists for portable JSON persistence.
"""
import math
import os


def backend_name():
    name = os.getenv("RAG_VECTOR_BACKEND", "python").strip().lower()
    if name not in {"python", "numpy"}:
        raise ValueError("RAG_VECTOR_BACKEND must be python or numpy")
    return name


def _numpy():
    try:
        import numpy
    except ImportError as exc:
        raise RuntimeError("Optional NumPy backend unavailable. Use RAG_VECTOR_BACKEND=python.") from exc
    return numpy


def dot(left, right):
    if len(left) != len(right):
        raise ValueError("Vector dimension mismatch")
    if backend_name() == "numpy":
        np = _numpy()
        return float(np.dot(left, right))
    return math.fsum(a * b for a, b in zip(left, right))


def normalize(rows):
    rows = [list(map(float, row)) for row in rows]
    if not rows:
        return []
    if backend_name() == "numpy":
        np = _numpy()
        matrix = np.asarray(rows, dtype=float)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).tolist()
    out = []
    for row in rows:
        norm = math.sqrt(math.fsum(v * v for v in row)) or 1.0
        out.append([v / norm for v in row])
    return out


def similarities(rows, query):
    if not rows:
        return []
    if any(len(row) != len(query) for row in rows):
        raise ValueError("Index/query vector dimension mismatch; rebuild the index")
    if backend_name() == "numpy":
        np = _numpy()
        return (np.asarray(rows, dtype=float) @ np.asarray(query, dtype=float)).tolist()
    return [math.fsum(a * b for a, b in zip(row, query)) for row in rows]
