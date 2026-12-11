"""Tokenisation shared by BM25 and the offline hashing embedder."""
import re

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)  # unicode-aware (works for Hindi too)

STOPWORDS = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been "
    "it its this that these those i you we they he she my your our their me do does did "
    "can could would should will may might not no yes so than then there here what which "
    "who whom how when where why about into over under per please hi hello dear thanks "
    "thank regards".split()
)


def _stem(tok: str) -> str:
    """Very light plural stripping: 'refunds' -> 'refund', but keep 'process'."""
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [
        _stem(t)
        for t in _TOKEN_RE.findall((text or "").lower())
        if t not in STOPWORDS and len(t) > 1
    ]
