"""Structure-aware chunking.

Strategy: split Markdown by headings -> pack paragraphs up to `chunk_size`
characters -> split oversized paragraphs by sentence -> carry a small overlap
between neighbouring chunks. Each chunk remembers its heading path so the
embedding (and the LLM) know which section it came from.
"""
import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass
class Chunk:
    id: str
    source: str
    heading: str
    text: str
    position: int

    @property
    def title(self) -> str:
        return Path(self.source).stem.replace("_", " ").replace("-", " ")

    @property
    def embed_text(self) -> str:
        """Text that is embedded/indexed: raw text plus its context breadcrumbs."""
        crumbs = " | ".join(p for p in (self.title, self.heading) if p)
        return f"{crumbs}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def _sections(text: str):
    """Yield (heading_path, body) pairs from Markdown-ish text."""
    stack, body, out = [], [], []

    def flush():
        content = "\n".join(body).strip()
        if content:
            out.append((" > ".join(h for _, h in stack), content))
        body.clear()

    for line in text.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2)))
        else:
            body.append(line)
    flush()
    return out


def _split_long(paragraph: str, size: int) -> list[str]:
    """Split an oversized paragraph on sentence (then word) boundaries."""
    pieces, cur = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        sentence = sentence.strip()
        while len(sentence) > size:  # a single huge "sentence"
            cut = sentence.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if not sentence:
            continue
        if cur and len(cur) + 1 + len(sentence) > size:
            pieces.append(cur)
            cur = sentence
        else:
            cur = f"{cur} {sentence}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def _tail(text: str, n: int) -> str:
    """Last ~n characters of text, starting on a word boundary."""
    if n <= 0 or len(text) <= n:
        return ""
    t = text[-n:]
    i = t.find(" ")
    return t[i + 1:] if 0 <= i < len(t) - 1 else t


def chunk_document(source: str, text: str, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in _sections(text):
        units: list[str] = []
        for para in (p.strip() for p in re.split(r"\n\s*\n", body)):
            if not para:
                continue
            units.extend(_split_long(para, chunk_size) if len(para) > chunk_size else [para])

        windows, cur = [], ""
        for unit in units:
            if cur and len(cur) + 2 + len(unit) > chunk_size:
                windows.append(cur)
                tail = _tail(cur, overlap)
                cur = f"{tail}\n\n{unit}" if tail else unit
            else:
                cur = f"{cur}\n\n{unit}" if cur else unit
        if cur:
            windows.append(cur)

        for w in windows:
            pos = len(chunks)
            cid = hashlib.sha1(f"{source}:{pos}:{w}".encode()).hexdigest()[:16]
            chunks.append(Chunk(id=cid, source=source, heading=heading, text=w, position=pos))
    return chunks
