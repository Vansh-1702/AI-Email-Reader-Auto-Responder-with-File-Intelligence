"""Load knowledge-base documents (.md, .txt, .pdf) from a folder."""
import hashlib
from dataclasses import dataclass
from pathlib import Path

from .notices import NoticeCatalog

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


@dataclass
class Document:
    source: str   # path relative to the KB folder (posix style)
    text: str
    sha256: str   # of the raw file bytes; used for incremental re-indexing


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        print(f"  skipped {path.name}: install 'pypdf' to index PDFs")
        return ""
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def load_documents(kb_dir: Path, as_of=None) -> list[Document]:
    kb_dir = Path(kb_dir)
    if not kb_dir.is_dir():
        raise FileNotFoundError(f"Knowledge-base folder not found: {kb_dir}")

    excluded = NoticeCatalog(kb_dir).excluded_sources(as_of)
    docs = []
    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if path.relative_to(kb_dir).as_posix() in excluded:
            continue
        raw = path.read_bytes()
        if path.suffix.lower() == ".pdf":
            text = _read_pdf(path)
        else:
            text = raw.decode("utf-8", errors="replace")
        if text.strip():
            docs.append(
                Document(
                    source=path.relative_to(kb_dir).as_posix(),
                    text=text,
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
    return docs
