"""
Document loader — supports PDF and plain text files, plus HTTP URLs.
"""

import pathlib

import requests


def load_document(source: str) -> str:
    """Load raw text from a file path or HTTP URL."""
    if source.startswith(("http://", "https://")):
        resp = requests.get(source, timeout=30)
        resp.raise_for_status()
        return resp.text

    path = pathlib.Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {source}")

    if path.suffix.lower() == ".pdf":
        return _load_pdf(path)
    return path.read_text(encoding="utf-8", errors="replace")


def _load_pdf(path: pathlib.Path) -> str:
    try:
        import pypdf
        reader = pypdf.PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        raise ImportError("Install pypdf: pip install pypdf")

