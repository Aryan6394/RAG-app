"""
Text chunker — recursive character splitter with overlap.
"""

from dataclasses import dataclass

from app.core.config import settings


@dataclass
class Chunk:
    content: str
    source: str
    chunk_index: int


def chunk_text(text: str, source: str, chunk_size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    """Split text into overlapping chunks, preserving paragraph boundaries where possible."""
    size = chunk_size or settings.chunk_size
    ovlp = overlap or settings.chunk_overlap

    separators = ["\n\n", "\n", ". ", " ", ""]
    chunks = _split(text, separators, size, ovlp)
    return [Chunk(content=c, source=source, chunk_index=i) for i, c in enumerate(chunks)]


def _split(text: str, separators: list[str], size: int, overlap: int) -> list[str]:
    for sep in separators:
        if sep and sep in text:
            parts = text.split(sep)
            break
    else:
        parts = list(text)

    result, current = [], ""
    for part in parts:
        candidate = (current + sep + part) if current else part
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                result.append(current.strip())
            current = part

    if current:
        result.append(current.strip())

    # Apply overlap
    merged, out = [], []
    for chunk in result:
        merged.append(chunk)
        combined = " ".join(merged)
        if len(combined) >= size:
            out.append(combined[:size])
            # keep tail for overlap
            merged = [combined[size - overlap:]]
    if merged:
        out.append(" ".join(merged))

    return [c for c in out if c.strip()]

