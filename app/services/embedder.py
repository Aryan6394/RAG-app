"""
Gemini embedding service with free-tier rate-limit back-off.
"""

import logging

import google.generativeai as genai

from app.core.config import settings
from app.core.rate_limiter import rate_limited
from app.services.chunker import Chunk

logger = logging.getLogger(__name__)

genai.configure(api_key=settings.gemini_api_key)

EMBED_DIM = 768


@rate_limited(max_per_minute=settings.embed_rpm_limit)
def _embed_single(text: str) -> list[float]:
    result = genai.embed_content(
        model=settings.embedding_model,
        content=text,
        task_type="retrieval_document",
        output_dimensionality=EMBED_DIM,
    )
    return result["embedding"]


def embed_chunks(chunks: list[Chunk]) -> list[dict]:
    """Embed a list of Chunk objects, returning dicts ready for Firestore upsert."""
    embedded = []
    for chunk in chunks:
        logger.debug("Embedding chunk %d of %s", chunk.chunk_index, chunk.source)
        vector = _embed_single(chunk.content)
        embedded.append({
            "content": chunk.content,
            "source": chunk.source,
            "chunk_index": chunk.chunk_index,
            "embedding": vector,
        })
    return embedded


@rate_limited(max_per_minute=settings.embed_rpm_limit)
def embed_query(question: str) -> list[float]:
    """Embed a user query for similarity search."""
    result = genai.embed_content(
        model=settings.embedding_model,
        content=question,
        task_type="retrieval_query",
        output_dimensionality=EMBED_DIM,
    )
    return result["embedding"]

