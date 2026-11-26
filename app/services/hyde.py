"""
HyDE — Hypothetical Document Embedding.
Generates a fake answer first, embeds IT instead of the raw question.
Dramatically improves retrieval quality for complex queries.
Free: uses Gemini free tier only.
"""

import logging

import google.generativeai as genai

from app.core.config import settings
from app.core.rate_limiter import rate_limited
from app.services.embedder import embed_query

logger = logging.getLogger(__name__)
genai.configure(api_key=settings.gemini_api_key)
_model = genai.GenerativeModel(settings.generation_model)


@rate_limited(max_per_minute=settings.gen_rpm_limit)
def _generate_hypothetical_doc(question: str) -> str:
    """Ask Gemini to write a short passage that would answer the question."""
    prompt = (
        "Write a short, factual paragraph (3-5 sentences) that would directly answer "
        "the following question. Do not say you don't know — write the most plausible answer.\n\n"
        f"Question: {question}\n\nAnswer:"
    )
    response = _model.generate_content(prompt)
    return response.text.strip()


def hyde_embedding(question: str) -> list[float]:
    """
    Returns embedding of a hypothetical document rather than the raw question.
    Falls back to plain query embedding on failure.
    """
    try:
        hypo_doc = _generate_hypothetical_doc(question)
        logger.info("HyDE hypothetical doc: %s…", hypo_doc[:80])
        return embed_query(hypo_doc)
    except Exception as e:  # noqa: BLE001
        logger.warning("HyDE failed, falling back to query embedding: %s", e)
        return embed_query(question)
