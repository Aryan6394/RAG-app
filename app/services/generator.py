"""
Gemini generation service — grounded answers with citations, plus SSE streaming.
"""

import logging
from collections.abc import AsyncGenerator

import google.generativeai as genai

from app.core.config import settings
from app.core.rate_limiter import rate_limited
from app.services.token_tracker import record_usage

logger = logging.getLogger(__name__)

genai.configure(api_key=settings.gemini_api_key)
_model = genai.GenerativeModel(settings.generation_model)


def _build_prompt(question: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i}: {chunk['source']}, chunk {chunk['chunk_index']}]\n{chunk['content']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    return (
        "You are a helpful assistant. Answer the question using ONLY the context below. "
        "Cite sources using [Source N] notation. If the answer is not in the context, say so.\n\n"
        f"### Context\n{context}\n\n"
        f"### Question\n{question}\n\n"
        "### Answer"
    )


@rate_limited(max_per_minute=settings.gen_rpm_limit)
def generate_answer(question: str, chunks: list[dict]) -> str:
    """Non-streaming answer generation."""
    prompt = _build_prompt(question, chunks)
    response = _model.generate_content(prompt)
    record_usage(question, response, settings.generation_model)
    return response.text


async def stream_answer(question: str, chunks: list[dict]) -> AsyncGenerator[str, None]:
    """Token-by-token streaming answer via Gemini streaming API."""
    prompt = _build_prompt(question, chunks)
    response = _model.generate_content(prompt, stream=True)
    for chunk in response:
        if chunk.text:
            yield chunk.text
    record_usage(question, response, settings.generation_model)

