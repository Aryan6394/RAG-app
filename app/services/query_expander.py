"""
Query Expansion — rewrites user query into N variants using Gemini.
Improves recall by covering different phrasings of the same question.
100% free (uses existing Gemini free-tier quota).
"""

import logging

import google.generativeai as genai

from app.core.config import settings
from app.core.rate_limiter import rate_limited

logger = logging.getLogger(__name__)
genai.configure(api_key=settings.gemini_api_key)
_model = genai.GenerativeModel(settings.generation_model)


@rate_limited(max_per_minute=settings.gen_rpm_limit)
def expand_query(question: str, n: int = 3) -> list[str]:
    """
    Generate n alternative phrasings of the question.
    Returns original + variants (deduped).
    """
    prompt = (
        f"Generate {n} distinct alternative phrasings of the following question. "
        "Output ONLY the questions, one per line, no numbering or explanation.\n\n"
        f"Question: {question}"
    )
    try:
        response = _model.generate_content(prompt)
        variants = [line.strip() for line in response.text.strip().split("\n") if line.strip()]
        # dedupe while preserving order, always include original
        seen = {question.lower()}
        result = [question]
        for v in variants:
            if v.lower() not in seen:
                seen.add(v.lower())
                result.append(v)
        logger.info("Expanded query into %d variants", len(result))
        return result[:n + 1]
    except Exception as e:  # noqa: BLE001
        logger.warning("Query expansion failed, using original: %s", e)
        return [question]
