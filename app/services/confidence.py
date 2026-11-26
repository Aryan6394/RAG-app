"""
Confidence scoring + hallucination detection.
Asks Gemini to self-evaluate how well its answer is grounded in context.
Free: uses existing Gemini free-tier quota.
"""

import logging
import re

import google.generativeai as genai

from app.core.config import settings
from app.core.rate_limiter import rate_limited

logger = logging.getLogger(__name__)
genai.configure(api_key=settings.gemini_api_key)
_model = genai.GenerativeModel(settings.generation_model)


@rate_limited(max_per_minute=settings.gen_rpm_limit)
def score_answer(question: str, answer: str, chunks: list[dict]) -> dict:
    """
    Returns:
      confidence  : 0.0–1.0  (how well the answer is grounded)
      grounded    : bool      (True if fully supported by context)
      warning     : str|None  (message if likely hallucination)
    """
    context = "\n---\n".join(c["content"] for c in chunks)
    prompt = (
        "You are a strict fact-checker. Given a CONTEXT, a QUESTION, and an ANSWER, "
        "evaluate whether the answer is fully supported by the context.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER: {answer}\n\n"
        "Reply in this exact format:\n"
        "CONFIDENCE: <integer 0-100>\n"
        "GROUNDED: <YES or NO>\n"
        "REASON: <one sentence>"
    )
    try:
        resp = _model.generate_content(prompt)
        text = resp.text.strip()

        conf_match = re.search(r"CONFIDENCE:\s*(\d+)", text)
        grnd_match = re.search(r"GROUNDED:\s*(YES|NO)", text, re.IGNORECASE)
        reason_match = re.search(r"REASON:\s*(.+)", text)

        confidence = int(conf_match.group(1)) / 100.0 if conf_match else 0.5
        grounded = grnd_match.group(1).upper() == "YES" if grnd_match else True
        reason = reason_match.group(1).strip() if reason_match else ""

        return {
            "confidence": round(confidence, 2),
            "grounded": grounded,
            "warning": None if grounded else f"Possible hallucination: {reason}",
        }
    except Exception as e:  # noqa: BLE001
        logger.warning("Confidence scoring failed: %s", e)
        return {"confidence": 0.5, "grounded": True, "warning": None}
