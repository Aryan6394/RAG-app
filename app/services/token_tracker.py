"""
Token usage tracker — logs prompt/completion tokens per request.
Reads from Gemini response metadata. Free (no external service).
"""

import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

logger = logging.getLogger(__name__)

_log: list[dict] = []   # in-memory log


@dataclass
class UsageRecord:
    question: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def estimated_cost_usd(self) -> float:
        """Always $0 on Gemini free tier — shown for transparency."""
        return 0.0


def record_usage(question: str, response, model: str) -> UsageRecord | None:
    """
    Extract token counts from a Gemini GenerateContentResponse and log it.
    response: the raw GenerateContentResponse object.
    """
    try:
        meta = response.usage_metadata
        rec = UsageRecord(
            question=question[:80],
            prompt_tokens=meta.prompt_token_count or 0,
            completion_tokens=meta.candidates_token_count or 0,
            total_tokens=meta.total_token_count or 0,
            model=model,
        )
        _log.append(asdict(rec))
        logger.info(
            "Tokens — prompt: %d | completion: %d | total: %d",
            rec.prompt_tokens, rec.completion_tokens, rec.total_tokens,
        )
        return rec
    except Exception as e:  # noqa: BLE001
        logger.debug("Token tracking skipped: %s", e)
        return None


def get_usage_summary() -> dict:
    if not _log:
        return {"total_requests": 0, "total_tokens": 0, "estimated_cost_usd": 0.0}
    return {
        "total_requests": len(_log),
        "total_tokens": sum(r["total_tokens"] for r in _log),
        "avg_tokens_per_request": round(sum(r["total_tokens"] for r in _log) / len(_log), 1),
        "estimated_cost_usd": 0.0,
        "records": _log[-20:],   # last 20
    }
