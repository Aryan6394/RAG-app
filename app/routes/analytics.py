"""
GET /analytics — Token usage summary + per-query log.
GET /analytics/history/{session_id} — Conversation history for a session.
DELETE /analytics/history/{session_id} — Clear a session.
Free: in-memory + Firestore free tier.
"""

from fastapi import APIRouter

from app.services import memory
from app.services.token_tracker import get_usage_summary

router = APIRouter()


@router.get("")
async def usage_analytics():
    return get_usage_summary()


@router.get("/history/{session_id}")
async def session_history(session_id: str, last_n: int = 20):
    return {
        "session_id": session_id,
        "turns": memory.get_history(session_id, last_n=last_n),
    }


@router.delete("/history/{session_id}")
async def clear_history(session_id: str):
    memory.clear_session(session_id)
    return {"cleared": True, "session_id": session_id}
