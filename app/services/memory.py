"""
Conversation Memory — stores and retrieves chat history per session.
In-memory dict (dev) + optional Firestore persistence (prod). Free.
"""

import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

from app.core.firestore_client import get_db

logger = logging.getLogger(__name__)

# In-memory store (dev / single-process)
_sessions: dict[str, list[dict]] = {}


@dataclass
class Turn:
    role: str           # "user" | "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


def add_turn(session_id: str, role: str, content: str, persist: bool = False) -> None:
    if session_id not in _sessions:
        _sessions[session_id] = []
    turn = Turn(role=role, content=content)
    _sessions[session_id].append(asdict(turn))

    if persist:
        try:
            db = get_db()
            db.collection("rag_sessions").document(session_id).collection("turns").add(asdict(turn))
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to persist turn to Firestore: %s", e)


def get_history(session_id: str, last_n: int = 6) -> list[dict]:
    """Return the last N turns for context window inclusion."""
    return _sessions.get(session_id, [])[-last_n:]


def build_history_prompt(session_id: str, last_n: int = 6) -> str:
    """Format conversation history as a prompt prefix."""
    history = get_history(session_id, last_n)
    if not history:
        return ""
    lines = []
    for turn in history:
        prefix = "User" if turn["role"] == "user" else "Assistant"
        lines.append(f"{prefix}: {turn['content']}")
    return "### Conversation History\n" + "\n".join(lines) + "\n\n"


def clear_session(session_id: str) -> None:
    _sessions.pop(session_id, None)
