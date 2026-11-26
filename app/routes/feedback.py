"""
POST /feedback — Thumbs up/down on answers, stored in Firestore.
GET  /feedback/stats — Aggregate feedback stats.
Free: Firestore free tier.
"""

import logging

from fastapi import APIRouter
from google.cloud.firestore_v1 import SERVER_TIMESTAMP

from app.core.firestore_client import get_db
from app.models.schemas import FeedbackRequest, FeedbackResponse

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("", response_model=FeedbackResponse)
async def submit_feedback(req: FeedbackRequest):
    db = get_db()
    doc_ref = db.collection("rag_feedback").add({
        "question": req.question,
        "answer": req.answer,
        "rating": req.rating,       # "up" | "down"
        "comment": req.comment,
        "session_id": req.session_id,
        "created_at": SERVER_TIMESTAMP,
    })
    logger.info("Feedback recorded: %s — %s", req.rating, req.question[:50])
    return FeedbackResponse(recorded=True, feedback_id=doc_ref[1].id)


@router.get("/stats")
async def feedback_stats():
    db = get_db()
    docs = list(db.collection("rag_feedback").stream())
    total = len(docs)
    if total == 0:
        return {"total": 0, "thumbs_up": 0, "thumbs_down": 0, "approval_rate": None}
    up = sum(1 for d in docs if d.to_dict().get("rating") == "up")
    down = total - up
    return {
        "total": total,
        "thumbs_up": up,
        "thumbs_down": down,
        "approval_rate": round(up / total * 100, 1),
    }
