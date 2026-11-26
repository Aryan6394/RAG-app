"""
/health endpoint — Firestore ping + model info.
"""

from fastapi import APIRouter

from app.core.config import settings
from app.core.firestore_client import get_db
from app.models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    try:
        db = get_db()
        db.collection(settings.firestore_collection).limit(1).get()
        fs_ok = True
    except Exception:  # noqa: BLE001
        fs_ok = False

    return HealthResponse(
        status="ok" if fs_ok else "degraded",
        firestore_connected=fs_ok,
        embedding_model=settings.embedding_model,
        generation_model=settings.generation_model,
    )

