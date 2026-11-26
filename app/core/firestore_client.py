"""
Singleton Firestore client initialisation.
"""

from google.cloud import firestore

from app.core.config import settings

_db: firestore.Client | None = None


def init_firestore() -> None:
    global _db
    _db = firestore.Client(project=settings.gcp_project_id)


def get_db() -> firestore.Client:
    if _db is None:
        raise RuntimeError("Firestore client not initialised. Call init_firestore() first.")
    return _db

