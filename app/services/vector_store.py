"""
Firestore vector store — upsert chunks with deduplication by content hash.
"""

import hashlib
import logging

from google.cloud.firestore_v1 import SERVER_TIMESTAMP
from google.cloud.firestore_v1.vector import Vector

from app.core.firestore_client import get_db

logger = logging.getLogger(__name__)


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def upsert_chunks(chunks: list[dict], collection: str) -> dict:
    """
    Upsert embedded chunks into Firestore using WriteBatch.
    Skips chunks whose content hash already exists (deduplication).
    Returns counts of inserted vs skipped.
    """
    if not chunks:
        return {"inserted": 0, "skipped": 0}

    db = get_db()
    col_ref = db.collection(collection)
    inserted, skipped = 0, 0

    doc_refs = []
    for chunk in chunks:
        content_hash = _content_hash(chunk["content"])
        source_hash = _content_hash(chunk["source"])
        doc_id = f"{source_hash}_{chunk['chunk_index']}_{content_hash}"
        doc_refs.append((col_ref.document(doc_id), chunk))

    # Batch existence check via db.get_all()
    existing_ids = {snap.id for snap in db.get_all([ref for ref, _ in doc_refs]) if snap.exists}

    batch = db.batch()
    pending = 0
    for doc_ref, chunk in doc_refs:
        if doc_ref.id in existing_ids:
            skipped += 1
            continue
        batch.set(doc_ref, {
            "content": chunk["content"],
            "source": chunk["source"],
            "chunk_index": chunk["chunk_index"],
            "embedding": Vector(chunk["embedding"]),
            "created_at": SERVER_TIMESTAMP,
        })
        inserted += 1
        pending += 1
        if pending >= 400:
            batch.commit()
            batch = db.batch()
            pending = 0

    if pending > 0:
        batch.commit()

    logger.info("Upsert complete — inserted: %d, skipped: %d", inserted, skipped)
    return {"inserted": inserted, "skipped": skipped}

