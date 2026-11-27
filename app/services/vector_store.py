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
    Upsert embedded chunks into Firestore.
    Skips chunks whose content hash already exists (deduplication).
    Returns counts of inserted vs skipped.
    """
    db = get_db()
    col_ref = db.collection(collection)
    inserted, skipped = 0, 0

    for chunk in chunks:
        content_hash = _content_hash(chunk["content"])
        source_hash = _content_hash(chunk["source"])
        doc_id = f"{source_hash}_{chunk['chunk_index']}_{content_hash}"
        doc_ref = col_ref.document(doc_id)

        if doc_ref.get().exists:
            logger.debug("Skipping duplicate chunk: %s", doc_id)
            skipped += 1
            continue

        doc_ref.set({
            "content": chunk["content"],
            "source": chunk["source"],
            "chunk_index": chunk["chunk_index"],
            "embedding": Vector(chunk["embedding"]),
            "created_at": SERVER_TIMESTAMP,
        })
        inserted += 1
        logger.debug("Upserted chunk: %s", doc_id)

    logger.info("Upsert complete — inserted: %d, skipped: %d", inserted, skipped)
    return {"inserted": inserted, "skipped": skipped}

