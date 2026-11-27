"""
Firestore vector retrieval — wraps find_nearest (K-NN cosine search).
"""

import logging

from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
from google.cloud.firestore_v1.vector import Vector

from app.core.config import settings
from app.core.firestore_client import get_db

logger = logging.getLogger(__name__)


def retrieve_chunks(
    query_embedding: list[float],
    top_k: int | None = None,
    source_filter: str | None = None,
) -> list[dict]:
    """Return the top-k most similar chunks from Firestore."""
    k = top_k or settings.top_k
    fetch_limit = max(k * 4, 20) if source_filter else k
    db = get_db()
    collection = db.collection(settings.firestore_collection)

    results = collection.find_nearest(
        vector_field="embedding",
        query_vector=Vector(query_embedding),
        distance_measure=DistanceMeasure.COSINE,
        limit=fetch_limit,
    ).get()

    chunks = []
    for doc in results:
        data = doc.to_dict()
        source = data.get("source", "unknown")
        if source_filter and source != source_filter:
            continue
        chunks.append({
            "content": data.get("content", ""),
            "source": source,
            "chunk_index": data.get("chunk_index", 0),
            "score": 1 - data.get("distance", 0),   # cosine similarity from distance
        })
        if len(chunks) >= k:
            break

    logger.info("Retrieved %d chunks for query", len(chunks))
    return chunks

