"""
Hybrid Search — combines BM25 (keyword) + cosine vector scores.
Uses rank-bm25 (pure Python, free). No external APIs needed.
"""

import logging

from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.core.firestore_client import get_db

logger = logging.getLogger(__name__)


def _fetch_all_chunks(collection: str) -> list[dict]:
    """Load all docs from Firestore for BM25 indexing."""
    db = get_db()
    docs = db.collection(collection).stream()
    chunks = []
    for doc in docs:
        d = doc.to_dict()
        d["_id"] = doc.id
        chunks.append(d)
    return chunks


def hybrid_search(
    query: str,
    query_embedding: list[float],
    vector_results: list[dict],
    top_k: int = 5,
    alpha: float = 0.5,          # 0 = pure BM25, 1 = pure vector
    collection: str | None = None,
    source_filter: str | None = None,
) -> list[dict]:
    """
    Reciprocal Rank Fusion of BM25 + vector results.
    alpha controls weight: score = alpha * vec_score + (1-alpha) * bm25_score
    """
    col = collection or settings.firestore_collection
    all_chunks = _fetch_all_chunks(col)
    if source_filter:
        all_chunks = [c for c in all_chunks if c.get("source") == source_filter]
    if not all_chunks:
        return vector_results

    # BM25 — tokenise by whitespace
    tokenised = [c.get("content", "").lower().split() for c in all_chunks]
    bm25 = BM25Okapi(tokenised)
    bm25_scores = bm25.get_scores(query.lower().split())

    # Normalise BM25 scores to [0, 1]
    max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0
    norm_bm25 = [s / max_bm25 for s in bm25_scores]

    # Build vector score lookup
    vec_lookup = {r["source"] + str(r["chunk_index"]): r["score"] for r in vector_results}

    # Merge
    scored = []
    for i, chunk in enumerate(all_chunks):
        key = chunk.get("source", "") + str(chunk.get("chunk_index", 0))
        vec_score = vec_lookup.get(key, 0.0)
        combined = alpha * vec_score + (1 - alpha) * norm_bm25[i]
        scored.append({
            "content": chunk.get("content", ""),
            "source": chunk.get("source", "unknown"),
            "chunk_index": chunk.get("chunk_index", 0),
            "score": round(combined, 4),
            "bm25_score": round(norm_bm25[i], 4),
            "vector_score": round(vec_score, 4),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    logger.info("Hybrid search returned %d results", len(scored[:top_k]))
    return scored[:top_k]
