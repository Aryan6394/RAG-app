"""
POST /chat — Conversational RAG with memory, HyDE, hybrid search,
confidence scoring, and token tracking. All free-tier.
"""

import json
import logging

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.core.config import settings
from app.models.schemas import ChatRequest, ChatResponse, SourceChunk
from app.services import (
    confidence,
    hybrid_search,
    hyde,
    memory,
    query_expander,
)
from app.services.embedder import embed_query
from app.services.generator import generate_answer, stream_answer
from app.services.retriever import retrieve_chunks

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id = req.session_id or "default"

    # 1. Build history prefix
    history_prefix = memory.build_history_prompt(session_id)

    # 2. Query expansion
    variants = query_expander.expand_query(req.question, n=2) if req.expand_query else [req.question]

    # 3. Embed — HyDE or plain
    if req.use_hyde:
        query_vec = hyde.hyde_embedding(req.question)
    else:
        query_vec = embed_query(req.question)

    # 4. Vector retrieval (top-k per variant, dedupe)
    seen_keys = set()
    all_chunks = []
    for variant in variants:
        v_vec = embed_query(variant) if variant != req.question else query_vec
        for chunk in retrieve_chunks(
            v_vec,
            top_k=req.top_k or settings.top_k,
            source_filter=req.source_filter,
        ):
            key = f"{chunk['source']}_{chunk['chunk_index']}"
            if key not in seen_keys:
                seen_keys.add(key)
                all_chunks.append(chunk)

    # 5. Hybrid re-ranking (BM25 + vector)
    if req.hybrid and (all_chunks or req.source_filter):
        all_chunks = hybrid_search.hybrid_search(
            req.question,
            query_vec,
            all_chunks,
            top_k=req.top_k or settings.top_k,
            source_filter=req.source_filter,
        )

    # 6. Generate answer (with history context)
    full_question = history_prefix + req.question if history_prefix else req.question

    if req.stream:
        async def event_stream():
            sources = [
                SourceChunk(
                    source=c["source"], chunk_index=c["chunk_index"],
                    score=round(c["score"], 4), snippet=c["content"][:200],
                )
                for c in all_chunks
            ]
            full_answer = ""
            async for token in stream_answer(full_question, all_chunks):
                full_answer += token
                yield f"data: {json.dumps({'token': token})}\n\n"

            # Save to memory after streaming
            memory.add_turn(session_id, "user", req.question)
            memory.add_turn(session_id, "assistant", full_answer)

            payload = {
                "done": True,
                "answer": full_answer,
                "sources": [s.model_dump() for s in sources],
                "session_id": session_id,
            }
            yield f"data: {json.dumps(payload)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    answer = generate_answer(full_question, all_chunks)

    # 7. Confidence + hallucination check
    conf_result = confidence.score_answer(req.question, answer, all_chunks) if req.check_confidence else {}

    # 8. Save to memory
    memory.add_turn(session_id, "user", req.question)
    memory.add_turn(session_id, "assistant", answer)

    return ChatResponse(
        answer=answer,
        sources=[
            SourceChunk(
                source=c["source"], chunk_index=c["chunk_index"],
                score=round(c["score"], 4), snippet=c["content"][:200],
            )
            for c in all_chunks
        ],
        model=settings.generation_model,
        session_id=session_id,
        confidence=conf_result.get("confidence"),
        grounded=conf_result.get("grounded"),
        warning=conf_result.get("warning"),
        query_variants=variants if len(variants) > 1 else None,
    )
