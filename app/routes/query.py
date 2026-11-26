"""
POST /query — RAG query endpoint with optional SSE streaming.
"""

import json

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.core.config import settings
from app.models.schemas import QueryRequest, QueryResponse, SourceChunk
from app.services.embedder import embed_query
from app.services.generator import generate_answer, stream_answer
from app.services.retriever import retrieve_chunks

router = APIRouter()


@router.post("", response_model=QueryResponse)
async def query_rag(req: QueryRequest):
    query_embedding = embed_query(req.question)
    chunks = retrieve_chunks(query_embedding, top_k=req.top_k or settings.top_k)

    if req.stream:
        async def event_stream():
            sources = [
                SourceChunk(
                    source=c["source"],
                    chunk_index=c["chunk_index"],
                    score=round(c["score"], 4),
                    snippet=c["content"][:200],
                )
                for c in chunks
            ]
            full_answer = ""
            async for token in stream_answer(req.question, chunks):
                full_answer += token
                yield f"data: {json.dumps({'token': token})}\n\n"

            payload = QueryResponse(
                answer=full_answer,
                sources=sources,
                model=settings.generation_model,
            )
            yield f"data: {json.dumps({'done': True, 'response': payload.model_dump()})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    answer = generate_answer(req.question, chunks)
    return QueryResponse(
        answer=answer,
        sources=[
            SourceChunk(
                source=c["source"],
                chunk_index=c["chunk_index"],
                score=round(c["score"], 4),
                snippet=c["content"][:200],
            )
            for c in chunks
        ],
        model=settings.generation_model,
    )

