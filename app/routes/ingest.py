"""
POST /ingest — Document ingestion endpoint.
"""

import logging

from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.models.schemas import IngestRequest, IngestResponse
from app.services.chunker import chunk_text
from app.services.embedder import embed_chunks
from app.services.loader import load_document
from app.services.pii_scrubber import scrub_chunks
from app.services.vector_store import upsert_chunks

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("", response_model=IngestResponse)
async def ingest_document(req: IngestRequest):
    collection = req.collection or settings.firestore_collection
    try:
        logger.info("Loading document: %s", req.source)
        text = load_document(req.source)
        chunks = chunk_text(text, source=req.source)
        chunks = scrub_chunks(chunks)      # strip PII before embedding
        embedded = embed_chunks(chunks)
        result = upsert_chunks(embedded, collection=collection)
        return IngestResponse(
            chunks_ingested=result["inserted"],
            collection=collection,
            skipped_duplicates=result["skipped"],
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(e))

