"""
POST /ingest — Document ingestion endpoint (path/URL or file upload).
"""

import io
import logging
import pathlib
from typing import Annotated

import pypdf
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from google.cloud.firestore_v1.base_query import FieldFilter

from app.core.config import settings
from app.core.firestore_client import get_db
from app.models.schemas import IngestRequest, IngestResponse
from app.services.chunker import chunk_text
from app.services.embedder import embed_chunks
from app.services.loader import load_document
from app.services.pii_scrubber import scrub_chunks
from app.services.vector_store import upsert_chunks

router = APIRouter()
logger = logging.getLogger(__name__)


def _ingest_text(text: str, source: str, collection: str) -> IngestResponse:
    """Chunk, scrub PII, embed, and upsert extracted text into Firestore."""
    chunks = chunk_text(text, source=source)
    chunks = scrub_chunks(chunks)      # strip PII before embedding
    embedded = embed_chunks(chunks)
    result = upsert_chunks(embedded, collection=collection)
    return IngestResponse(
        chunks_ingested=result["inserted"],
        collection=collection,
        skipped_duplicates=result["skipped"],
    )


def _extract_uploaded_text(filename: str, raw_bytes: bytes) -> str:
    """Extract text from uploaded PDF or plain-text bytes."""
    suffix = pathlib.Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return raw_bytes.decode("utf-8", errors="replace")


@router.post("", response_model=IngestResponse)
async def ingest_document(req: IngestRequest):
    collection = req.collection or settings.firestore_collection
    try:
        logger.info("Loading document: %s", req.source)
        text = load_document(req.source)
        return _ingest_text(text, source=req.source, collection=collection)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload", response_model=IngestResponse)
async def ingest_uploaded_file(
    file: Annotated[UploadFile, File()],
    collection: Annotated[str | None, Form()] = None,
):
    target_collection = collection or settings.firestore_collection
    filename = file.filename or "uploaded_document"
    try:
        logger.info("Ingesting uploaded file: %s", filename)
        raw_bytes = await file.read()
        text = _extract_uploaded_text(filename, raw_bytes)
        if not text.strip():
            raise HTTPException(status_code=400, detail="Uploaded file contains no extractable text.")
        # Replace any previous upload with the same filename (e.g. another README.md)
        db = get_db()
        for old_doc in db.collection(target_collection).where(filter=FieldFilter("source", "==", filename)).stream():
            old_doc.reference.delete()
        return _ingest_text(text, source=filename, collection=target_collection)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("File upload ingestion failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sources")
async def list_sources(collection: str | None = None):
    """List distinct document sources currently stored in Firestore."""
    target = collection or settings.firestore_collection
    db = get_db()
    sources = sorted({doc.to_dict().get("source", "unknown") for doc in db.collection(target).stream()})
    return {"sources": sources}


@router.delete("/sources")
async def delete_sources(source: str | None = None, collection: str | None = None):
    """Delete documents for a specific source, or all documents if source is omitted."""
    target = collection or settings.firestore_collection
    db = get_db()
    col_ref = db.collection(target)
    query = col_ref.where(filter=FieldFilter("source", "==", source)) if source else col_ref
    deleted = 0
    for doc in query.stream():
        doc.reference.delete()
        deleted += 1
    logger.info("Deleted %d chunks (source=%s)", deleted, source or "ALL")
    return {"deleted": deleted, "source": source or "ALL"}

