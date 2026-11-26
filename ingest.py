"""
Bulk ingestion CLI — ingest all PDFs and text files from a directory.
"""

import argparse
import pathlib
from app.core.firestore_client import init_firestore
from app.services.loader import load_document
from app.services.chunker import chunk_text
from app.services.embedder import embed_chunks
from app.services.vector_store import upsert_chunks
from app.core.config import settings
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".txt", ".md"}


def ingest_directory(source_dir: str, collection: str):
    path = pathlib.Path(source_dir)
    files = [f for f in path.rglob("*") if f.suffix.lower() in SUPPORTED]
    logger.info("Found %d documents in %s", len(files), source_dir)

    total_inserted = total_skipped = 0
    for file in files:
        logger.info("Processing: %s", file.name)
        try:
            text = load_document(str(file))
            chunks = chunk_text(text, source=file.name)
            embedded = embed_chunks(chunks)
            result = upsert_chunks(embedded, collection=collection)
            total_inserted += result["inserted"]
            total_skipped += result["skipped"]
            logger.info("  ✅ %d inserted, %d skipped", result["inserted"], result["skipped"])
        except Exception as e:
            logger.error("  ❌ Failed: %s — %s", file.name, e)

    logger.info("\n✅ Done — Total inserted: %d | Skipped: %d", total_inserted, total_skipped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bulk document ingestion for RAG app")
    parser.add_argument("--source", required=True, help="Directory containing documents")
    parser.add_argument("--collection", default=settings.firestore_collection)
    args = parser.parse_args()

    init_firestore()
    ingest_directory(args.source, args.collection)

