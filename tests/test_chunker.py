"""
Tests for the chunker service.
"""

from app.services.chunker import chunk_text

SAMPLE_TEXT = (
    "Retrieval-Augmented Generation (RAG) is a technique that combines "
    "information retrieval with language model generation.\n\n"
    "It was introduced to give language models access to external knowledge bases "
    "without retraining the model.\n\n"
    "The pipeline consists of three stages: retrieval, augmentation, and generation."
)


def test_chunk_produces_chunks():
    chunks = chunk_text(SAMPLE_TEXT, source="test.txt")
    assert len(chunks) > 0


def test_chunk_source_set():
    chunks = chunk_text(SAMPLE_TEXT, source="myfile.pdf")
    for c in chunks:
        assert c.source == "myfile.pdf"


def test_chunk_indices_sequential():
    chunks = chunk_text(SAMPLE_TEXT, source="test.txt")
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_chunk_content_non_empty():
    chunks = chunk_text(SAMPLE_TEXT, source="test.txt")
    for c in chunks:
        assert c.content.strip() != ""


def test_custom_chunk_size():
    chunks = chunk_text(SAMPLE_TEXT, source="test.txt", chunk_size=100, overlap=20)
    for c in chunks:
        assert len(c.content) <= 200   # generous upper bound given overlap logic

