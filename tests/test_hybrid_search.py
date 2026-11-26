"""Tests for hybrid search scoring logic (mocked Firestore)."""
from unittest.mock import MagicMock, patch

FAKE_CHUNKS = [
    {"content": "RAG is a retrieval technique", "source": "doc.pdf", "chunk_index": 0, "score": 0.9},
    {"content": "Gemini is a large language model", "source": "doc.pdf", "chunk_index": 1, "score": 0.7},
]

FAKE_FIRESTORE_DOCS = [
    {"content": c["content"], "source": c["source"], "chunk_index": c["chunk_index"]}
    for c in FAKE_CHUNKS
]


@patch("app.services.hybrid_search.get_db")
def test_hybrid_returns_top_k(mock_db):
    mock_col = MagicMock()
    mock_docs = []
    for d in FAKE_FIRESTORE_DOCS:
        m = MagicMock()
        m.to_dict.return_value = d
        m.id = f"{d['source']}_{d['chunk_index']}"
        mock_docs.append(m)
    mock_col.stream.return_value = mock_docs
    mock_db.return_value.collection.return_value = mock_col

    from app.services.hybrid_search import hybrid_search
    results = hybrid_search("What is RAG?", [0.1] * 768, FAKE_CHUNKS, top_k=2)
    assert len(results) <= 2
    assert all("score" in r for r in results)


@patch("app.services.hybrid_search.get_db")
def test_hybrid_scores_sorted(mock_db):
    mock_col = MagicMock()
    mock_docs = []
    for d in FAKE_FIRESTORE_DOCS:
        m = MagicMock()
        m.to_dict.return_value = d
        m.id = f"{d['source']}_{d['chunk_index']}"
        mock_docs.append(m)
    mock_col.stream.return_value = mock_docs
    mock_db.return_value.collection.return_value = mock_col

    from app.services.hybrid_search import hybrid_search
    results = hybrid_search("What is RAG?", [0.1] * 768, FAKE_CHUNKS, top_k=5)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
