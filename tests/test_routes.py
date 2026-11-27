"""
Tests for the FastAPI routes (uses TestClient — no real Firestore/Gemini calls).
"""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@patch("app.routes.health.get_db")
def test_health_ok(mock_db):
    mock_col = MagicMock()
    mock_col.limit.return_value.get.return_value = []
    mock_db.return_value.collection.return_value = mock_col
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@patch("app.routes.query.embed_query", return_value=[0.1] * 768)
@patch("app.routes.query.retrieve_chunks", return_value=[
    {"content": "RAG is great.", "source": "doc.pdf", "chunk_index": 0, "score": 0.95}
])
@patch("app.routes.query.generate_answer", return_value="RAG stands for Retrieval-Augmented Generation.")
def test_query_no_stream(mock_gen, mock_ret, mock_emb):
    resp = client.post("/query", json={"question": "What is RAG?", "stream": False})
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert len(data["sources"]) == 1


@patch("app.routes.ingest.load_document", return_value="Some document text.")
@patch("app.routes.ingest.chunk_text", return_value=[])
@patch("app.routes.ingest.embed_chunks", return_value=[])
@patch("app.routes.ingest.upsert_chunks", return_value={"inserted": 3, "skipped": 0})
def test_ingest(mock_upsert, mock_embed, mock_chunk, mock_load):
    resp = client.post("/ingest", json={"source": "docs/paper.pdf"})
    assert resp.status_code == 200
    assert resp.json()["chunks_ingested"] == 3


@patch("app.routes.ingest.get_db")
@patch("app.routes.ingest.chunk_text", return_value=[])
@patch("app.routes.ingest.embed_chunks", return_value=[])
@patch("app.routes.ingest.upsert_chunks", return_value={"inserted": 2, "skipped": 0})
def test_ingest_upload(mock_upsert, mock_embed, mock_chunk, mock_db):
    mock_db.return_value.collection.return_value.where.return_value.stream.return_value = []
    resp = client.post(
        "/ingest/upload",
        files={"file": ("notes.txt", b"Hello RAG world!", "text/plain")},
    )
    assert resp.status_code == 200
    assert resp.json()["chunks_ingested"] == 2


@patch("app.routes.ingest.get_db")
def test_list_and_delete_sources(mock_db):
    doc1 = MagicMock()
    doc1.to_dict.return_value = {"source": "a.pdf"}
    doc2 = MagicMock()
    doc2.to_dict.return_value = {"source": "b.txt"}
    mock_col = MagicMock()
    mock_col.stream.return_value = [doc1, doc2]
    mock_db.return_value.collection.return_value = mock_col

    ls = client.get("/ingest/sources")
    assert ls.status_code == 200
    assert ls.json()["sources"] == ["a.pdf", "b.txt"]

    dl = client.delete("/ingest/sources")
    assert dl.status_code == 200
    assert dl.json()["deleted"] == 2


@patch("app.routes.chat.embed_query", return_value=[0.1] * 768)
@patch("app.routes.chat.retrieve_chunks", return_value=[
    {"content": "Firestore supports vector search.", "source": "doc.pdf", "chunk_index": 0, "score": 0.91}
])
@patch("app.routes.chat.hybrid_search.hybrid_search", return_value=[
    {"content": "Firestore supports vector search.", "source": "doc.pdf", "chunk_index": 0, "score": 0.93}
])
@patch("app.routes.chat.generate_answer", return_value="Firestore supports native vector search [Source 1].")
@patch("app.routes.chat.confidence.score_answer", return_value={"confidence": 0.95, "grounded": True, "warning": None})
def test_chat_endpoint(mock_conf, mock_gen, mock_hyb, mock_ret, mock_emb):
    resp = client.post(
        "/chat",
        json={
            "question": "Does Firestore support vector search?",
            "session_id": "test-chat-1",
            "stream": False,
            "hybrid": True,
            "check_confidence": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == "test-chat-1"
    assert data["confidence"] == 0.95
    assert data["grounded"] is True
    assert len(data["sources"]) == 1


@patch("app.routes.feedback.get_db")
def test_feedback_submit_and_stats(mock_db):
    mock_doc_ref = MagicMock()
    mock_doc_ref.id = "fb-123"
    mock_col = MagicMock()
    mock_col.add.return_value = (None, mock_doc_ref)

    fake_doc = MagicMock()
    fake_doc.to_dict.return_value = {"rating": "up"}
    mock_col.stream.return_value = [fake_doc]
    mock_db.return_value.collection.return_value = mock_col

    post_resp = client.post(
        "/feedback",
        json={"question": "What is RAG?", "answer": "RAG is...", "rating": "up", "session_id": "s1"},
    )
    assert post_resp.status_code == 200
    assert post_resp.json() == {"recorded": True, "feedback_id": "fb-123"}

    stats_resp = client.get("/feedback/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.json()["thumbs_up"] == 1
    assert stats_resp.json()["approval_rate"] == 100.0


def test_analytics_and_session_history():
    client.delete("/analytics/history/test-chat-1")
    hist_resp = client.get("/analytics/history/test-chat-1")
    assert hist_resp.status_code == 200
    assert hist_resp.json()["turns"] == []

    analytics_resp = client.get("/analytics")
    assert analytics_resp.status_code == 200
    assert "total_requests" in analytics_resp.json()


