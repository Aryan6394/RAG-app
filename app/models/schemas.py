"""
Pydantic schemas for request/response models.
"""


from pydantic import BaseModel, Field

# ── Ingest ──────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    source: str = Field(..., description="File path or URL of the document to ingest.")
    collection: str | None = Field(None, description="Firestore collection override.")

class IngestResponse(BaseModel):
    chunks_ingested: int
    collection: str
    skipped_duplicates: int


# ── Query ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Natural language question.")
    top_k: int | None = Field(5, ge=1, le=20)
    stream: bool | None = Field(True, description="Enable SSE streaming response.")

class SourceChunk(BaseModel):
    source: str
    chunk_index: int
    score: float
    snippet: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    model: str


# ── Chat (conversational RAG) ────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3)
    session_id: str | None = Field(None, description="Conversation session ID.")
    source_filter: str | None = Field(None, description="Optional filename/source to restrict retrieval.")
    top_k: int | None = Field(5, ge=1, le=20)
    stream: bool | None = False
    use_hyde: bool | None = Field(False, description="Use HyDE for embedding.")
    hybrid: bool | None = Field(True, description="Enable hybrid BM25+vector search.")
    expand_query: bool | None = Field(False, description="Expand query into variants.")
    check_confidence: bool | None = Field(False, description="Run hallucination check.")

class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    model: str
    session_id: str
    confidence: float | None = None
    grounded: bool | None = None
    warning: str | None = None
    query_variants: list[str] | None = None


# ── Feedback ─────────────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: str = Field(..., pattern="^(up|down)$")
    comment: str | None = None
    session_id: str | None = None

class FeedbackResponse(BaseModel):
    recorded: bool
    feedback_id: str


# ── Health ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    firestore_connected: bool
    embedding_model: str
    generation_model: str

