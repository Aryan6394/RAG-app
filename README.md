# 🔍 RAG App — Retrieval-Augmented Generation with Firestore & Gemini

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini_API-Free_Tier-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Firestore](https://img.shields.io/badge/Firestore-Vector_Store-FF6F00?style=for-the-badge&logo=firebase&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-Debugged_%26_Deployed-7B2FBE?style=for-the-badge&logo=anthropic&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A production-grade Retrieval-Augmented Generation pipeline built on Google Firestore's native vector search and the Gemini API — entirely within the free tier.**

[Architecture](#-architecture) · [Features](#-features) · [Quick Start](#-quick-start) · [How It Works](#-how-it-works) · [MCP Workflow](#-mcp-deployment--debugging) · [API Reference](#-api-reference)

</div>

---

## 📌 Project Overview

This project implements a **full-stack RAG (Retrieval-Augmented Generation)** system that lets users query a custom document corpus using natural language. Documents are chunked, embedded via Gemini's embedding model, and stored as vectors in **Google Cloud Firestore**. At query time, the system retrieves the most semantically relevant chunks and feeds them into **Gemini's generative model** as grounded context — producing accurate, citation-backed answers.

The entire pipeline was deployed and iteratively debugged using **Model Context Protocol (MCP)**, enabling AI-assisted introspection of Firestore collections, live log analysis, and automated error triage during development.

> **Why this stack?**  
> Firestore's native vector search (K-NN with cosine similarity) eliminates the need for a separate vector database. Gemini's free tier provides enterprise-grade embeddings and generation at zero cost during prototyping. MCP closes the loop by making the AI an active participant in deployment and debugging.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 **Hybrid Search** | Combines BM25 keyword scoring (`rank-bm25`) with Firestore's native `find_nearest` cosine vector search |
| 🔍 **HyDE & Query Expansion** | Optional Hypothetical Document Embedding (HyDE) and multi-variant query rewriting for higher recall |
| 💬 **Conversational Memory** | Multi-turn `/chat` endpoint with per-session history and optional Firestore persistence |
| 🛡️ **Confidence & PII Guard** | Self-evaluating hallucination/grounding check + regex PII scrubbing (emails, phones, PAN, Aadhaar, SSN, cards) |
| 📄 **Document Ingestion** | Automated loading (PDF, TXT, MD, URL), recursive chunking, SHA-256 deduplication, and batch embedding |
| 🤖 **Gemini Integration** | `gemini-3.5-flash-lite` for generation + `gemini-embedding-001` for embeddings (100% free tier) |
| 🔥 **Firestore Vector Store** | No separate vector DB — Firestore handles metadata, vectors, feedback, and sessions natively |
| 🎨 **Streamlit Chat UI** | Interactive web UI with auto-ingest file picker, active-doc scoping, live token streaming, confidence badges, and 👍/👎 feedback |
| 📊 **Analytics & Feedback** | Live prompt/completion token usage tracking (`/analytics` wired into generation & streaming) and user feedback stats (`/feedback/stats`) |
| 🔄 **Streaming & Rate Limits** | SSE token-by-token streaming + `@rate_limited` exponential back-off for 15 RPM free-tier limits |
| 🛠️ **MCP & CI/CD** | Debugged via MCP tools, containerized with Docker, and automated with GitHub Actions (`ruff` + `pytest`) |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG Pipeline                             │
│                                                                 │
│  ┌──────────┐    ┌─────────────┐    ┌──────────────────────┐   │
│  │  Source   │───▶│   Chunker   │───▶│  Gemini Embeddings   │   │
│  │ Documents │    │ (recursive  │    │  gemini-embedding-001  │   │
│  │ PDF / TXT │    │  splitter)  │    │  (768-dim vectors)   │   │
│  └──────────┘    └─────────────┘    └──────────┬───────────┘   │
│                                                 │               │
│                                      ┌──────────▼───────────┐  │
│                                      │   Firestore Vector   │  │
│                                      │       Store          │  │
│                                      │  (native K-NN index) │  │
│                                      └──────────┬───────────┘  │
│                                                 │               │
│  ┌──────────┐    ┌─────────────┐    ┌──────────▼───────────┐   │
│  │  User    │───▶│  Query      │───▶│  Top-K Retrieval     │   │
│  │  Query   │    │  Embedding  │    │  (cosine similarity) │   │
│  └──────────┘    └─────────────┘    └──────────┬───────────┘   │
│                                                 │               │
│                                      ┌──────────▼───────────┐  │
│                                      │  Gemini 3.5 Flash-Lite    │  │
│                                      │  (grounded answer    │  │
│                                      │   + citations)       │  │
│                                      └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

```mermaid
flowchart LR
    subgraph Ingest["📥 Ingestion Pipeline"]
        A[Source Docs\nPDF / TXT] --> B[Text Chunker\nRecursive Splitter]
        B --> C["Gemini\ngemini-embedding-001"]
        C --> D[(Firestore\nVector Store)]
    end

    subgraph Query["🔍 Query Pipeline"]
        E[User Query] --> F["Gemini\ngemini-embedding-001"]
        F --> G[Firestore\nfindNearest K-NN]
        G --> H[Top-K Chunks\n+ Scores]
        H --> I["Gemini 3.5 Flash-Lite\nGrounded Answer"]
        I --> J[Streaming\nResponse + Citations]
    end

    subgraph MCP["🛠️ MCP DevOps Layer"]
        K[MCP Server] --> L[Firestore Inspector]
        K --> M[Log Analyzer]
        K --> N[Auto Error Triage]
    end

    D --> G
    K -.->|"inspect & debug"| D
```

---

## 🚀 Step-by-Step Implementation & Quick Start

### Prerequisites

- Python 3.11+
- A Google Cloud project with **Cloud Firestore API** enabled (Native mode, `(default)` database)
- A **Gemini API key** (free at [aistudio.google.com](https://aistudio.google.com))
- [`gcloud` CLI](https://cloud.google.com/sdk/docs/install) installed

### Step 1 — Clone & Install Dependencies

```bash
git clone https://github.com/yourusername/rag-firestore-gemini.git
cd rag-firestore-gemini
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### Step 2 — Create Firestore Database (Free Tier)

1. Open [Google Cloud Console → Firestore](https://console.cloud.google.com/firestore) and select (or create) your GCP project.
2. Click **Create Database** → choose **Standard / Native mode**.
3. Keep Database ID as **`(default)`** (required for Always Free quota).
4. Set Security Rules to **Restrictive** (the FastAPI server uses the Admin/Server SDK, so public client access stays blocked).
5. Pick a **Region** (e.g., `asia-south1` or `us-central1`) and click **Create**.

### Step 3 — Configure Environment Variables

```bash
cp .env.example .env
```

Fill in your `GEMINI_API_KEY` and `GCP_PROJECT_ID` in `.env` (never commit `.env`):

```dotenv
GEMINI_API_KEY=your_gemini_api_key_here
GCP_PROJECT_ID=your-gcp-project-id
FIRESTORE_COLLECTION=rag_documents
EMBEDDING_MODEL=models/gemini-embedding-001
GENERATION_MODEL=gemini-3.5-flash-lite
CHUNK_SIZE=800
CHUNK_OVERLAP=100
TOP_K=5
```

### Step 4 — Authenticate GCP & Create the 768-dim Vector Index

```powershell
# Authenticate with the same Google account that owns your GCP project
gcloud auth login
gcloud auth application-default login
gcloud config set project your-gcp-project-id

# Create the Firestore vector index (one-time setup)
$env:PYTHONPATH="."          # Windows PowerShell (use `export PYTHONPATH=.` on macOS/Linux)
python scripts/create_vector_index.py

# Verify the index state is READY
gcloud firestore indexes composite list
```

### Step 5 — Run the Backend & Streamlit UI

Open two terminals in the project folder (with `.venv` activated):

```bash
# Terminal 1 — FastAPI backend (Swagger docs at http://127.0.0.1:8000/docs)
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Streamlit chat UI (opens at http://localhost:8501)
streamlit run streamlit_app.py
```

### Step 6 — Ingest & Query

- **Via UI:** Open http://localhost:8501, pick any `.pdf`, `.txt`, or `.md` file using **Browse files** (auto-ingests immediately), and start chatting with live token streaming.
- **Via CLI / API:**
  ```bash
  # Bulk ingest a folder
  python ingest.py --source ./docs --collection rag_documents

  # Query via REST
  curl -X POST http://localhost:8000/query \
    -H "Content-Type: application/json" \
    -d '{"question": "What are the key findings in the document?", "stream": false}'
  ```

### Optional — Run Backend with Docker

```bash
docker build -t rag-firestore-gemini .
docker run -p 8000:8000 --env-file .env rag-firestore-gemini
```

---

## ⚙️ How It Works

### Ingestion Pipeline

1. **Document Loading** — PDFs, Markdown, plain-text files, HTTP/HTTPS URLs, and browser file uploads (`POST /ingest/upload`) are loaded.
2. **Chunking** — Each document is split into overlapping chunks (default: 800 chars, 100-char overlap) using a recursive character splitter to preserve paragraph boundaries.
3. **PII Scrubbing** — Sensitive patterns (emails, phone numbers, Aadhaar, PAN, SSN, credit cards, IPs) are redacted before embedding.
4. **Batch Embedding** — Chunks are embedded in batches of up to 50 per call using `gemini-embedding-001` (`output_dimensionality=768`) via the Gemini API with `@rate_limited` back-off.
5. **Batch Upsert to Firestore** — Chunks are deduplicated via `db.get_all()` and written via `WriteBatch` with hashed `source` + content IDs, `embedding` (`Vector`), `source`, `chunk_index`, and `created_at` (same-named file uploads replace prior chunks automatically).

### Query & Chat Pipeline

1. **Query Enhancement (Optional)** — Expand the question into multiple phrasing variants or generate a hypothetical passage via **HyDE**.
2. **Vector + Hybrid Retrieval** — Firestore's `find_nearest()` performs cosine K-NN search, optionally scoped to an active `source_filter` and fused with **BM25** keyword scores (`hybrid_search.py`).
3. **Conversation Memory** — Recent turns for the `session_id` are prepended to maintain multi-turn context (switching documents in the UI rotates the backend `session_id` while preserving visible chat history).
4. **Grounded Generation, Streaming & Verification** — `gemini-3.5-flash-lite` generates a citation-backed answer with live SSE token-by-token streaming in the Streamlit UI, automatic token usage logging (`token_tracker.py`), and an optional self-evaluated confidence/hallucination check.

---

## 🛠️ MCP Deployment & Debugging

This project leverages **Model Context Protocol (MCP)** as a first-class DevOps tool — turning the AI assistant into an active debugging partner rather than a passive code generator.

### MCP Tools Used

| MCP Tool | Purpose |
|---|---|
| `firestore_read` | Inspect collection schema, verify embeddings were stored correctly |
| `firestore_query` | Run test K-NN queries directly to validate retrieval quality |
| `run_command` | Execute ingestion scripts and monitor stdout/stderr in real time |
| `read_file` | Analyze stack traces and config files during error triage |
| `search_web` | Look up Firestore vector index quota limits and Gemini rate-limit docs |

### Key Debugging Sessions

**Problem 1 — `VectorValue` serialization error**  
Firestore's Python SDK requires embeddings to be passed as `firestore.VectorValue(values)`, not raw Python lists. MCP read the exception traceback, identified the wrong type, and patched `ingest.py` in one shot.

**Problem 2 — Free-tier rate limiting (429 errors)**  
Gemini's free tier allows 15 requests/minute for embeddings. MCP analyzed the logs, calculated the optimal sleep interval, and added exponential back-off with jitter to the batch embedding loop.

**Problem 3 — Firestore vector index `query_scope` & setup**  
`find_nearest()` requires a pre-built 768-dim index with `"query_scope": "COLLECTION"`. MCP detected the `InvalidArgument` and `FAILED_PRECONDITION` errors, updated `create_vector_index.py`, and verified the index reached `READY` via `gcloud`.

**Problem 4 — Retired / slow Gemini models & 768-dim MRL alignment**  
`gemini-1.5-flash` and `gemini-2.5-flash` were retired (`404`), and `gemini-3.8-flash` timed out (>60s) on default thinking. MCP benchmarked available Flash models, switched to `gemini-3.5-flash-lite` (~1.6s), and set `output_dimensionality=768` on `gemini-embedding-001` to match the Firestore index.

**Problem 5 — 120s ingestion timeout on multi-chunk files**  
Single-chunk embedding calls with a 4s rate-limit sleep timed out on larger documents. MCP refactored `embedder.py` to batch 50 chunks per API call and `vector_store.py` to use Firestore `WriteBatch`.

---

## 📁 Project Structure

```
rag-firestore-gemini/
├── .github/workflows/
│   └── ci.yml                 # GitHub Actions CI (ruff, pytest, Docker)
├── app/
│   ├── main.py                # FastAPI entry point & lifespan
│   ├── core/
│   │   ├── config.py          # Pydantic settings (.env)
│   │   ├── firestore_client.py# Singleton Firestore client
│   │   ├── logging.py         # Structured logging
│   │   └── rate_limiter.py    # 15 RPM rate limiter + exponential back-off
│   ├── models/
│   │   └── schemas.py         # Pydantic request/response schemas
│   ├── routes/
│   │   ├── analytics.py       # GET /analytics & session history endpoints
│   │   ├── chat.py            # POST /chat — conversational RAG
│   │   ├── feedback.py        # POST /feedback & GET /feedback/stats
│   │   ├── health.py          # GET /health
│   │   ├── ingest.py          # POST /ingest, /ingest/upload, GET/DELETE /ingest/sources
│   │   └── query.py           # POST /query (SSE streaming)
│   └── services/
│       ├── chunker.py         # Recursive text splitter
│       ├── confidence.py      # Grounding & hallucination checker
│       ├── embedder.py        # Gemini embeddings
│       ├── generator.py       # Gemini generation + streaming
│       ├── hybrid_search.py   # BM25 + vector score fusion
│       ├── hyde.py            # Hypothetical Document Embedding
│       ├── loader.py          # PDF / TXT / MD / URL loader
│       ├── memory.py          # Per-session conversation history
│       ├── pii_scrubber.py    # Regex PII redaction
│       ├── query_expander.py  # Multi-variant query rewriting
│       ├── retriever.py       # Firestore find_nearest K-NN
│       ├── token_tracker.py   # Prompt/completion token logger
│       └── vector_store.py    # Firestore upsert w/ SHA-256 deduplication
├── docs/                      # Drop PDFs/TXTs here for ingestion
├── scripts/
│   ├── create_vector_index.py # One-time Firestore vector index setup
│   └── inspect_firestore.py   # MCP debug CLI (list docs / test K-NN)
├── tests/
│   ├── test_chunker.py
│   ├── test_hybrid_search.py
│   ├── test_memory.py
│   ├── test_pii_scrubber.py
│   └── test_routes.py
├── Dockerfile
├── ingest.py                  # Bulk CLI ingestion entrypoint
├── mcp_config.json            # MCP server config
├── pytest.ini
├── requirements.txt
├── streamlit_app.py           # Streamlit chat UI
└── README.md
```

---

## 📡 API Reference

### `POST /query`

Query the RAG system with a natural language question.

**Request**
```json
{
  "question": "What is the main contribution of this paper?",
  "top_k": 5,
  "stream": true
}
```

**Response** *(streaming)*
```json
{
  "answer": "The main contribution is ...",
  "sources": [
    { "source": "paper.pdf", "chunk_index": 3, "score": 0.92 },
    { "source": "paper.pdf", "chunk_index": 7, "score": 0.88 }
  ]
}
```

### `POST /ingest`

Ingest a document from a URL or file path.

**Request**
```json
{
  "source": "./docs/research_paper.pdf",
  "collection": "rag_documents"
}
```

### `POST /ingest/upload`, `GET /ingest/sources`, `DELETE /ingest/sources`

- `POST /ingest/upload` — Upload a `.pdf`, `.txt`, or `.md` file via `multipart/form-data` (replaces any prior chunks with the same filename).
- `GET /ingest/sources` — List distinct document `source` names currently stored in Firestore.
- `DELETE /ingest/sources` — Delete chunks for a specific `?source=...` or clear all documents.

### `POST /chat`

Conversational RAG with session memory and optional `source_filter`, HyDE, hybrid search, query expansion, and confidence scoring.

**Request**
```json
{
  "question": "How does it handle rate limits?",
  "session_id": "user-123",
  "source_filter": "README.md",
  "top_k": 5,
  "hybrid": true,
  "use_hyde": false,
  "expand_query": false,
  "check_confidence": true
}
```

### `POST /feedback` & `GET /feedback/stats`

Record thumbs up/down ratings (`"up"` / `"down"`) in Firestore and retrieve aggregate approval metrics.

### `GET /analytics` & `GET /analytics/history/{session_id}`

Inspect token usage summaries and retrieve or clear (`DELETE`) per-session conversation history.

### `GET /health`

Returns `200 OK` with Firestore connection status and embedding/generation model info.

---

## 💸 Free Tier Constraints & Mitigations

| Limit | Value | Mitigation |
|---|---|---|
| Gemini Embedding RPM | 15 req/min | Exponential back-off + batch sizing |
| Gemini Generation RPM | 15 req/min | Request queuing |
| Firestore reads/day | 50,000 | Chunk caching by content hash |
| Firestore writes/day | 20,000 | Idempotent upserts (skip if hash exists) |
| Firestore storage | 1 GiB free | Chunk deduplication |

---

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## 🗺️ Roadmap

- [x] Hybrid search (BM25 keyword + vector) for improved recall
- [x] Streamlit chat UI with document upload & feedback
- [x] CI/CD pipeline with GitHub Actions (`ruff`, `pytest`, Docker)
- [ ] Multi-document cross-referencing with knowledge graph overlay
- [ ] Cloud Run deployment with Docker
- [ ] Automatic re-indexing on document updates via Firestore triggers

---

## 🧠 Tech Stack

| Layer | Technology |
|---|---|
| **LLM** | Google Gemini 3.5 Flash-Lite (free tier) |
| **Embeddings** | Google `gemini-embedding-001` (768-dim) |
| **Vector Store** | Google Cloud Firestore (native vector search) |
| **Keyword Search** | `rank-bm25` (BM25Okapi) |
| **API Framework** | FastAPI + Uvicorn |
| **Frontend UI** | Streamlit |
| **DevOps / CI** | Model Context Protocol (MCP), Docker, GitHub Actions, Ruff |
| **Language** | Python 3.11+ |

---

## 📄 License

MIT © 2026 Aryan Singh

---

<div align="center">

**Built with 🔥 Firestore · 🤖 Gemini · 🛠️ MCP**

*Zero vector-DB cost. Full production quality.*

</div>

