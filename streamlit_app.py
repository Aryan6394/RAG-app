"""
Streamlit Chat UI for the RAG App.
Run with: streamlit run streamlit_app.py
Free: Streamlit is open-source, runs locally.
"""

import streamlit as st
import requests
import json
import uuid

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="RAG App — Firestore + Gemini",
    page_icon="🔍",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    top_k = st.slider("Top-K chunks", 1, 10, 5)
    use_hyde = st.toggle("HyDE (better retrieval)", value=False)
    use_hybrid = st.toggle("Hybrid search (BM25 + vector)", value=True)
    expand_q = st.toggle("Query expansion", value=False)
    check_conf = st.toggle("Confidence / hallucination check", value=False)
    st.divider()

    st.subheader("📄 Ingest a document")
    st.session_state.setdefault("uploader_key", 0)
    uploaded_file = st.file_uploader(
        "Select a file (auto-ingests on upload)",
        type=["pdf", "txt", "md"],
        key=f"uploader_{st.session_state['uploader_key']}",
    )
    if uploaded_file is not None:
        file_key = f"{uploaded_file.name}:{uploaded_file.size}"
        if file_key != st.session_state.get("last_ingested_file"):
            with st.spinner(f"Ingesting `{uploaded_file.name}`…"):
                try:
                    r = requests.post(
                        f"{API_BASE}/ingest/upload",
                        files={
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                uploaded_file.type or "application/octet-stream",
                            )
                        },
                        timeout=120,
                    )
                    if r.ok:
                        data = r.json()
                        st.session_state["last_ingested_file"] = file_key
                        st.session_state["active_source"] = uploaded_file.name
                        st.session_state["prev_source"] = uploaded_file.name
                        st.session_state.session_id = str(uuid.uuid4())
                        st.session_state["last_ingest_msg"] = (
                            f"✅ `{uploaded_file.name}`: {data['chunks_ingested']} chunks ingested."
                        )
                        st.rerun()
                    else:
                        detail = r.json().get("detail", r.text) if "application/json" in r.headers.get("content-type", "") else r.text
                        st.error(detail)
                except Exception as e:
                    st.error(str(e))

    if st.session_state.get("last_ingest_msg"):
        st.success(st.session_state["last_ingest_msg"])

    url_source = st.text_input("Or paste a URL (optional)")
    if st.button("Ingest URL"):
        if not url_source.strip():
            st.warning("Please enter a URL.")
        else:
            with st.spinner("Ingesting URL…"):
                try:
                    r = requests.post(
                        f"{API_BASE}/ingest",
                        json={"source": url_source.strip()},
                        timeout=120,
                    )
                    if r.ok:
                        data = r.json()
                        target_name = url_source.strip()
                        st.session_state["active_source"] = target_name
                        st.session_state["prev_source"] = target_name
                        st.session_state.session_id = str(uuid.uuid4())
                        st.session_state["last_ingest_msg"] = (
                            f"✅ `{target_name}`: {data['chunks_ingested']} chunks ingested."
                        )
                        st.rerun()
                    else:
                        detail = r.json().get("detail", r.text) if "application/json" in r.headers.get("content-type", "") else r.text
                        st.error(detail)
                except Exception as e:
                    st.error(str(e))

    st.divider()
    st.subheader("📌 Active document")
    try:
        doc_sources = requests.get(f"{API_BASE}/ingest/sources", timeout=5).json().get("sources", [])
    except Exception:
        doc_sources = []

    if not doc_sources:
        st.info("No documents uploaded yet. Upload a document above to start querying.")
        st.session_state["active_source"] = "All documents"
    else:
        options = ["All documents", *doc_sources]
        default_source = st.session_state.get("active_source", "All documents")
        if default_source not in options:
            default_source = "All documents"
        selected_source = st.selectbox(
            "Scope answers to:",
            options,
            index=options.index(default_source),
        )
        if selected_source != st.session_state.get("prev_source", default_source):
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state["prev_source"] = selected_source
        st.session_state["active_source"] = selected_source

    if st.button("🗑️ Clear all documents"):
        try:
            requests.delete(f"{API_BASE}/ingest/sources", timeout=15)
            st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
            st.session_state.pop("last_ingested_file", None)
            st.session_state.pop("last_ingest_msg", None)
            st.session_state.pop("prev_source", None)
            st.session_state["active_source"] = "All documents"
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()
        except Exception as e:
            st.error(str(e))

    st.divider()
    if st.button("🗑️ Clear conversation"):
        session_id = st.session_state.get("session_id", "")
        if session_id:
            requests.delete(f"{API_BASE}/analytics/history/{session_id}", timeout=10)
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    st.divider()
    st.subheader("📊 Token usage")
    if st.button("Refresh stats"):
        try:
            stats = requests.get(f"{API_BASE}/analytics", timeout=5).json()
            st.metric("Total requests", stats.get("total_requests", 0))
            st.metric("Total tokens", stats.get("total_tokens", 0))
            st.metric("Avg tokens/req", stats.get("avg_tokens_per_request", 0))
        except Exception:
            st.warning("API not running.")

# ── Session init ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# ── Chat header ───────────────────────────────────────────────────────────────
st.title("🔍 RAG App — Firestore + Gemini")
st.caption(f"Session `{st.session_state.session_id[:8]}…` · Model: gemini-3.5-flash-lite · Store: Firestore")

# ── Render history ────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 {len(msg['sources'])} source(s)"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['source']}** · chunk {src['chunk_index']} · "
                        f"score `{src['score']:.3f}`\n\n> {src['snippet']}"
                    )
        if msg.get("warning"):
            st.warning(f"⚠️ {msg['warning']}")
        if msg.get("confidence") is not None:
            colour = "green" if msg["confidence"] > 0.7 else "orange" if msg["confidence"] > 0.4 else "red"
            st.markdown(f"Confidence: :{colour}[{int(msg['confidence']*100)}%]")

# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask anything about your documents…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        sources = []
        warning = None
        confidence_val = None

        use_stream = not check_conf
        try:
            with requests.post(
                f"{API_BASE}/chat",
                json={
                    "question": prompt,
                    "session_id": st.session_state.session_id,
                    "source_filter": None if st.session_state.get("active_source", "All documents") == "All documents" else st.session_state["active_source"],
                    "top_k": top_k,
                    "stream": use_stream,
                    "use_hyde": use_hyde,
                    "hybrid": use_hybrid,
                    "expand_query": expand_q,
                    "check_confidence": check_conf,
                },
                stream=use_stream,
                timeout=60,
            ) as r:
                if not r.ok:
                    full_answer = f"❌ API Error ({r.status_code}): {r.text}"
                elif use_stream:
                    for raw_line in r.iter_lines(decode_unicode=True):
                        if not raw_line or not raw_line.startswith("data: "):
                            continue
                        event = json.loads(raw_line[6:])
                        if "token" in event:
                            full_answer += event["token"]
                            placeholder.markdown(full_answer + "▌")
                        elif event.get("done"):
                            sources = event.get("sources", [])
                else:
                    data = r.json()
                    full_answer = data.get("answer", "")
                    sources = data.get("sources", [])
                    warning = data.get("warning")
                    confidence_val = data.get("confidence")

                    if data.get("query_variants"):
                        st.caption(f"🔄 Query variants: {' | '.join(data['query_variants'])}")

        except Exception as e:
            full_answer = f"❌ Error connecting to API: {e}"

        placeholder.markdown(full_answer)

        if sources:
            with st.expander(f"📎 {len(sources)} source(s)"):
                for src in sources:
                    st.markdown(
                        f"**{src['source']}** · chunk {src['chunk_index']} · "
                        f"score `{src['score']:.3f}`\n\n> {src['snippet']}"
                    )
        if warning:
            st.warning(f"⚠️ {warning}")
        if confidence_val is not None:
            colour = "green" if confidence_val > 0.7 else "orange" if confidence_val > 0.4 else "red"
            st.markdown(f"Confidence: :{colour}[{int(confidence_val*100)}%]")

        # Feedback buttons
        col1, col2, _ = st.columns([1, 1, 8])
        if col1.button("👍", key=f"up_{len(st.session_state.messages)}"):
            requests.post(f"{API_BASE}/feedback", json={
                "question": prompt, "answer": full_answer,
                "rating": "up", "session_id": st.session_state.session_id
            }, timeout=5)
            st.toast("Thanks for the feedback!")
        if col2.button("👎", key=f"dn_{len(st.session_state.messages)}"):
            requests.post(f"{API_BASE}/feedback", json={
                "question": prompt, "answer": full_answer,
                "rating": "down", "session_id": st.session_state.session_id
            }, timeout=5)
            st.toast("Noted — we'll improve!")

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer,
        "sources": sources,
        "warning": warning,
        "confidence": confidence_val,
    })
