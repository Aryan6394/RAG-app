"""
Firestore inspector — list documents, check embeddings, run test K-NN queries.
Useful during MCP-driven debugging sessions.
"""

import argparse
from app.core.firestore_client import init_firestore, get_db
from app.core.config import settings
from app.services.embedder import embed_query
from app.services.retriever import retrieve_chunks


def list_docs(limit: int = 10):
    db = get_db()
    docs = db.collection(settings.firestore_collection).limit(limit).stream()
    for doc in docs:
        d = doc.to_dict()
        emb = d.get("embedding", [])
        print(f"  ID: {doc.id}")
        print(f"  Source: {d.get('source')} | Chunk: {d.get('chunk_index')}")
        print(f"  Embedding dims: {len(emb)}")
        print(f"  Snippet: {d.get('content', '')[:80]}…\n")


def test_query(question: str, top_k: int = 5):
    print(f"\n🔍 Query: {question}")
    vec = embed_query(question)
    chunks = retrieve_chunks(vec, top_k=top_k)
    for i, c in enumerate(chunks, 1):
        print(f"  [{i}] Score={c['score']:.4f} | {c['source']}#{c['chunk_index']}")
        print(f"      {c['content'][:120]}…\n")


if __name__ == "__main__":
    init_firestore()
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    ls = sub.add_parser("list", help="List documents in the collection")
    ls.add_argument("--limit", type=int, default=10)

    qry = sub.add_parser("query", help="Run a test K-NN query")
    qry.add_argument("question")
    qry.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    if args.cmd == "list":
        list_docs(args.limit)
    elif args.cmd == "query":
        test_query(args.question, args.top_k)
    else:
        parser.print_help()

