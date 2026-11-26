"""
One-time script: create the Firestore vector index required for find_nearest().
Run once before ingesting documents.
"""

import sys
from google.cloud.firestore_admin_v1 import FirestoreAdminClient
from app.core.config import settings


def create_vector_index():
    client = FirestoreAdminClient()
    parent = f"projects/{settings.gcp_project_id}/databases/(default)/collectionGroups/{settings.firestore_collection}"

    index = {
        "query_scope": "COLLECTION",
        "fields": [
            {
                "field_path": "embedding",
                "vector_config": {
                    "dimension": 768,
                    "flat": {},
                },
            }
        ]
    }

    print(f"Creating vector index on '{settings.firestore_collection}.embedding' (768-dim)…")
    operation = client.create_index(parent=parent, index=index)
    print("Index creation started. This may take a few minutes.")
    result = operation.result(timeout=300)
    print(f"✅ Index created: {result.name}")


if __name__ == "__main__":
    create_vector_index()

