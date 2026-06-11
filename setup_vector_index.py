"""
setup_vector_index.py
─────────────────────
One-time script: creates the Atlas Vector Search index on the
vendors collection so $vectorSearch queries work.

Requires an M0 (free) or higher Atlas cluster with Vector Search enabled.

Usage:
  python setup_vector_index.py
"""

import os
import time

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

load_dotenv(override=True)  # .env wins over stale shell exports

EMBED_DIMS = 1024  # voyage-3-large produces 1024-dimensional vectors


def main():
    client = MongoClient(os.environ["MONGO_URI"])
    db = client[os.environ.get("MONGO_DB_NAME", "box_invoices")]
    col = db["vendors"]

    index_name = "vendor_vector_index"

    # Ensure the collection exists (Atlas requires it before creating a search index)
    if "vendors" not in db.list_collection_names():
        db.create_collection("vendors")
        print("📁  Created 'vendors' collection.")

    # Check if index already exists
    existing = list(col.list_search_indexes())
    for idx in existing:
        if idx.get("name") == index_name:
            print(f"✅  Vector search index '{index_name}' already exists.")
            return

    # Create the vector search index
    search_index_model = SearchIndexModel(
        definition={
            "fields": [
                {
                    "type": "vector",
                    "numDimensions": EMBED_DIMS,
                    "path": "embedding",
                    "similarity": "cosine",
                }
            ]
        },
        name=index_name,
        type="vectorSearch",
    )

    print(f"🔧  Creating vector search index '{index_name}' on vendors.embedding...")
    col.create_search_index(model=search_index_model)

    # Wait for the index to become ready
    print("⏳  Waiting for index to become ready (this can take 1-2 minutes)...")
    for _ in range(60):
        indexes = list(col.list_search_indexes())
        for idx in indexes:
            if idx.get("name") == index_name and idx.get("status") == "READY":
                print(f"✅  Vector search index '{index_name}' is READY!")
                return
        time.sleep(5)

    print("⚠️  Index created but not yet READY. It may take a few more minutes on Atlas.")
    print("    You can check status in Atlas UI → Search → Indexes.")


if __name__ == "__main__":
    main()
