"""
scripts/migrate_vendors_to_collation.py
───────────────────────────────────────
One-time migration: rebuild the `vendors` collection with a
case-insensitive default collation so the unique B-tree index on
`vendor_name` can serve case-insensitive lookups without `$regex`.

Why this exists:
  * The MongoDB MCP server does not expose a `collation` parameter on
    its find / count / aggregate / update tools.
  * Collection-level default collation IS honoured by MCP queries
    (verified by probe).
  * `db.collMod` cannot change a collection's defaultCollation — the
    only path is drop + recreate.

What it does:
  1. Snapshot all docs to `vendors_backup_<ts>` AND
     `backups/vendors_backup_<ts>.json` on disk.
  2. Drop `vendors` (this destroys both Atlas Search indexes too).
  3. Recreate with `collation={locale: "en", strength: 2}`.
  4. Re-insert the snapshot.
  5. Recreate unique B-tree index on `vendor_name` (inherits collation).
  6. Recreate the two Atlas Search indexes (text + vector) and wait READY.
  7. Verify case-mismatch lookups hit + the unique index rejects dupes.

Idempotency: if `vendors` already has the target default collation,
the script exits early with a no-op message.

Usage:
  python scripts/migrate_vendors_to_collation.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient
from pymongo.errors import DuplicateKeyError, OperationFailure
from pymongo.operations import SearchIndexModel

load_dotenv(override=True)

DB_NAME = os.environ.get("MONGO_DB_NAME", "box_invoices")
COLLECTION = "vendors"
TARGET_COLLATION = {"locale": "en", "strength": 2}

VENDOR_SEARCH_INDEX = "vendor_text_search"
VENDOR_VECTOR_INDEX = "vendor_vector_index"
EMBED_DIMS = 1024  # voyage-3-large

BACKUP_DIR = Path("backups")


def _now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _collation_equal(actual: dict | None, target: dict) -> bool:
    """Two collations are equivalent if locale + strength agree.

    MongoDB enriches the stored collation with defaults (caseLevel, alternate,
    etc.) so we can't compare them byte-for-byte.
    """
    if not actual:
        return False
    return (actual.get("locale") == target["locale"]
            and actual.get("strength") == target["strength"])


def _wait_search_index_ready(col, name: str, timeout_s: int = 180) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for idx in col.list_search_indexes():
            if idx.get("name") == name and idx.get("status") == "READY":
                return True
        time.sleep(3)
    return False


def main() -> int:
    client = MongoClient(os.environ["MONGO_URI"])
    db = client[DB_NAME]

    print(f"── Inspecting current `{COLLECTION}` ──")
    meta = next(db.list_collections(filter={"name": COLLECTION}), None)
    if meta is None:
        print(f"  collection missing — nothing to migrate")
        return 0
    current_collation = (meta.get("options") or {}).get("collation")
    print(f"  default_collation: {current_collation or '(none)'}")

    if _collation_equal(current_collation, TARGET_COLLATION):
        print(f"✓ Already on target collation — no-op.")
        return 0

    src = db[COLLECTION]
    snapshot = list(src.find({}))
    print(f"  doc count: {len(snapshot)}")

    # 1) snapshots
    BACKUP_DIR.mkdir(exist_ok=True)
    tag = _now_tag()
    backup_coll = f"vendors_backup_{tag}"
    backup_path = BACKUP_DIR / f"vendors_backup_{tag}.json"

    print(f"\n── 1. Snapshot ──")
    if snapshot:
        db[backup_coll].insert_many([dict(d) for d in snapshot])
        print(f"  → collection: {backup_coll} ({db[backup_coll].count_documents({})} docs)")
    backup_path.write_text(json.dumps(snapshot, default=str, indent=2))
    print(f"  → file:       {backup_path}")

    # 2) drop
    print(f"\n── 2. Dropping `{COLLECTION}` (Atlas Search indexes will be destroyed) ──")
    src.drop()

    # 3) recreate with default collation
    print(f"\n── 3. Recreating `{COLLECTION}` with default collation {TARGET_COLLATION} ──")
    db.create_collection(COLLECTION, collation=TARGET_COLLATION)
    new = db[COLLECTION]
    refreshed_meta = next(db.list_collections(filter={"name": COLLECTION}), None)
    print(f"  stored collation: {(refreshed_meta.get('options') or {}).get('collation')}")

    # 4) re-insert
    if snapshot:
        print(f"\n── 4. Re-inserting {len(snapshot)} docs ──")
        try:
            new.insert_many([dict(d) for d in snapshot])
        except DuplicateKeyError as exc:
            print(f"  ⚠️  Duplicate key during re-insert (case-collision exposed by collation): {exc}")
            print("      Cleanup the duplicates in the backup and re-run.")
            return 2
        print(f"  → inserted {new.count_documents({})}")

    # 5) recreate unique B-tree index (inherits collation)
    print(f"\n── 5. Recreating unique B-tree index on vendor_name ──")
    new.create_index([("vendor_name", ASCENDING)], unique=True)
    for idx in new.list_indexes():
        if idx["name"] == "vendor_name_1":
            print(f"  collation: {idx.get('collation')}")

    # 6) recreate Atlas Search + Vector Search indexes
    print(f"\n── 6. Recreating Atlas Search indexes ──")
    text_model = SearchIndexModel(
        definition={
            "mappings": {
                "dynamic": False,
                "fields": {
                    "vendor_name": [
                        {"type": "string", "analyzer": "lucene.standard"},
                        {"type": "autocomplete", "analyzer": "lucene.standard"},
                    ],
                },
            },
        },
        name=VENDOR_SEARCH_INDEX,
    )
    vector_model = SearchIndexModel(
        definition={
            "fields": [{
                "type": "vector",
                "numDimensions": EMBED_DIMS,
                "path": "embedding",
                "similarity": "cosine",
            }],
        },
        name=VENDOR_VECTOR_INDEX,
        type="vectorSearch",
    )
    try:
        new.create_search_index(model=text_model)
        print(f"  ✓ requested {VENDOR_SEARCH_INDEX}")
    except OperationFailure as exc:
        print(f"  ⚠ {VENDOR_SEARCH_INDEX} create failed: {exc}")
    try:
        new.create_search_index(model=vector_model)
        print(f"  ✓ requested {VENDOR_VECTOR_INDEX}")
    except OperationFailure as exc:
        print(f"  ⚠ {VENDOR_VECTOR_INDEX} create failed: {exc}")

    print(f"\n  waiting for both to become READY (up to 3 min each, in parallel)...")
    text_ready = _wait_search_index_ready(new, VENDOR_SEARCH_INDEX)
    vec_ready = _wait_search_index_ready(new, VENDOR_VECTOR_INDEX)
    print(f"  {VENDOR_SEARCH_INDEX}: {'READY' if text_ready else 'NOT READY (continue checking in Atlas UI)'}")
    print(f"  {VENDOR_VECTOR_INDEX}: {'READY' if vec_ready else 'NOT READY (continue checking in Atlas UI)'}")

    # 7) verify
    print(f"\n── 7. Verify ──")
    sample = new.find_one({}, {"vendor_name": 1, "_id": 0})
    if sample:
        original = sample["vendor_name"]
        for variant in (original, original.lower(), original.upper(), original.swapcase()):
            hit = new.find_one({"vendor_name": variant}, {"vendor_name": 1, "_id": 0})
            print(f"  '{variant}'  →  {'HIT' if hit else 'MISS'}")

        try:
            new.insert_one({"vendor_name": original.lower(), "_probe": True})
            print("  ❌ duplicate insert SUCCEEDED — collation not enforcing uniqueness")
            return 3
        except DuplicateKeyError:
            print(f"  ✓ duplicate insert rejected (case-insensitive uniqueness enforced)")

    print(f"\n✅ Migration complete.")
    print(f"   Backup collection: {backup_coll}")
    print(f"   Backup file:       {backup_path}")
    print(f"   Doc count:         {new.count_documents({})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
