"""
mongo_client.py
───────────────
Data-access layer with three capabilities:

  ap_documents — polymorphic collection that stores invoices, purchase
                 orders, and goods receipts as one document type with a
                 `doc_type` discriminator. Single round-trip reads.
  vendors      — one document per unique vendor (the agent's "memory")
  vector       — Voyage AI embeddings + Atlas Vector Search for semantic
                 vendor lookup ("Have we seen this vendor before?")

The polymorphic `ap_documents` collection collapses the older split of
`invoices` / `purchase_orders` / `receipts` into one place. Reads filter
by `doc_type` (`invoice` | `purchase_order` | `receipt`).

Runtime CRUD goes through the MongoDB MCP Server via `mcp_data`; PyMongo
is retained only for one-time bootstrap (Atlas Search / index creation)
and for the legacy collection accessors used by the migration script.

Claude calls these functions as tools via agent.py.
"""

import logging
import os
import re
import threading
import time
from datetime import datetime, timezone

import voyageai
from bson import ObjectId
from dotenv import load_dotenv
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.collection import Collection
from pymongo.operations import SearchIndexModel

from mcp_data import (
    mcp_aggregate,
    mcp_count,
    mcp_delete_many,
    mcp_find_many,
    mcp_find_one,
    mcp_insert_one,
    mcp_update_one,
)

VENDOR_SEARCH_INDEX = "vendor_text_search"
VENDOR_VECTOR_INDEX = "vendor_vector_index"

# Polymorphic AP document collection (invoices + POs + receipts in one place).
AP_DOCUMENTS_COLLECTION = os.environ.get("AP_DOCUMENTS_COLLECTION", "ap_documents")
DOC_TYPE_INVOICE = "invoice"
DOC_TYPE_PURCHASE_ORDER = "purchase_order"
DOC_TYPE_RECEIPT = "receipt"

# Atlas Search fuzzy edit distance (Damerau-Levenshtein). 2 is the Lucene max
# and the documented sweet spot for catching typos in short names.
VENDOR_FUZZY_MAX_EDITS = int(os.environ.get("VENDOR_FUZZY_MAX_EDITS", "2"))

# Confidence threshold for the vector-based semantic fallback in find_vendor.
# Cosine similarity scores returned by Atlas Vector Search are in [0, 1].
VENDOR_VECTOR_THRESHOLD = float(os.environ.get("VENDOR_VECTOR_THRESHOLD", "0.85"))

# Whole-name character-similarity floor for accepting an Atlas Search fuzzy
# hit as "this is the same vendor". Atlas Search's fuzzy text operator scores
# per-token, so two vendor names sharing a single common word ("Office",
# "Inc", "LLC") will produce a hit even when the overall strings are nothing
# alike (e.g. "Northwind Office Equipment" vs "Acme Office Supplies",
# similarity ~0.31). Without this floor, find_vendor returns those junk hits
# as `atlas_fuzzy` and downstream agents flag legitimate new vendors as
# fuzzy-matching some unrelated incumbent. 0.75 keeps room for real typos
# ("Globex Consultng LLC" vs "Globex Consulting LLC" ≈ 0.95) while rejecting
# common-word noise.
VENDOR_FUZZY_NAME_SIMILARITY_MIN = float(
    os.environ.get("VENDOR_FUZZY_NAME_SIMILARITY_MIN", "0.75")
)


_VENDOR_NAME_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _normalize_vendor_name(name: str) -> str:
    """Strip punctuation, lowercase, collapse whitespace — for similarity only."""
    return _VENDOR_NAME_NON_ALNUM.sub(" ", (name or "").lower()).strip()


def _damerau_levenshtein(a: str, b: str) -> int:
    """Edit distance with transposition. Small inputs, plain DP is fine."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + cost,
            )
            if (i > 1 and j > 1 and a[i - 1] == b[j - 2]
                    and a[i - 2] == b[j - 1]):
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + cost)
    return d[la][lb]


def vendor_name_similarity(a: str, b: str) -> float:
    """Normalized [0,1] character similarity between two vendor names."""
    na, nb = _normalize_vendor_name(a), _normalize_vendor_name(b)
    if not na or not nb:
        return 0.0
    dist = _damerau_levenshtein(na, nb)
    return 1.0 - (dist / max(len(na), len(nb)))

load_dotenv(override=True)  # .env wins over stale shell exports
log = logging.getLogger(__name__)

_client: MongoClient | None = None
_voyage: voyageai.Client | None = None

EMBED_MODEL = "voyage-3-large"
EMBED_DIMS = 1024


def _db():
    global _client
    if _client is None:
        _client = MongoClient(os.environ["MONGO_URI"])
    return _client[os.environ.get("MONGO_DB_NAME", "box_invoices")]


def _vo() -> voyageai.Client:
    global _voyage
    if _voyage is None:
        _voyage = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
    return _voyage


_VENDORS_INDEXES_READY = False

# Required default collation on the `vendors` collection.  The collation MUST be
# applied at createCollection time (collMod cannot change it) so that the unique
# B-tree index on vendor_name and every MCP-side find/count/update inherits
# case-insensitive matching without a $regex.  See
# scripts/migrate_vendors_to_collation.py for the one-time migration.
VENDORS_DEFAULT_COLLATION = {"locale": "en", "strength": 2}


def _vendors() -> Collection:
    global _VENDORS_INDEXES_READY
    col = _db()["vendors"]
    if _VENDORS_INDEXES_READY:
        return col
    _check_vendors_collation(col)
    col.create_index([("vendor_name", ASCENDING)], unique=True)
    _ensure_vendor_search_index(col)
    _VENDORS_INDEXES_READY = True
    return col


def _check_vendors_collation(col: Collection) -> None:
    """Warn loudly if `vendors` was created without the required default collation.

    The codebase assumes the collection-level default collation is in place so
    that plain-equality MCP queries match case-insensitively.  If it's missing,
    queries silently become case-sensitive and the unique index lets in dupes.
    """
    try:
        meta = next(col.database.list_collections(filter={"name": col.name}), None)
        actual = ((meta or {}).get("options") or {}).get("collation") or {}
        if (actual.get("locale") != VENDORS_DEFAULT_COLLATION["locale"]
                or actual.get("strength") != VENDORS_DEFAULT_COLLATION["strength"]):
            log.warning(
                "⚠️  `%s` is missing default collation %s. "
                "Run scripts/migrate_vendors_to_collation.py — case-insensitive "
                "lookups and uniqueness will not work correctly until then.",
                col.name, VENDORS_DEFAULT_COLLATION,
            )
    except Exception as exc:
        log.debug("collation check skipped (%s)", exc)


# ── Polymorphic AP documents ─────────────────────────────────────────────────
#
# All three AP document types (invoice / PO / receipt) live in a single
# `ap_documents` collection keyed on the (globally-unique) Box file id and
# discriminated by `doc_type`. The compound indexes below are all sparse so
# they only carry entries for the doc types that actually use the field.

_AP_DOCS_INDEXES_READY = False


def _ap_documents() -> Collection:
    """The polymorphic AP collection (invoice / PO / receipt)."""
    global _AP_DOCS_INDEXES_READY
    col = _db()[AP_DOCUMENTS_COLLECTION]
    if _AP_DOCS_INDEXES_READY:
        return col
    col.create_index([("box_file_id", ASCENDING)], unique=True)
    col.create_index([("doc_type", ASCENDING)])
    col.create_index([("doc_type", ASCENDING), ("vendor_name", ASCENDING)])
    col.create_index([("doc_type", ASCENDING), ("scenario_id", ASCENDING)],
                     sparse=True)
    col.create_index([("doc_type", ASCENDING), ("po_number", ASCENDING)],
                     sparse=True)
    col.create_index([("doc_type", ASCENDING), ("po_reference", ASCENDING)],
                     sparse=True)
    col.create_index([("doc_type", ASCENDING), ("linked_po_number", ASCENDING)],
                     sparse=True)
    col.create_index([("doc_type", ASCENDING), ("invoice_date", ASCENDING)],
                     sparse=True)
    # Recent-N feeds and dashboard "newest first" sort over a doc_type slice.
    col.create_index([("doc_type", ASCENDING), ("_updated_at", DESCENDING)])
    col.create_index([("doc_type", ASCENDING), ("_created_at", DESCENDING)])
    _AP_DOCS_INDEXES_READY = True
    return col


# ── Legacy collection accessors (migration source only) ──────────────────────
# These point at the pre-polymorphic collections. Production reads/writes go
# through _ap_documents(). Kept so migrate_legacy_to_ap_documents() and any
# admin scripts can still see what's there.

def _legacy_invoices() -> Collection:
    return _db()[os.environ.get("MONGO_COLLECTION", "invoices")]


def _legacy_purchase_orders() -> Collection:
    return _db()["purchase_orders"]


def _legacy_receipts() -> Collection:
    return _db()["receipts"]


_MATCH_RESULTS_INDEXES_READY = False


def _match_results() -> Collection:
    global _MATCH_RESULTS_INDEXES_READY
    col = _db()["match_results"]
    if _MATCH_RESULTS_INDEXES_READY:
        return col
    col.create_index([("invoice_box_file_id", ASCENDING)], unique=True)
    col.create_index([("verdict", ASCENDING)])
    col.create_index([("scenario_id", ASCENDING)])
    # Recents / KPI feeds sort by most-recently-updated.
    col.create_index([("_updated_at", DESCENDING)])
    # Agent memory: find_vendor_history filters by vendor, newest first.
    col.create_index([("vendor_name", ASCENDING), ("_updated_at", DESCENDING)])
    # Agent memory: find_similar_cases narrows to HOLD/BLOCK priors first.
    col.create_index([("verdict", ASCENDING), ("_updated_at", DESCENDING)])
    # Agent memory: find_similar_cases $or branch on signal codes.
    # Multikey index over the nested reports[].signals[].code path.
    col.create_index([("reports.signals.code", ASCENDING)])
    _MATCH_RESULTS_INDEXES_READY = True
    return col


_FRAUD_AUDIT_INDEXES_READY = False


def _fraud_audit() -> Collection:
    global _FRAUD_AUDIT_INDEXES_READY
    col = _db()["fraud_audit"]
    if _FRAUD_AUDIT_INDEXES_READY:
        return col
    col.create_index([("invoice_box_file_id", ASCENDING)])
    col.create_index([("agent", ASCENDING)])
    col.create_index([("_created_at", ASCENDING)])
    # Per-invoice audit trail in chronological order — the dominant query
    # pattern for the Audit Trail panel.
    col.create_index([("invoice_box_file_id", ASCENDING),
                      ("_created_at", DESCENDING)])
    # Per-agent breakdowns (e.g. "show me everything the fraud investigator
    # has flagged this week") want agent + recency.
    col.create_index([("agent", ASCENDING), ("_created_at", DESCENDING)])
    _FRAUD_AUDIT_INDEXES_READY = True
    return col


def _ensure_vendor_search_index(collection: Collection) -> None:
    """
    Idempotently create an Atlas Search index on `vendors.vendor_name`
    so find_vendor can use $search with the fuzzy operator. Atlas builds
    the index asynchronously (≈30–60s) — once READY, fuzzy lookups light up.
    """
    try:
        existing = {idx.get("name") for idx in collection.list_search_indexes()}
        if VENDOR_SEARCH_INDEX in existing:
            return
        model = SearchIndexModel(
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
        collection.create_search_index(model=model)
        log.info("🍃 Created Atlas Search index '%s' on %s",
                 VENDOR_SEARCH_INDEX, collection.name)
    except Exception as exc:
        log.warning("⚠️  Could not ensure vendor search index '%s': %s",
                    VENDOR_SEARCH_INDEX, exc)


# ── Embeddings ────────────────────────────────────────────────────────────────

# Retry budget for the Voyage AI call. On Tier 3 (2,000 RPM / 3M TPM) 429s are
# essentially never seen — short exponential backoff is enough for the rare
# transient 5xx. The rate-limit-specific wait is kept (but small) so a free-tier
# fallback still self-heals; override via env if you ever need the long wait
# back (e.g. EMBED_RATE_LIMIT_WAIT_S=65 for a free-tier key).
EMBED_MAX_ATTEMPTS = int(os.environ.get("EMBED_MAX_ATTEMPTS", "3"))
EMBED_BACKOFF_BASE_S = float(os.environ.get("EMBED_BACKOFF_BASE_S", "1.5"))
EMBED_RATE_LIMIT_WAIT_S = float(os.environ.get("EMBED_RATE_LIMIT_WAIT_S", "8"))

# Inline embed budget used by insert_vendor. Tier 3 makes inline almost always
# succeed on attempt 1, so 3 attempts are plenty before falling back to the
# background daemon (see _schedule_background_embedding).
EMBED_INLINE_MAX_ATTEMPTS = int(os.environ.get("EMBED_INLINE_MAX_ATTEMPTS", "3"))


def _is_rate_limit_error(exc: Exception) -> bool:
    """Heuristic match for Voyage AI rate-limit errors (free-tier 3 RPM / 10K TPM)."""
    msg = str(exc).lower()
    return any(tok in msg for tok in ("rate limit", "rpm", "tpm", "429", "too many requests"))


def _embed(text: str, max_attempts: int | None = None) -> list[float]:
    """
    Generate a vector embedding via Voyage AI with adaptive backoff.

    Transient errors retry with exponential backoff (1.5s, 3s, 6s ...).
    Rate-limit errors wait the full Voyage 60-second window before retrying
    so the next attempt lands in a fresh quota bucket instead of bouncing off
    the same closed window.
    """
    attempts = max_attempts if max_attempts is not None else EMBED_MAX_ATTEMPTS
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            result = _vo().embed([text], model=EMBED_MODEL)
            return result.embeddings[0]
        except Exception as exc:
            last_exc = exc
            if attempt < attempts:
                if _is_rate_limit_error(exc):
                    wait = EMBED_RATE_LIMIT_WAIT_S
                    log.warning("⚠️  Voyage rate-limited (attempt %d/%d) — waiting %.0fs for window reset",
                                attempt, attempts, wait)
                else:
                    wait = EMBED_BACKOFF_BASE_S * (2 ** (attempt - 1))
                    log.warning("⚠️  Voyage embed attempt %d/%d failed (%s) — retrying in %.1fs",
                                attempt, attempts, exc, wait)
                time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def _schedule_background_embedding(vendor_name: str, text: str) -> None:
    """
    Fire-and-forget retry that heals a vendor flagged `_pending_embedding`.

    Used when the inline embed in insert_vendor fails (typically Voyage free-tier
    rate limit). Runs on a daemon thread so the dashboard upload returns
    immediately; within ~60–180s the embedding appears in Atlas without any
    user intervention. If the process dies first, the startup self-heal in
    backfill_missing_vendor_embeddings sweeps it up on next boot.
    """
    def _worker() -> None:
        try:
            emb = _embed(text, max_attempts=4)  # plenty of room for one rate-limit wait
        except Exception as exc:
            log.error("❌ Background embed gave up for %s: %s", vendor_name, exc)
            return
        try:
            _vendors()  # ensure indexes exist
            mcp_update_one(
                "vendors",
                {"vendor_name": vendor_name},
                {"$set": _to_mcp({"embedding": emb,
                                  "_updated_at": datetime.now(timezone.utc)}),
                 "$unset": {"_pending_embedding": ""}},
            )
            log.info("✓ Background-embedded vendor %s", vendor_name)
        except Exception as exc:
            log.error("❌ Background embed write failed for %s: %s", vendor_name, exc)

    threading.Thread(target=_worker, daemon=True,
                     name=f"embed-{vendor_name[:30]}").start()


def _vendor_text(data: dict) -> str:
    """Build a searchable text blob from vendor data for embedding.

    Includes industry + services where present so semantic queries like
    "logistics shipping" or "software consulting" hit relevant vendors.
    Mirrors seed_data._vendor_text so seeded and live-agent vendors get
    embeddings of equivalent quality.
    """
    parts = [data.get("vendor_name", "")]
    if data.get("vendor_address"):
        parts.append(data["vendor_address"])
    if data.get("industry"):
        parts.append(f"Industry: {data['industry']}")
    if data.get("services"):
        parts.append(f"Services: {data['services']}")
    if data.get("first_seen_invoice"):
        parts.append(f"First invoice: {data['first_seen_invoice']}")
    return " | ".join(parts)


# ── Polymorphic ap_documents read/write helpers ──────────────────────────────
#
# All three document types share the same upsert path; the only differences
# are the `doc_type` value stamped on the document and the read filters used
# by the type-specific finders below.

def _upsert_ap_document(data: dict, doc_type: str) -> str:
    """Insert (or update on re-upload) a polymorphic AP document keyed on
    box_file_id (via MCP). Hot path is a single MCP round-trip: we generate
    the _id locally and rely on the box_file_id unique index to detect the
    rare re-upload case, which falls back to update-many without a read-back.
    """
    _ap_documents()  # ensure indexes exist (one-time PyMongo bootstrap)
    payload = dict(data)
    payload["doc_type"] = doc_type
    now = datetime.now(timezone.utc)
    payload["_updated_at"] = now
    payload["_created_at"] = now

    doc_id = ObjectId()
    payload["_id"] = {"$oid": str(doc_id)}

    try:
        mcp_insert_one(AP_DOCUMENTS_COLLECTION, _to_mcp(payload))
        return str(doc_id)
    except Exception as exc:
        # Likely DuplicateKey on box_file_id (re-upload of the same Box file).
        # Update in place without recovering the existing _id — callers use
        # the returned token for narration only and have the box_file_id
        # already.
        log.warning("ap_document re-upload for box_file_id=%s (%s) — updating in place",
                    payload.get("box_file_id"), exc)
        payload.pop("_id", None)
        payload.pop("_created_at", None)
        mcp_update_one(
            AP_DOCUMENTS_COLLECTION,
            {"box_file_id": payload["box_file_id"]},
            {"$set": _to_mcp(payload)},
            upsert=False,
        )
        return f"updated:{payload['box_file_id']}"


# ── Invoice ───────────────────────────────────────────────────────────────────

def save_invoice(data: dict) -> str:
    """Insert or replace an invoice in ap_documents (doc_type=invoice)."""
    return _upsert_ap_document(data, DOC_TYPE_INVOICE)


# Back-compat alias for any importer that still uses the old name.
upsert_invoice = save_invoice


def find_invoice(box_file_id: str) -> dict | None:
    """Look up a single invoice by its Box file id (via MCP)."""
    if not box_file_id:
        return None
    doc = mcp_find_one(
        AP_DOCUMENTS_COLLECTION,
        {"box_file_id": box_file_id, "doc_type": DOC_TYPE_INVOICE},
        projection={"embedding": 0},
    )
    return _serialize(doc)


def find_invoices_by_po_reference(po_reference: str,
                                  exclude_box_file_id: str | None = None) -> list[dict]:
    """All invoices that reference the given PO (optionally excluding one)."""
    if not po_reference:
        return []
    query: dict = {
        "doc_type": DOC_TYPE_INVOICE,
        "po_reference": po_reference,
    }
    if exclude_box_file_id:
        query["box_file_id"] = {"$ne": exclude_box_file_id}
    rows = mcp_find_many(
        AP_DOCUMENTS_COLLECTION, filter=query,
        projection={"embedding": 0}, limit=200,
    )
    return [_serialize(d) for d in rows]


# ── Purchase Orders / Receipts ───────────────────────────────────────────────

def upsert_purchase_order(data: dict) -> str:
    """Insert or replace a PO in ap_documents (doc_type=purchase_order)."""
    return _upsert_ap_document(data, DOC_TYPE_PURCHASE_ORDER)


def upsert_receipt(data: dict) -> str:
    """Insert or replace a goods receipt in ap_documents (doc_type=receipt)."""
    return _upsert_ap_document(data, DOC_TYPE_RECEIPT)


def find_purchase_order(po_number: str) -> dict | None:
    """Look up a PO by exact po_number (via MCP).

    PO numbers are deterministic identifiers (e.g. "PO-1001") so exact
    equality is correct and lets the compound index do its job.
    """
    if not po_number:
        return None
    doc = mcp_find_one(
        AP_DOCUMENTS_COLLECTION,
        {"doc_type": DOC_TYPE_PURCHASE_ORDER, "po_number": po_number},
        projection={"_id": 0},
    )
    return _serialize(doc)


def find_receipts_for_po(po_number: str) -> list[dict]:
    """Return all receipts that reference the given PO number (via MCP)."""
    if not po_number:
        return []
    rows = mcp_find_many(
        AP_DOCUMENTS_COLLECTION,
        filter={"doc_type": DOC_TYPE_RECEIPT, "linked_po_number": po_number},
        projection={"_id": 0},
        limit=100,
    )
    return [_serialize(d) for d in rows]


# ── Scenario picker helpers (used by the AP Control Tower UI + CLI) ──────────

def list_seeded_invoices(projection: dict | None = None,
                         sort: list[tuple[str, int]] | None = None) -> list[dict]:
    """
    Return every seeded scenario invoice (those carrying a `scenario_id`).
    Used by the runner UI and CLI to populate the picker; sticks to invoices
    only so the picker never shows a PO/receipt by mistake.
    """
    proj = projection or {"_id": 0}
    rows = mcp_find_many(
        AP_DOCUMENTS_COLLECTION,
        filter={"doc_type": DOC_TYPE_INVOICE, "scenario_id": {"$exists": True}},
        projection=proj, sort=sort, limit=500,
    )
    return [_serialize(d) for d in rows]


def delete_seeded_scenario_docs() -> dict:
    """
    Wipe every scenario-tagged document from ap_documents (via MCP).
    Returns a per-doc-type count so the seeder can log what it removed.
    """
    _ap_documents()
    counts: dict[str, int] = {}
    for dt in (DOC_TYPE_PURCHASE_ORDER, DOC_TYPE_RECEIPT, DOC_TYPE_INVOICE):
        res = mcp_delete_many(
            AP_DOCUMENTS_COLLECTION,
            {"doc_type": dt, "scenario_id": {"$exists": True}},
        )
        counts[dt] = int(res.get("deleted", 0))
    return counts


# ── Match results / Fraud audit ──────────────────────────────────────────────


def upsert_match_result(data: dict) -> str:
    """Insert or replace the 3-Way Match result for an invoice (via MCP)."""
    _match_results()  # ensure indexes exist
    data["_updated_at"] = datetime.now(timezone.utc)
    now = datetime.now(timezone.utc)
    result = mcp_update_one(
        "match_results",
        {"invoice_box_file_id": data["invoice_box_file_id"]},
        {"$set": _to_mcp(data),
         "$setOnInsert": _to_mcp({"_created_at": now})},
        upsert=True,
    )
    if result.get("upserted_id"):
        return str(result["upserted_id"])
    doc = mcp_find_one(
        "match_results",
        {"invoice_box_file_id": data["invoice_box_file_id"]},
        projection={"_id": 1},
    )
    if doc:
        return str(_from_mcp(doc).get("_id", "unknown"))
    return "unknown"


def append_fraud_audit_entry(entry: dict) -> str:
    """Append-only audit log of every agent verdict for an invoice (via MCP)."""
    _fraud_audit()  # ensure indexes exist
    entry["_created_at"] = datetime.now(timezone.utc)
    mcp_insert_one("fraud_audit", _to_mcp(entry))
    return "ok"


def list_match_results(limit: int = 50) -> list[dict]:
    """Most recent match results, newest first (via MCP)."""
    rows = mcp_find_many(
        "match_results", filter={},
        projection={"_id": 0},
        sort=[("_updated_at", -1)],
        limit=limit,
    )
    return [_serialize(d) for d in rows]


# ── Agent memory: prior cases the investigators read at decision time ────────
#
# These helpers turn `match_results` from a passive verdict log into the
# investigators' working memory. Each query is narrow (vendor or signal codes)
# and projects only the fields a Claude prompt actually needs.

def find_vendor_history(vendor_name: str, *,
                        exclude_box_file_id: str | None = None,
                        limit: int = 10) -> list[dict]:
    """All prior `match_results` for a given vendor, newest first.

    The Vendor Onboarding investigator uses this to distinguish a true
    first-interaction vendor from one that has already been seen (and how
    those previous interactions resolved).
    """
    name = (vendor_name or "").strip()
    if not name:
        return []
    query: dict = {"vendor_name": name}
    if exclude_box_file_id:
        query["invoice_box_file_id"] = {"$ne": exclude_box_file_id}
    rows = mcp_find_many(
        "match_results", filter=query,
        projection={"_id": 0, "reports": 0},  # drop the bulky reports blob
        sort=[("_updated_at", -1)],
        limit=limit,
    )
    return [_serialize(d) for d in rows]


def find_similar_cases(vendor_name: str | None,
                       signal_codes: list[str] | None = None,
                       *, exclude_box_file_id: str | None = None,
                       limit: int = 5) -> list[dict]:
    """Prior cases that resemble the one currently under investigation.

    Matches when either the vendor is the same OR any of the supplied signal
    codes appears in a prior case's signals. Only HOLD/BLOCK priors are
    returned (APPROVE cases aren't useful as fraud precedent).

    The Fraud Investigator uses this to spot repeat patterns ("this vendor
    has been BLOCKed twice in 60 days") and to cite precedent in its note.
    """
    ors: list[dict] = []
    name = (vendor_name or "").strip()
    if name:
        ors.append({"vendor_name": name})
    codes = [c for c in (signal_codes or []) if c]
    if codes:
        ors.append({"reports.signals.code": {"$in": codes}})
    if not ors:
        return []
    query: dict = {
        "verdict": {"$in": ["hold_for_review", "block"]},
        "$or": ors,
    }
    if exclude_box_file_id:
        query["invoice_box_file_id"] = {"$ne": exclude_box_file_id}
    rows = mcp_find_many(
        "match_results", filter=query,
        projection={"_id": 0,
                    "invoice_box_file_id": 1, "invoice_number": 1,
                    "vendor_name": 1, "po_reference": 1, "total_amount": 1,
                    "verdict": 1, "risk_score": 1, "summary": 1,
                    "scenario_id": 1, "_updated_at": 1,
                    "reports.agent": 1, "reports.signals.code": 1},
        sort=[("_updated_at", -1)],
        limit=limit,
    )
    out: list[dict] = []
    for d in rows:
        s = _serialize(d)
        # Flatten signal codes for compact display / Claude prompt.
        codes_seen: list[str] = []
        for rep in s.get("reports") or []:
            for sig in rep.get("signals") or []:
                code = sig.get("code")
                if code and code not in codes_seen:
                    codes_seen.append(code)
        s["signal_codes"] = codes_seen
        s.pop("reports", None)
        out.append(s)
    return out


# ── One-shot migration: legacy collections → ap_documents ────────────────────

def migrate_legacy_to_ap_documents() -> dict:
    """
    Copy every document from the legacy `invoices`, `purchase_orders`, and
    `receipts` collections into the polymorphic `ap_documents`, stamping
    `doc_type` on each. Idempotent: re-runs upsert by `box_file_id`, so
    repeated runs converge instead of duplicating.

    Returns a per-collection summary suitable for printing or surfacing in
    a migration script.
    """
    pairs = (
        (_legacy_invoices(), DOC_TYPE_INVOICE),
        (_legacy_purchase_orders(), DOC_TYPE_PURCHASE_ORDER),
        (_legacy_receipts(), DOC_TYPE_RECEIPT),
    )
    report: dict = {"migrated": {}, "skipped_no_box_file_id": {}, "errors": []}
    target = _ap_documents()
    for src, doc_type in pairs:
        migrated = 0
        skipped = 0
        try:
            cursor = src.find({}, {"_id": 0})
        except Exception as exc:
            report["errors"].append(f"{src.name}: read failed: {exc}")
            report["migrated"][doc_type] = 0
            report["skipped_no_box_file_id"][doc_type] = 0
            continue
        for doc in cursor:
            box_file_id = doc.get("box_file_id")
            if not box_file_id:
                skipped += 1
                continue
            payload = dict(doc)
            payload["doc_type"] = doc_type
            payload.setdefault("_created_at", datetime.now(timezone.utc))
            payload["_migrated_at"] = datetime.now(timezone.utc)
            try:
                target.update_one(
                    {"box_file_id": box_file_id},
                    {"$set": payload},
                    upsert=True,
                )
                migrated += 1
            except Exception as exc:
                report["errors"].append(
                    f"{src.name}/{box_file_id}: upsert failed: {exc}"
                )
        report["migrated"][doc_type] = migrated
        report["skipped_no_box_file_id"][doc_type] = skipped
    return report


# ── EJSON ↔ Python conversion for MCP payloads ───────────────────────────────
#
# The MCP server returns documents in canonical extended JSON form (`{"$oid":
# "..."}`, `{"$date": "..."}`, `{"$numberDecimal": "..."}` …). Callers expect
# plain Python primitives, so we flatten on the way out and lift datetime /
# Decimal back into EJSON on the way in.

def _from_mcp(value):
    """Recursively flatten MCP EJSON shapes to plain Python primitives."""
    if isinstance(value, dict):
        if len(value) == 1:
            (k, v), = value.items()
            if k == "$oid":
                return str(v)
            if k == "$date":
                return v if isinstance(v, str) else str(v)
            if k in ("$numberDecimal", "$numberDouble"):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return v
            if k in ("$numberLong", "$numberInt"):
                try:
                    return int(v)
                except (TypeError, ValueError):
                    return v
        return {k: _from_mcp(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_mcp(v) for v in value]
    return value


def _to_mcp(value):
    """Recursively lift Python values into MCP-compatible JSON.

    Datetimes ride canonical EJSON (`{"$date": "..."}`) so MongoDB stores
    them as native `Date`; every other primitive is passed through.
    """
    if isinstance(value, datetime):
        iso = value.astimezone(timezone.utc).isoformat()
        if iso.endswith("+00:00"):
            iso = iso[:-6] + "Z"
        return {"$date": iso}
    if isinstance(value, dict):
        return {k: _to_mcp(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_mcp(v) for v in value]
    return value


def _serialize(doc: dict | None) -> dict | None:
    """Flatten MCP EJSON output to plain Python primitives (callers' contract)."""
    if doc is None:
        return None
    return _from_mcp(doc)


# ── Vendor memory ─────────────────────────────────────────────────────────────


def find_vendor(vendor_name: str) -> dict | None:
    """
    Fuzzy vendor lookup powered by MongoDB Atlas Search + a vector fallback.

    Tiered strategy (annotated on the returned doc as `match_strategy`):
      1. exact          — case-insensitive equality on the unique B-tree index (instant)
      2. atlas_fuzzy    — $search.text with fuzzy { maxEdits: 2 } (Lucene Damerau-
                          Levenshtein, tolerates typos / extra suffixes / casing)
      3. semantic_vector — $vectorSearch on Voyage AI embeddings, accepted only
                           when cosine score >= VENDOR_VECTOR_THRESHOLD; catches
                           paraphrases that lexical fuzzy can't reach
    """
    _vendors()  # ensure indexes exist
    name = (vendor_name or "").strip()
    if not name:
        return None

    # 1) exact, case-insensitive (single B-tree hit on the unique index)
    doc = mcp_find_one(
        "vendors",
        {"vendor_name": name},
        projection={"_id": 0, "embedding": 0},
    )
    if doc:
        flat = _from_mcp(doc)
        flat["match_strategy"] = "exact"
        return flat

    # 2) Atlas Search — text operator with fuzzy maxEdits (via MCP aggregate)
    try:
        hits = mcp_aggregate("vendors", [
            {
                "$search": {
                    "index": VENDOR_SEARCH_INDEX,
                    "text": {
                        "query": name,
                        "path": "vendor_name",
                        "fuzzy": {"maxEdits": VENDOR_FUZZY_MAX_EDITS},
                    },
                }
            },
            {"$limit": 1},
            {"$project": {"_id": 0, "embedding": 0,
                          "score": {"$meta": "searchScore"}}},
        ])
    except Exception as exc:
        log.warning("⚠️  Atlas Search fuzzy lookup failed (index may not be ready): %s", exc)
        hits = []

    if hits:
        top = _from_mcp(hits[0])
        hit_name = top.get("vendor_name") or ""
        # Atlas Search fuzzy scores per-token, so a vendor sharing one
        # common word with `name` ("Office", "Inc", "LLC") will land here
        # even when the overall strings are nothing alike. Require enough
        # whole-name character similarity to call this a real "we know
        # this vendor" hit. Below the floor, treat as not-found so the
        # caller routes through the new-vendor path instead of pretending
        # we matched a junk incumbent.
        char_sim = vendor_name_similarity(name, hit_name)
        if char_sim < VENDOR_FUZZY_NAME_SIMILARITY_MIN:
            log.info(
                "find_vendor: discarding Atlas fuzzy hit %r vs %r "
                "(char similarity %.2f < %.2f)",
                name, hit_name, char_sim, VENDOR_FUZZY_NAME_SIMILARITY_MIN,
            )
        else:
            top["match_strategy"] = "atlas_fuzzy"
            top["match_score"] = round(float(top.pop("score", 0.0) or 0.0), 3)
            top["name_similarity"] = round(char_sim, 3)
            return top

    # 3) semantic vector fallback — paraphrases / heavy variants
    try:
        v_hits = search_similar_vendors(name, limit=1)
    except Exception as exc:
        log.warning("⚠️  Vendor vector fallback failed: %s", exc)
        v_hits = []

    if v_hits:
        top = v_hits[0]
        score = float(top.get("score") or 0.0)
        if score >= VENDOR_VECTOR_THRESHOLD:
            top = dict(top)
            top.pop("score", None)
            top["match_strategy"] = "semantic_vector"
            top["match_score"] = round(score, 3)
            return top

    return None


def insert_vendor(data: dict) -> str:
    """
    Insert a brand-new vendor profile (via MCP), with a Voyage AI embedding
    for downstream Atlas Vector Search.

    Contract: call this ONLY when `find_vendor` returned None — the caller
    has already decided this is a NEW VENDOR (the never-seen-exact path in
    the AP ingestion prompt).  No upsert, no short-circuit: the `vendors`
    collection's case-insensitive unique index (default collation) does
    the deduplication.

    Embedding policy: try inline with a small attempt budget.  If it fails
    (typically a Voyage free-tier rate limit), flag the vendor with
    `_pending_embedding: True` and kick off a background daemon that retries
    with a 60s rate-limit-aware wait.  The startup sweep
    `backfill_missing_vendor_embeddings` catches anything the daemon misses.

    Concurrency: the case-insensitive unique index on `vendor_name` is the
    source of truth.  If a concurrent writer beat us by a microsecond, the
    insert raises and we return the existing vendor's _id instead of double-
    writing.
    """
    _vendors()  # ensure indexes exist
    vendor_name = data["vendor_name"]

    now = datetime.now(timezone.utc)
    data["_created_at"] = now
    data["_updated_at"] = now

    text = _vendor_text(data)
    schedule_background = False
    try:
        data["embedding"] = _embed(text, max_attempts=EMBED_INLINE_MAX_ATTEMPTS)
    except Exception as exc:
        log.warning("⚠️  Inline embedding failed for %s (%s) — scheduling background retry",
                    vendor_name, exc)
        data["_pending_embedding"] = True
        schedule_background = True

    # Generate _id locally so we can return it without a follow-up round-trip.
    vendor_id = ObjectId()
    data["_id"] = {"$oid": str(vendor_id)}

    try:
        mcp_insert_one("vendors", _to_mcp(data))
    except Exception as exc:
        # Most likely DuplicateKeyError from a concurrent writer hitting the
        # case-insensitive unique index. Fall back to a lookup so callers
        # still receive a valid vendor _id.
        log.warning("insert_vendor race for %s (%s) — falling back to lookup",
                    vendor_name, exc)
        doc = mcp_find_one("vendors", {"vendor_name": vendor_name},
                           projection={"_id": 1})
        if doc:
            return str(_from_mcp(doc).get("_id", "unknown"))
        raise

    if schedule_background:
        _schedule_background_embedding(vendor_name, text)

    return str(vendor_id)


def backfill_missing_vendor_embeddings(limit: int = 50) -> dict:
    """
    Sweep up vendors missing an `embedding` field and re-embed them (via MCP).

    Returns a small report dict suitable for surfacing in the UI:
        {"checked": int, "fixed": int, "still_failing": int, "errors": [str, ...]}
    """
    _vendors()
    query = {"$or": [
        {"embedding": {"$exists": False}},
        {"embedding": None},
        {"_pending_embedding": True},
    ]}
    pending_raw = mcp_find_many(
        "vendors", filter=query,
        projection={"vendor_name": 1, "vendor_address": 1,
                    "industry": 1, "services": 1,
                    "first_seen_invoice": 1},
        limit=limit,
    )
    pending = [_from_mcp(v) for v in pending_raw]

    report: dict = {"checked": len(pending), "fixed": 0,
                    "still_failing": 0, "errors": []}
    for v in pending:
        try:
            emb = _embed(_vendor_text(v))
        except Exception as exc:
            report["still_failing"] += 1
            report["errors"].append(f"{v.get('vendor_name')!r}: {exc}")
            continue
        mcp_update_one(
            "vendors",
            {"vendor_name": v["vendor_name"]},
            {"$set": _to_mcp({"embedding": emb,
                              "_updated_at": datetime.now(timezone.utc)}),
             "$unset": {"_pending_embedding": ""}},
        )
        report["fixed"] += 1
    return report


def vendor_embedding_health() -> dict:
    """
    Lightweight read used by the dashboard banner to summarise embedding
    coverage at a glance: total / with embedding / pending (via MCP).
    """
    _vendors()
    total = mcp_count("vendors", {})
    with_emb = mcp_count("vendors", {"embedding": {"$exists": True, "$type": "array"}})
    return {
        "total": total,
        "with_embedding": with_emb,
        "missing": total - with_emb,
    }


# ── Vector Search ─────────────────────────────────────────────────────────────

def search_similar_vendors(
    query: str,
    limit: int = 5,
    min_score: float | None = None,
) -> list[dict]:
    """
    Semantic search across vendor profiles using Atlas Vector Search.
    "Have we seen a vendor like this before?"

    Uses Voyage AI to embed the query, then runs $vectorSearch
    against the vendors collection (via MCP aggregate).

    When *min_score* is supplied, results below that similarity score are
    dropped — useful for callers (e.g. the agent) that want only relevant
    matches and would otherwise always see exactly `limit` noisy hits on
    a small corpus.
    """
    _vendors()
    query_embedding = _embed(query)

    pipeline = [
        {
            "$vectorSearch": {
                "index": VENDOR_VECTOR_INDEX,
                "path": "embedding",
                "queryVector": query_embedding,
                "numCandidates": limit * 10,
                "limit": limit,
            }
        },
        {
            "$project": {
                "_id": 0,
                "embedding": 0,
                "_created_at": 0,
                "_updated_at": 0,
            }
        },
        {
            "$addFields": {
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    try:
        raw = mcp_aggregate("vendors", pipeline)
    except Exception as exc:
        log.warning("⚠️  Vector search failed (index may not exist yet): %s", exc)
        return []

    results = [_from_mcp(r) for r in raw]
    if min_score is not None:
        results = [r for r in results if float(r.get("score") or 0) >= min_score]
    return results


# ── Vendor search showcase: fuzzy / vector / hybrid ──────────────────────────
# These three siblings power the "Find similar vendors" feature in the AMA tab
# and the silent typo-correction on chat queries. Each one exercises a different
# Atlas capability so a demo audience sees them side-by-side.

# Atlas Search returns padding hits with score≈0 when the corpus is small
# and the query has long compound typos. Drop them so they don't pollute
# RRF fusion or trigger false typo corrections.
VENDOR_FUZZY_MIN_SCORE = 0.3


def vendor_fuzzy_search(query: str, limit: int = 5) -> list[dict]:
    """
    Atlas Search fuzzy text lookup on `vendor_name` (Lucene Damerau-Levenshtein,
    maxEdits=2). Tolerates typos, missing letters, casing, and small suffix
    variations — e.g. "Acmme" → "Acme Corp", "aquilent" → "Aquilent Tech".

    Runs through MCP aggregate so the demo's "all data via MCP" claim holds.
    Returns a list of dicts with `score` (Lucene relevance score, unbounded).
    Hits below VENDOR_FUZZY_MIN_SCORE are dropped (they're padding, not matches).
    """
    _vendors()
    name = (query or "").strip()
    if not name:
        return []
    try:
        raw = mcp_aggregate("vendors", [
            {
                "$search": {
                    "index": VENDOR_SEARCH_INDEX,
                    "text": {
                        "query": name,
                        "path": "vendor_name",
                        "fuzzy": {"maxEdits": VENDOR_FUZZY_MAX_EDITS},
                    },
                }
            },
            {"$limit": limit * 4},  # over-fetch so the post-filter can return up to `limit`
            {"$project": {"_id": 0, "embedding": 0,
                          "_created_at": 0, "_updated_at": 0,
                          "score": {"$meta": "searchScore"}}},
        ])
    except Exception as exc:
        log.warning("⚠️  Atlas Search fuzzy lookup failed: %s", exc)
        return []
    hits = [_from_mcp(h) for h in raw]
    return [h for h in hits if float(h.get("score") or 0.0) >= VENDOR_FUZZY_MIN_SCORE][:limit]


def vendor_hybrid_search(query: str, limit: int = 5, k: int = 60) -> list[dict]:
    """
    Hybrid vendor search using Reciprocal Rank Fusion (RRF) over
    Atlas Search fuzzy + Atlas Vector Search results.

    RRF formula: rrf_score(doc) = Σ 1 / (k + rank_i)

    Where rank_i is the doc's rank (1-indexed) in each ranking it appears in,
    and k is a smoothing constant (k=60 is the standard from the original
    paper by Cormack, Clarke & Buettcher). RRF needs no score normalization,
    works with any number of rankings, and is the textbook MongoDB pattern
    when $rankFusion (Atlas 8.1+) isn't available.

    Each returned doc carries:
      - rrf_score: the fused score (higher = better)
      - fuzzy_rank / vector_rank: per-ranking position (None if absent)
      - fuzzy_score / vector_score: raw per-ranking scores
    """
    fuzzy = vendor_fuzzy_search(query, limit=limit * 2)
    vector = search_similar_vendors(query, limit=limit * 2)

    fused: dict[str, dict] = {}
    for rank, hit in enumerate(fuzzy, start=1):
        key = (hit.get("vendor_name") or "").lower()
        if not key:
            continue
        entry = fused.setdefault(key, {**hit, "rrf_score": 0.0,
                                       "fuzzy_rank": None, "vector_rank": None,
                                       "fuzzy_score": None, "vector_score": None})
        entry["fuzzy_rank"] = rank
        entry["fuzzy_score"] = round(float(hit.get("score") or 0.0), 3)
        entry["rrf_score"] += 1.0 / (k + rank)

    for rank, hit in enumerate(vector, start=1):
        key = (hit.get("vendor_name") or "").lower()
        if not key:
            continue
        entry = fused.setdefault(key, {**hit, "rrf_score": 0.0,
                                       "fuzzy_rank": None, "vector_rank": None,
                                       "fuzzy_score": None, "vector_score": None})
        entry["vector_rank"] = rank
        entry["vector_score"] = round(float(hit.get("score") or 0.0), 3)
        entry["rrf_score"] += 1.0 / (k + rank)

    ranked = sorted(fused.values(), key=lambda d: d["rrf_score"], reverse=True)
    for d in ranked:
        d["rrf_score"] = round(d["rrf_score"], 4)
        d.pop("score", None)  # drop the per-ranking raw score that came with the merge seed
    return ranked[:limit]
