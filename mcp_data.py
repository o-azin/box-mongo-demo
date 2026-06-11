"""
mcp_data.py
───────────
Typed thin wrappers around the MongoDB MCP Server tools.

Every read/write in the runtime data plane goes through these helpers
instead of PyMongo, so the "all data access via MCP" claim of the demo
is load-bearing rather than decorative. The persistent session pool in
`mcp_mongo.py` keeps tool dispatch latency well under 200 ms.

These wrappers translate the loosely-typed JSON-text responses returned
by `mongodb-mcp-server` into Python `dict` / `list[dict]` / `int` so
callers don't have to do their own parsing.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from dotenv import load_dotenv

from mcp_mongo import call_tool_sync

load_dotenv(override=True)
log = logging.getLogger(__name__)

DATABASE_NAME = os.environ.get("MONGO_DB_NAME", "box_invoices")


# ── Response parsing ────────────────────────────────────────────────────────

# mongodb-mcp-server returns tool results as human-readable text with a JSON
# fragment embedded ("Found N documents in collection 'X': [ {...}, {...} ]").
# We pull out the JSON, parse it, and hand the structured result to callers.

_JSON_LIST_RE = re.compile(r"\[.*\]", re.DOTALL)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json_list(text: str) -> list[dict]:
    if not text:
        return []
    m = _JSON_LIST_RE.search(text)
    if not m:
        return []
    try:
        data = json.loads(m.group())
        return data if isinstance(data, list) else []
    except json.JSONDecodeError as exc:
        log.warning("MCP response not JSON: %s", exc)
        return []


def _parse_json_obj(text: str) -> dict:
    if not text:
        return {}
    m = _JSON_OBJ_RE.search(text)
    if not m:
        return {}
    try:
        data = json.loads(m.group())
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError as exc:
        log.warning("MCP response not JSON: %s", exc)
        return {}


def _parse_count(text: str) -> int:
    if not text:
        return 0
    m = re.search(r"\b(\d+)\b", text)
    return int(m.group(1)) if m else 0


# ── Read helpers ─────────────────────────────────────────────────────────────

def mcp_find_many(collection: str,
                  filter: dict | None = None,
                  projection: dict | None = None,
                  sort: list[tuple[str, int]] | None = None,
                  limit: int | None = None) -> list[dict]:
    """Run `find` against MCP and return the parsed documents."""
    args: dict[str, Any] = {
        "database": DATABASE_NAME,
        "collection": collection,
        "filter": filter or {},
    }
    if projection:
        args["projection"] = projection
    if sort:
        args["sort"] = {k: v for k, v in sort}
    if limit is not None:
        args["limit"] = limit
    return _parse_json_list(call_tool_sync("find", args))


def mcp_find_one(collection: str,
                 filter: dict,
                 projection: dict | None = None) -> dict | None:
    """Convenience wrapper: first doc of a 1-limit `find`, or None."""
    rows = mcp_find_many(collection, filter, projection=projection, limit=1)
    return rows[0] if rows else None


def mcp_aggregate(collection: str, pipeline: list[dict]) -> list[dict]:
    """Run an aggregation pipeline via MCP and return parsed docs."""
    return _parse_json_list(call_tool_sync("aggregate", {
        "database": DATABASE_NAME,
        "collection": collection,
        "pipeline": pipeline,
    }))


def mcp_count(collection: str, filter: dict | None = None) -> int:
    """Run `count` via MCP and return the numeric result."""
    return _parse_count(call_tool_sync("count", {
        "database": DATABASE_NAME,
        "collection": collection,
        "query": filter or {},
    }))


# ── Write helpers ────────────────────────────────────────────────────────────
#
# The mongodb-mcp-server exposes `insert-many` / `update-many` / `delete-many`
# (no per-doc variants). Single-doc wrappers below normalise the API so callers
# don't have to wrap singleton lists themselves.

# MCP server formats counts as either `5` (with backticks) or 5, and ObjectIds
# inline after "id:". The optional backticks below cover both styles.
_UPSERTED_ID_RE = re.compile(r"Upserted\s+`?\d+`?\s+document\s+with\s+id:\s*`?([0-9a-fA-F]+)`?")
_MATCHED_RE = re.compile(r"Matched\s+`?(\d+)`?\s+document")
_MODIFIED_RE = re.compile(r"Modified\s+`?(\d+)`?\s+document")
_DELETED_RE = re.compile(r"Deleted\s+`?(\d+)`?\s+document")


def _parse_update_result(text: str) -> dict:
    """Return ``{"matched", "modified", "upserted_id"}`` from MCP text."""
    matched = _MATCHED_RE.search(text or "")
    modified = _MODIFIED_RE.search(text or "")
    upserted = _UPSERTED_ID_RE.search(text or "")
    return {
        "matched": int(matched.group(1)) if matched else 0,
        "modified": int(modified.group(1)) if modified else 0,
        "upserted_id": upserted.group(1) if upserted else None,
    }


def _parse_delete_result(text: str) -> dict:
    deleted = _DELETED_RE.search(text or "")
    return {"deleted": int(deleted.group(1)) if deleted else 0}


def mcp_insert_many(collection: str, documents: list[dict]) -> str:
    """Insert one or more documents via MCP. Returns the raw text payload."""
    return call_tool_sync("insert-many", {
        "database": DATABASE_NAME,
        "collection": collection,
        "documents": documents,
    })


def mcp_insert_one(collection: str, document: dict) -> str:
    """Convenience wrapper around `insert-many` for a single document."""
    return mcp_insert_many(collection, [document])


def mcp_update_many(collection: str, filter: dict, update: dict,
                    upsert: bool = False) -> dict:
    """Update every document matching the filter (optional upsert)."""
    return _parse_update_result(call_tool_sync("update-many", {
        "database": DATABASE_NAME,
        "collection": collection,
        "filter": filter,
        "update": update,
        "upsert": upsert,
    }))


def mcp_update_one(collection: str, filter: dict, update: dict,
                   upsert: bool = False) -> dict:
    """Alias kept for callers that only ever want to touch one document."""
    return mcp_update_many(collection, filter, update, upsert=upsert)


def mcp_delete_many(collection: str, filter: dict) -> dict:
    """Delete every document matching the filter via MCP."""
    return _parse_delete_result(call_tool_sync("delete-many", {
        "database": DATABASE_NAME,
        "collection": collection,
        "filter": filter,
    }))
