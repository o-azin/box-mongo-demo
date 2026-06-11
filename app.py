"""
app.py
──────
FastAPI webhook server — entry point for the Box → Claude → MongoDB pipeline.

Flow:
  1. Invoice PDF uploaded to a Box folder
  2. Box fires FILE.UPLOADED webhook → POST /webhook
  3. HMAC signature verified
  4. Claude Managed Agent (agent_managed.py) takes over:
       a. Calls Box AI Enhanced Extract        → reads & structures the invoice
       b. Calls find_vendor                    → checks vendor memory in MongoDB
       c. Calls insert_vendor                  → creates profile if new vendor
       d. Calls save_invoice                   → writes invoice to MongoDB Atlas
       e. Calls the MongoDB MCP server `count` → verifies the write landed in
          Atlas (native MCP tool call, visible in the Anthropic Console)
       f. Returns plain-English summary of what it did

Run locally:
  uvicorn app:app --reload --port 8000

Expose to Box with ngrok (separate terminal):
  ngrok http 8000
  → paste the https URL into setup_webhook.py, then run it once.
"""

import base64
import hashlib
import hmac
import json
import logging
import os
from contextlib import asynccontextmanager

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request, BackgroundTasks

from box_extractor import extract_invoice
from mongo_client import find_vendor, save_invoice, insert_vendor, search_similar_vendors

load_dotenv(override=True)  # .env wins over stale shell exports
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

WEBHOOK_KEY = os.environ.get("BOX_WEBHOOK_PRIMARY_KEY", "")

# ── Box webhook signature verification ───────────────────────────────────────

def _verify_signature(body: bytes, delivery_timestamp: str, signature: str) -> bool:
    """
    Box signs payloads with HMAC-SHA256 over (body + delivery_timestamp).
    https://developer.box.com/guides/webhooks/manage/signatures/
    """
    if not WEBHOOK_KEY:
        log.warning("BOX_WEBHOOK_PRIMARY_KEY not set — skipping signature check")
        return True
    message = body + delivery_timestamp.encode()
    expected = hmac.new(WEBHOOK_KEY.encode(), message, hashlib.sha256).digest()
    expected_b64 = base64.b64encode(expected).decode()
    return hmac.compare_digest(expected_b64, signature)


# ── Managed Agent config ──────────────────────────────────────────────────────

_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

with open("managed_agent_config.json") as _f:
    _agent_config = json.load(_f)


def _run_tool(name: str, inputs: dict) -> str:
    """Execute a custom tool locally and return the result."""
    if name == "extract_invoice_from_box":
        return json.dumps(extract_invoice(inputs["file_id"]))
    if name == "search_similar_vendors":
        return json.dumps(search_similar_vendors(
            inputs["query"], inputs.get("limit", 5), min_score=0.78,
        ))
    if name == "find_vendor":
        return json.dumps(find_vendor(inputs["vendor_name"]))
    if name == "insert_vendor":
        return json.dumps({"vendor_id": insert_vendor(inputs)})
    if name == "save_invoice":
        return json.dumps({"invoice_id": save_invoice(inputs)})
    return json.dumps({"error": f"unknown tool: {name}"})


# ── Background job ────────────────────────────────────────────────────────────

def process_invoice(file_id: str, file_name: str) -> None:
    """
    Fully automatic: create a Managed Agent session, send the invoice message,
    handle all custom tool calls, and let it finish.
    The session is visible live at Console → Managed Agents → Sessions.
    """
    log.info("📄  New invoice: '%s' (id=%s) — creating Managed Agent session", file_name, file_id)
    try:
        # 1. Create session
        session = _client.beta.sessions.create(
            agent=_agent_config["agent_id"],
            environment_id=_agent_config["environment_id"],
        )
        log.info("🔗  Session: https://platform.claude.com/workspaces/default/sessions/%s", session.id)

        # 2. Send the user message — triggers Claude automatically
        _client.beta.sessions.events.send(
            session.id,
            events=[{
                "type": "user.message",
                "content": [{"type": "text", "text": f"File upload detected, processing...\n\nProcess this invoice. Box file_id: {file_id}  file_name: {file_name}"}],
            }],
        )

        # 3. Stream events and handle custom tool calls until done
        while True:
            tool_events = {}

            with _client.beta.sessions.events.stream(session.id) as stream:
                for event in stream:
                    if event.type == "agent.message":
                        for block in event.content:
                            if hasattr(block, "text"):
                                log.info("🤖  Agent: %s", block.text[:200])

                    elif event.type == "agent.custom_tool_use":
                        log.info("🔧  Tool call: %s(%s)", event.name, json.dumps(getattr(event, "input", {}))[:200])
                        tool_events[event.id] = event

                    elif event.type == "session.status_idle":
                        stop = getattr(event, "stop_reason", None)
                        if stop and getattr(stop, "type", None) == "requires_action":
                            for event_id in stop.event_ids:
                                tool_event = tool_events[event_id]
                                result = _run_tool(tool_event.name, tool_event.input)
                                log.info("   ↳ %s done (%d bytes)", tool_event.name, len(result))

                                _client.beta.sessions.events.send(
                                    session.id,
                                    events=[{
                                        "type": "user.custom_tool_result",
                                        "custom_tool_use_id": event_id,
                                        "content": [{"type": "text", "text": result}],
                                    }],
                                )
                            break  # re-open stream for next round
                        else:
                            log.info("✅  Session complete: %s", session.id)
                            return

    except Exception as exc:
        log.exception("❌  Agent failed for file %s: %s", file_id, exc)


# ── FastAPI app ───────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("🚀  Box → MongoDB invoice agent is running")
    yield

app = FastAPI(title="Box → MongoDB Invoice Agent", lifespan=lifespan)


@app.post("/webhook")
async def box_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    box_delivery_timestamp: str = Header(default=""),
    box_signature_primary: str = Header(default=""),
):
    body = await request.body()

    # Verify Box signature
    if not _verify_signature(body, box_delivery_timestamp, box_signature_primary):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    payload = json.loads(body)
    trigger = payload.get("trigger", "")
    source = payload.get("source", {})

    log.info("📨  Received Box event: %s", trigger)

    # Only act on file uploads (ignore folder events, etc.)
    if trigger != "FILE.UPLOADED" or source.get("type") != "file":
        return {"status": "ignored", "trigger": trigger}

    file_id: str = source["id"]
    file_name: str = source.get("name", file_id)

    # Skip non-document files (images, zips, etc.) — keep PDFs & Office docs
    allowed_exts = {".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg", ".tiff"}
    ext = os.path.splitext(file_name)[1].lower()
    if ext not in allowed_exts:
        log.info("⏭️  Skipping non-invoice file type: %s", file_name)
        return {"status": "skipped", "reason": "unsupported file type"}

    # Hand off to background task so Box gets a fast 200 OK
    background_tasks.add_task(process_invoice, file_id, file_name)
    return {"status": "accepted", "file_id": file_id, "file_name": file_name}


@app.get("/health")
def health():
    return {"status": "ok"}


# ── Dashboard API endpoints ──────────────────────────────────────────────────

from mongo_client import _db


@app.get("/api/invoices")
def list_invoices():
    """Return all invoices (most recent first)."""
    col = _db()[os.environ.get("MONGO_COLLECTION", "invoices")]
    docs = list(col.find({}, {"_id": 0, "embedding": 0}).sort("_created_at", -1))
    # Convert datetime objects to strings for JSON serialisation
    for d in docs:
        for k, v in d.items():
            if hasattr(v, "isoformat"):
                d[k] = v.isoformat()
    return docs


@app.get("/api/vendors")
def list_vendors():
    """Return all vendor profiles."""
    col = _db()["vendors"]
    docs = list(col.find({}, {"_id": 0, "embedding": 0}).sort("vendor_name", 1))
    for d in docs:
        for k, v in d.items():
            if hasattr(v, "isoformat"):
                d[k] = v.isoformat()
    return docs


@app.get("/api/vendors/search")
def vendor_vector_search(q: str, limit: int = 5):
    """Semantic vector search across vendor profiles."""
    results = search_similar_vendors(q, limit)
    for d in results:
        for k, v in d.items():
            if hasattr(v, "isoformat"):
                d[k] = v.isoformat()
    return results


@app.get("/api/stats")
def stats():
    """Quick stats for the dashboard."""
    from mongo_client import AP_DOCUMENTS_COLLECTION, DOC_TYPE_INVOICE
    inv_col = _db()[AP_DOCUMENTS_COLLECTION]
    ven_col = _db()["vendors"]
    pipeline = [
        {"$match": {"doc_type": DOC_TYPE_INVOICE}},
        {"$group": {"_id": None, "total": {"$sum": "$total_amount"}, "count": {"$sum": 1}}},
    ]
    agg = list(inv_col.aggregate(pipeline))
    total_amount = agg[0]["total"] if agg else 0
    inv_count = agg[0]["count"] if agg else 0
    return {
        "invoice_count": inv_count,
        "vendor_count": ven_col.count_documents({}),
        "total_amount": total_amount,
    }
