"""
agent.py
────────
Claude Managed Agent — the "brain" of the pipeline.

Architecture (from the blog post):
  Box  →  FastAPI webhook  →  Claude  →  MongoDB Atlas
                               ↑
                          Tool: Box AI Enhanced Extract  (reads the invoice)
                          Tool: find_vendor              (checks vendor memory)
                          Tool: insert_vendor            (creates new profiles)
                          Tool: save_invoice             (stores to MongoDB)

Claude receives the Box file_id, reasons through what to do,
and calls the right tools in the right order — autonomously.
"""

import json
import logging
import os

import anthropic
from dotenv import load_dotenv

from box_extractor import extract_invoice
from mongo_client import find_vendor, save_invoice, insert_vendor, search_similar_vendors

load_dotenv(override=True)  # .env wins over stale shell exports
log = logging.getLogger(__name__)

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an Accounts Payable Agent. Box sends you an invoice file. You extract structured fields with Box AI, then persist the invoice to MongoDB Atlas.

CRITICAL RULE: The vendor name printed on the invoice is the source of truth. At ingestion you only have two valid outcomes: EXACT MATCH to an existing vendor, or NEW VENDOR CANDIDATE stored verbatim. Anything in between (typo, near-match, semantically similar) is a potential typo-squat / vendor-impersonation attack and MUST be preserved verbatim for the downstream Vendor Impersonation Detective to evaluate. Never silently rewrite a near-match to an existing vendor — that is exactly how vendor-impersonation fraud succeeds in real AP systems.

Steps:
1. Call extract_invoice_from_box with the file_id. The `vendor_name` you receive is VERBATIM from the document — treat it as immutable.

2. Call find_vendor with that verbatim name. It returns the best match (or null) plus a `match_strategy` field with value "exact", "atlas_fuzzy", or "semantic_vector".

3. Decide which of the two vendor paths applies:
   - KNOWN VENDOR (exact match) — match_strategy == "exact": same vendor modulo case / punctuation / whitespace. Use the existing vendor's `vendor_name` for the save. No new vendor record needed.
   - NEW VENDOR (no exact match) — ANY other case, including match_strategy == "atlas_fuzzy" (typo) and match_strategy == "semantic_vector" (similar wording): TREAT AS A NEW VENDOR. Do NOT adopt the matched vendor's name even if the score is high and a significant word overlaps. A never-seen-exact name means either (a) a genuinely new vendor that needs onboarding, or (b) an impersonation / typo-squat of an existing similar vendor. That decision belongs to the downstream fraud-detection specialists, not to ingestion. Call insert_vendor with the VERBATIM extracted name to register the candidate in the vendor master. Only call insert_vendor for a NEW VENDOR — never for a KNOWN VENDOR.

4. Call search_similar_vendors with the verbatim extracted name. This is EVIDENCE GATHERING only — the result is shown to the fraud audit team so the Vendor Impersonation Detective can compare and so a human reviewer can ask "did you mean X?" in the chat. A high-score hit here MUST NOT cause you to rename the invoice. Under no circumstances.

5. Call save_invoice. The `vendor_name` field MUST be either:
   (a) the verbatim name from step 1 (NEW VENDOR path), or
   (b) the EXACT existing vendor_name confirmed via the KNOWN VENDOR path.
   Never substitute, paraphrase, or invent.

6. Summarize:
   - Extracted fields (vendor, invoice #, total, due date).
   - Which path the vendor resolved on (KNOWN VENDOR: exact reuse / NEW VENDOR: never-seen-exact name).
   - If NEW VENDOR, list the top 3 semantically-similar existing vendors WITH scores so the auditor and the Impersonation Detective can see what to evaluate. Explicitly note if any look like potential typo-squats (e.g. "Acme Corporaton" vs existing "Acme Corporation").

Never guess field values — if a field is missing, omit it. Never canonicalize a near-match at ingestion. Fuzzy / semantic similarity is evidence, not authority."""

# ── Tool schemas ──────────────────────────────────────────────────────────────
TOOLS = [
    {
        "name": "extract_invoice_from_box",
        "description": "Use Box AI Enhanced Extract Agent (Gemini 2.5 Pro) to pull structured data from an invoice stored in Box. Returns vendor, amounts, dates, line items, etc.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "The Box file ID"}
            },
            "required": ["file_id"],
        },
    },
    {
        "name": "search_similar_vendors",
        "description": "Semantic vector search across all vendor profiles in MongoDB using Atlas Vector Search. Use this to find vendors with similar names or addresses — e.g. 'Acme Corp' will match 'Acme Corporation'. Returns a ranked list with similarity scores.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Free-text search query (vendor name, address, etc.)"},
                "limit": {"type": "integer", "description": "Max results to return (default 5)", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "find_vendor",
        "description": (
            "Fuzzy vendor lookup. Tries case-insensitive exact match, then "
            "MongoDB Atlas Search with fuzzy text matching (Lucene Damerau-"
            "Levenshtein, maxEdits=2 — tolerates typos and small variations), "
            "then a vector-similarity fallback for paraphrases. Returns the "
            "matched vendor (with `match_strategy` in {exact, atlas_fuzzy, "
            "semantic_vector}) or null."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "vendor_name": {"type": "string"}
            },
            "required": ["vendor_name"],
        },
    },
    {
        "name": "insert_vendor",
        "description": "Insert a brand-new vendor profile into MongoDB. Call this ONLY for a NEW VENDOR (find_vendor returned null or non-exact). Never call it for a KNOWN VENDOR (exact match).",
        "input_schema": {
            "type": "object",
            "properties": {
                "vendor_name":        {"type": "string"},
                "vendor_address":     {"type": "string"},
                "first_seen_invoice": {"type": "string"},
            },
            "required": ["vendor_name"],
        },
    },
    {
        "name": "save_invoice",
        "description": "Save or update a structured invoice record in MongoDB Atlas.",
        "input_schema": {
            "type": "object",
            "properties": {
                "box_file_id":        {"type": "string"},
                "vendor_name":        {"type": "string"},
                "invoice_number":     {"type": "string"},
                "invoice_date":       {"type": "string"},
                "due_date":           {"type": "string"},
                "bill_to":            {"type": "string"},
                "subtotal":           {"type": "number"},
                "tax_amount":         {"type": "number"},
                "total_amount":       {"type": "number"},
                "currency":           {"type": "string"},
                "payment_terms":      {"type": "string"},
                "line_items_summary": {"type": "string"},
            },
            "required": ["box_file_id", "vendor_name", "total_amount"],
        },
    },
]

# ── Tool dispatcher ───────────────────────────────────────────────────────────

def _run_tool(name: str, inputs: dict) -> str:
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

# ── Agentic loop ──────────────────────────────────────────────────────────────

def run_agent(file_id: str, file_name: str) -> str:
    """
    Kick off a Claude agent session for one invoice file.
    Claude autonomously extracts, checks vendor memory, and writes to MongoDB.
    Returns Claude's plain-text summary of what it did.
    """
    summary = ""
    for event in run_agent_streaming(file_id, file_name):
        if event["type"] == "summary":
            summary = event["text"]
    return summary or "Agent finished."


def run_agent_streaming(file_id: str, file_name: str):
    """
    Streaming agent dispatcher.

    AGENT_MODE=managed  → Anthropic Managed Agents (beta sessions API).
                          Sessions appear in Console → Managed Agents → Sessions.
    AGENT_MODE=messages → Stateless Messages API loop (this file).
                          No session object; appears under Logs only.

    Default is "managed". Set AGENT_MODE=messages to revert.
    """
    mode = os.environ.get("AGENT_MODE", "managed").lower()
    if mode == "managed":
        try:
            from agent_managed import run_agent_streaming as _managed
        except Exception as exc:
            log.warning("Managed agent unavailable (%s) — falling back to Messages API.", exc)
        else:
            yield from _managed(file_id, file_name)
            return
    yield from _run_agent_streaming_messages(file_id, file_name)


def _run_agent_streaming_messages(file_id: str, file_name: str):
    """Original stateless Messages API implementation (kept as a safe fallback)."""
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    model  = os.environ.get("CLAUDE_MODEL", "claude-opus-4-5")

    messages = [{"role": "user", "content": f"Process this invoice. Box file_id: {file_id}  file_name: {file_name}"}]
    log.info("🤖  Claude agent started — model=%s  file=%s", model, file_name)

    while True:
        response = client.messages.create(
            model=model, max_tokens=4096,
            system=SYSTEM_PROMPT, tools=TOOLS, messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        # Yield any text blocks as thinking
        for block in response.content:
            if hasattr(block, "text") and block.text:
                if response.stop_reason == "end_turn":
                    yield {"type": "summary", "text": block.text}
                else:
                    yield {"type": "thinking", "text": block.text}

        if response.stop_reason == "end_turn":
            return

        if response.stop_reason == "tool_use":
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    log.info("🔧  Claude → %s(%s)", block.name, json.dumps(block.input)[:200])
                    yield {"type": "tool_call", "name": block.name, "input": block.input}

                    result_str = _run_tool(block.name, block.input)
                    result_data = json.loads(result_str)
                    log.info("   ↳ %s", result_str[:200])

                    yield {"type": "tool_result", "name": block.name, "result": result_data}
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": result_str})
            messages.append({"role": "user", "content": results})
            continue

        break
