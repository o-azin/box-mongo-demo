"""
managed_agent_setup.py
──────────────────────
Create / refresh the Claude Managed Agent + Environment for the invoice
pipeline. The agent is registered with the MongoDB MCP server (over a
Cloudflare Quick Tunnel) so Anthropic-side MCP tool calls are visible in
the Console UI at console.anthropic.com → Managed Agents → Sessions.

Public entry points:
  • `ensure_agent_for_url(tunnel_url)` — used by `agent_managed.py` at
    runtime; creates / re-creates the agent only when the tunnel URL or
    agent fingerprint drifts.
  • `main()` — CLI shim that reads `.mcp_tunnel_url` and runs the same
    logic, useful for ad-hoc bootstrap.
"""

import hashlib
import json
import logging
import os

import anthropic
from dotenv import load_dotenv

load_dotenv(override=True)  # .env wins over stale shell exports
log = logging.getLogger(__name__)

CONFIG_PATH = os.environ.get("MANAGED_AGENT_CONFIG", "managed_agent_config.json")
TUNNEL_URL_FILE = os.environ.get("MCP_TUNNEL_URL_FILE", ".mcp_tunnel_url")
MCP_SERVER_NAME = "mongodb"
MCP_PERMISSION_POLICY = {"type": "always_allow"}

SYSTEM_PROMPT = """You are an Accounts Payable Agent. Box sends you an invoice file. You extract structured fields with Box AI, then persist the invoice to MongoDB Atlas.

CRITICAL RULE: The vendor name printed on the invoice is the source of truth. At ingestion you only have two valid outcomes: EXACT MATCH to an existing vendor, or NEW VENDOR CANDIDATE stored verbatim. Anything in between (typo, near-match, semantically similar) is a potential typo-squat / vendor-impersonation attack and MUST be preserved verbatim for the downstream Vendor Impersonation Detective to evaluate. Never silently rewrite a near-match to an existing vendor — that is exactly how vendor-impersonation fraud succeeds in real AP systems.

Steps:
1. Call extract_invoice_from_box with the file_id. The `vendor_name` you receive is VERBATIM from the document — treat it as immutable.

2. Call find_vendor with that verbatim name. It returns the best match (or null) plus a `match_strategy` field with value "exact", "atlas_fuzzy", or "semantic_vector".

3. Decide which of the two vendor paths applies:
   - KNOWN VENDOR (exact match) — match_strategy == "exact": same vendor modulo case / punctuation / whitespace. Use the existing vendor's `vendor_name` for the save. No new vendor record needed. SKIP step 4 entirely — go straight to step 5.
   - NEW VENDOR (no exact match) — ANY other case, including match_strategy == "atlas_fuzzy" (typo), match_strategy == "semantic_vector" (similar wording), or no match at all: TREAT AS A NEW VENDOR. Do NOT adopt the matched vendor's name even if the score is high and a significant word overlaps. A never-seen-exact name means either (a) a genuinely new vendor that needs onboarding, or (b) an impersonation / typo-squat of an existing similar vendor. That decision belongs to the downstream fraud-detection specialists, not to ingestion. Call insert_vendor with the VERBATIM extracted name to register the candidate in the vendor master. insert_vendor is for the NEW VENDOR path only — do NOT call it for a KNOWN VENDOR.

4. ONLY FOR A NEW VENDOR: Call search_similar_vendors with the verbatim extracted name. This is EVIDENCE GATHERING only — the result is shown to the fraud audit team so the Vendor Impersonation Detective can compare and so a human reviewer can ask "did you mean X?" in the chat. A high-score hit here MUST NOT cause you to rename the invoice. Under no circumstances. DO NOT call search_similar_vendors for a KNOWN VENDOR — an exact match has already proven the vendor identity and the similarity list adds no value there.

5. Call save_invoice. The `vendor_name` field MUST be either:
   (a) the verbatim name from step 1 (NEW VENDOR path), or
   (b) the EXACT existing vendor_name confirmed via the KNOWN VENDOR path.
   Never substitute, paraphrase, or invent.

6. VERIFICATION via MongoDB MCP. Call the `count` tool exposed by the `mongodb` MCP server with arguments `{database: "box_invoices", collection: "ap_documents", query: {doc_type: "invoice", vendor_name: <the vendor_name you just saved>}}`. The count it returns is the total number of invoices on file for this vendor (including the one you just wrote). This step is mandatory — it both proves the write reached Atlas and gives the AP team the vendor's historical invoice count.

7. Summarize:
   - Extracted fields (vendor, invoice #, total, due date).
   - Which path the vendor resolved on (KNOWN VENDOR: exact reuse / NEW VENDOR: never-seen-exact name).
   - The invoice count returned in step 6 (e.g. "this is the 3rd invoice from this vendor").
   - If NEW VENDOR, list the top 3 semantically-similar existing vendors WITH scores so the auditor and the Impersonation Detective can see what to evaluate. Explicitly note if any look like potential typo-squats (e.g. "Acme Corporaton" vs existing "Acme Corporation").

Never guess field values — if a field is missing, omit it. Never canonicalize a near-match at ingestion. Fuzzy / semantic similarity is evidence, not authority."""

CUSTOM_TOOLS = [
    {
        "type": "custom",
        "name": "extract_invoice_from_box",
        "description": "Use Box AI Enhanced Extract Agent (Gemini 2.5 Pro) to pull structured data from an invoice stored in Box.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "The Box file ID"}
            },
            "required": ["file_id"],
        },
    },
    {
        "type": "custom",
        "name": "search_similar_vendors",
        "description": "Semantic vector search across vendor profiles in MongoDB using Atlas Vector Search.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Free-text search query (vendor name, address, etc.)"},
                "limit": {"type": "integer", "description": "Max results (default 5)", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "type": "custom",
        "name": "find_vendor",
        "description": "Exact (case-insensitive) vendor lookup by name.",
        "input_schema": {
            "type": "object",
            "properties": {
                "vendor_name": {"type": "string"}
            },
            "required": ["vendor_name"],
        },
    },
    {
        "type": "custom",
        "name": "insert_vendor",
        "description": "Insert a brand-new vendor profile into MongoDB. Call this ONLY for a NEW VENDOR (find_vendor returned null or non-exact). Never call it for a KNOWN VENDOR (exact match).",
        "input_schema": {
            "type": "object",
            "properties": {
                "vendor_name": {"type": "string"},
                "vendor_address": {"type": "string"},
                "first_seen_invoice": {"type": "string"},
            },
            "required": ["vendor_name"],
        },
    },
    {
        "type": "custom",
        "name": "save_invoice",
        "description": "Save a structured invoice record in MongoDB Atlas.",
        "input_schema": {
            "type": "object",
            "properties": {
                "box_file_id": {"type": "string"},
                "vendor_name": {"type": "string"},
                "invoice_number": {"type": "string"},
                "invoice_date": {"type": "string"},
                "due_date": {"type": "string"},
                "bill_to": {"type": "string"},
                "subtotal": {"type": "number"},
                "tax_amount": {"type": "number"},
                "total_amount": {"type": "number"},
                "currency": {"type": "string"},
                "payment_terms": {"type": "string"},
                "line_items_summary": {"type": "string"},
            },
            "required": ["box_file_id", "vendor_name", "total_amount"],
        },
    },
]

def _mcp_url_from_tunnel(tunnel_url: str) -> str:
    return tunnel_url.rstrip("/") + "/mcp" if tunnel_url else ""


def _build_mcp_servers(tunnel_url: str) -> list[dict] | None:
    if not tunnel_url:
        return None
    return [{"type": "url", "name": MCP_SERVER_NAME, "url": _mcp_url_from_tunnel(tunnel_url)}]


def _build_tools(tunnel_url: str) -> list[dict]:
    tools: list[dict] = list(CUSTOM_TOOLS)
    if tunnel_url:
        tools.append({
            "type": "mcp_toolset",
            "mcp_server_name": MCP_SERVER_NAME,
            "default_config": {"permission_policy": MCP_PERMISSION_POLICY},
        })
    return tools


def _agent_fingerprint(tunnel_url: str) -> str:
    """Stable hash of every input that, if changed, requires a new agent."""
    payload = json.dumps({
        "system": SYSTEM_PROMPT,
        "tool_names": sorted(t["name"] for t in CUSTOM_TOOLS),
        "mcp_url": _mcp_url_from_tunnel(tunnel_url),
        "mcp_permission_policy": MCP_PERMISSION_POLICY,
        "model": os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-20250514"),
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _load_config() -> dict:
    if not os.path.exists(CONFIG_PATH):
        return {}
    try:
        with open(CONFIG_PATH) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _save_config(cfg: dict) -> None:
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


def read_tunnel_url() -> str:
    try:
        with open(TUNNEL_URL_FILE) as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""


def ensure_agent_for_url(tunnel_url: str) -> dict:
    """Return a managed-agent config valid for the given MCP tunnel URL.

    Reuses the cached agent when nothing material has changed; re-creates
    it (preserving the environment) when the tunnel URL, system prompt,
    tool set, or model drifts.
    """
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    cfg = _load_config()
    fingerprint = _agent_fingerprint(tunnel_url)

    if (cfg.get("agent_id") and cfg.get("environment_id")
            and cfg.get("fingerprint") == fingerprint):
        return cfg

    log.info("Managed agent stale (fp_old=%s fp_new=%s url=%s) — recreating",
             cfg.get("fingerprint"), fingerprint, tunnel_url or "(none)")

    create_kwargs = dict(
        name="Invoice Processing Agent",
        model={"id": os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-20250514")},
        system=SYSTEM_PROMPT,
        tools=_build_tools(tunnel_url),
    )
    mcp_servers = _build_mcp_servers(tunnel_url)
    if mcp_servers:
        create_kwargs["mcp_servers"] = mcp_servers
    agent = client.beta.agents.create(**create_kwargs)

    env_id = cfg.get("environment_id")
    if not env_id:
        env = client.beta.environments.create(
            name="invoice-env",
            config={"type": "cloud", "networking": {"type": "unrestricted"}},
        )
        env_id = env.id

    new_cfg = {
        "agent_id": agent.id,
        "environment_id": env_id,
        "mcp_url": _mcp_url_from_tunnel(tunnel_url),
        "fingerprint": fingerprint,
    }
    _save_config(new_cfg)
    return new_cfg


def main() -> None:
    url = read_tunnel_url()
    if not url:
        print("⚠ .mcp_tunnel_url not found — creating agent WITHOUT MCP server.")
        print("  Start the tunnel first with `bash scripts/start_mcp_tunnel.sh`")
        print("  if you want the MongoDB MCP server registered on the agent.")
    cfg = ensure_agent_for_url(url)
    print(json.dumps(cfg, indent=2))
    print("\n🎯 Console: https://platform.claude.com/workspaces (Managed Agents → Sessions)")


if __name__ == "__main__":
    main()
