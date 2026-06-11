"""
agent_managed.py
────────────────
Claude Managed Agent (beta sessions) variant of the invoice agent.

Same yielded event shape as agent.run_agent_streaming so dashboard.py
can consume it without changes, plus one extra event:
    {"type": "session_created", "session_id": "...", "url": "..."}

Selected via AGENT_MODE=managed (default). Falls back to the stateless
Messages API implementation in agent.py when AGENT_MODE=messages.
"""

import json
import logging
import os
import urllib.error
import urllib.request

import anthropic
from dotenv import load_dotenv

from box_extractor import extract_invoice
from mongo_client import find_vendor, save_invoice, insert_vendor, search_similar_vendors
from managed_agent_setup import ensure_agent_for_url, read_tunnel_url

load_dotenv(override=True)  # .env wins over stale shell exports
log = logging.getLogger(__name__)

MCP_PREFLIGHT_TIMEOUT_S = float(os.environ.get("MCP_PREFLIGHT_TIMEOUT", "8"))


def _preflight_mcp(mcp_url: str) -> None:
    """Verify the MCP tunnel responds to a JSON-RPC `initialize` before we
    hand the URL to Anthropic. Quick Tunnels get revoked silently after
    long idle, which surfaces as a confusing 502 on the first managed-agent
    call in the Console; failing fast here turns that into an actionable
    error pointing at `scripts/start_mcp_tunnel.sh`.
    """
    if not mcp_url:
        raise RuntimeError(
            "MCP tunnel URL is empty. Start the tunnel first:\n"
            "    bash scripts/start_mcp_tunnel.sh"
        )
    payload = json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                   "clientInfo": {"name": "preflight", "version": "0"}},
    }).encode()
    req = urllib.request.Request(
        mcp_url, data=payload, method="POST",
        headers={"Content-Type": "application/json",
                 "Accept": "application/json, text/event-stream"},
    )
    try:
        with urllib.request.urlopen(req, timeout=MCP_PREFLIGHT_TIMEOUT_S) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status} from {mcp_url}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise RuntimeError(
            f"MongoDB MCP tunnel is unreachable at {mcp_url} ({exc}). "
            "The Cloudflare Quick Tunnel was likely revoked. Restart it:\n"
            "    bash scripts/start_mcp_tunnel.sh"
        ) from exc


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


def _session_url(session_id: str) -> str:
    workspace = os.environ.get("ANTHROPIC_WORKSPACE", "default")
    return f"https://platform.claude.com/workspaces/{workspace}/sessions/{session_id}"


def run_agent_streaming(file_id: str, file_name: str):
    """
    Streaming agent backed by Anthropic's Managed Agents (beta sessions) API.
    Sessions are visible at Console → Managed Agents → Sessions.

    Yields the same event types as agent.run_agent_streaming, plus:
      {"type": "session_created", "session_id": "...", "url": "..."}
    """
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    cfg = ensure_agent_for_url(read_tunnel_url())
    _preflight_mcp(cfg.get("mcp_url", ""))

    session = client.beta.sessions.create(
        agent=cfg["agent_id"],
        environment_id=cfg["environment_id"],
        title=f"Process {file_name}",
    )
    log.info("🤖  Managed agent session created — id=%s  file=%s", session.id, file_name)
    yield {"type": "session_created", "session_id": session.id, "url": _session_url(session.id)}

    client.beta.sessions.events.send(
        session.id,
        events=[{
            "type": "user.message",
            "content": [{
                "type": "text",
                "text": f"Process this invoice. Box file_id: {file_id}  file_name: {file_name}",
            }],
        }],
    )

    # ── Stream / tool-loop ────────────────────────────────────────────────────
    last_text = ""

    while True:
        tool_events: dict = {}  # event_id -> agent.custom_tool_use event

        with client.beta.sessions.events.stream(session.id) as stream:
            broke_for_tools = False
            for event in stream:
                etype = getattr(event, "type", None)

                if etype == "agent.message":
                    text_parts = []
                    for block in getattr(event, "content", []) or []:
                        if hasattr(block, "text") and block.text:
                            text_parts.append(block.text)
                    if text_parts:
                        last_text = "".join(text_parts)
                        yield {"type": "thinking", "text": last_text}

                elif etype == "agent.custom_tool_use":
                    tool_events[event.id] = event
                    yield {
                        "type": "tool_call",
                        "name": event.name,
                        "input": getattr(event, "input", {}) or {},
                    }

                elif etype == "agent.mcp_tool_use":
                    # Executed by Anthropic's runtime against the MCP server —
                    # we only surface it so the trace UI shows the call.
                    server = getattr(event, "mcp_server_name", "mcp")
                    yield {
                        "type": "tool_call",
                        "name": f"mcp:{server}.{event.name}",
                        "input": getattr(event, "input", {}) or {},
                    }

                elif etype == "agent.mcp_tool_result":
                    text_parts = []
                    for block in getattr(event, "content", []) or []:
                        if hasattr(block, "text") and block.text:
                            text_parts.append(block.text)
                    payload = "".join(text_parts) if text_parts else ""
                    try:
                        result_data = json.loads(payload) if payload else payload
                    except json.JSONDecodeError:
                        result_data = payload
                    server = getattr(event, "mcp_server_name", "mcp")
                    yield {
                        "type": "tool_result",
                        "name": f"mcp:{server}.{getattr(event, 'name', '?')}",
                        "result": result_data,
                    }

                elif etype == "session.status_idle":
                    stop = getattr(event, "stop_reason", None)
                    stop_type = getattr(stop, "type", None) if stop else None

                    if stop_type == "requires_action":
                        results_to_send = []
                        for event_id in stop.event_ids:
                            tool_event = tool_events.get(event_id)
                            if tool_event is None:
                                continue
                            result_str = _run_tool(tool_event.name, getattr(tool_event, "input", {}) or {})
                            try:
                                result_data = json.loads(result_str)
                            except Exception:
                                result_data = result_str
                            yield {"type": "tool_result", "name": tool_event.name, "result": result_data}
                            results_to_send.append({
                                "type": "user.custom_tool_result",
                                "custom_tool_use_id": event_id,
                                "content": [{"type": "text", "text": result_str}],
                            })
                        if results_to_send:
                            client.beta.sessions.events.send(session.id, events=results_to_send)
                        broke_for_tools = True
                        break  # re-open stream for the next round

                    # end_turn / max_tokens / etc. — agent is done
                    if last_text:
                        yield {"type": "summary", "text": last_text}
                    return

            if not broke_for_tools:
                # Stream ended without an idle event (defensive)
                if last_text:
                    yield {"type": "summary", "text": last_text}
                return
