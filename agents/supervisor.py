"""
agents.supervisor
─────────────────
The Risk Supervisor consolidates the four specialist reports into a single
verdict, risk score, narrative, and recommended next steps. Claude is the
primary judge (tool-use mode for structured output); a deterministic
fallback derived from the worst signal across reports kicks in if the
Anthropic call fails so the demo never stalls.

The supervisor only *decides*; persistence to `match_results` /
`fraud_audit` is handled by `agents.finalize` after the (optional)
Tier 2 investigators have written their case file. That way the
persisted document always reflects the complete agent team's output.
"""

from __future__ import annotations

import json
import logging
import os
import time

import anthropic

from .base import APState, SEVERITY_RANK, Severity, Verdict

log = logging.getLogger(__name__)

AGENT_NAME = "supervisor"

SYSTEM_PROMPT = """You are the Risk Supervisor for MongoDB's Accounts Payable team.

Four specialist agents have just inspected a single invoice. Your job is to
read their reports and decide what the AP team should do.

Issue exactly one verdict:
  • approve         — pay it; no material risk
  • hold_for_review — pay only after a human confirms a specific concern
  • block           — do not pay; strong fraud or control signal

Then assign a risk_score in 0..100 (0 clean, 100 obvious fraud), write a
short executive summary (≤2 sentences), and list 1-3 concrete next actions.

Decision rules:
  • Any CRITICAL signal → block.
  • Any HIGH signal → at minimum hold_for_review (unless other signals make
    the case for block; e.g. unknown vendor + price creep + qty mismatch).
  • Multiple MEDIUM signals across different agents → hold_for_review.
  • Only INFO / LOW signals → approve.

Always cite the specific agent and signal code that drove your verdict.
"""

SUBMIT_VERDICT_TOOL = {
    "name": "submit_verdict",
    "description": "Submit your final verdict for this invoice.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["approve", "hold_for_review", "block"]},
            "risk_score": {"type": "integer", "minimum": 0, "maximum": 100},
            "summary": {"type": "string"},
            "recommended_actions": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1, "maxItems": 3,
            },
        },
        "required": ["verdict", "risk_score", "summary", "recommended_actions"],
    },
}


def supervisor_node(state: APState) -> dict:
    started = time.perf_counter()
    invoice = state.get("invoice") or {}
    reports = state.get("reports") or []

    decision = _ask_claude(invoice, reports) or _fallback_decision(reports)
    decision["agent"] = AGENT_NAME
    decision["elapsed_ms"] = int((time.perf_counter() - started) * 1000)

    log.info("🛡️  Supervisor: verdict=%s risk=%d  decided_by=%s",
             decision["verdict"], decision["risk_score"], decision.get("decided_by"))
    return {"final_verdict": decision}


def _ask_claude(invoice: dict, reports: list[dict]) -> dict | None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        log.warning("ANTHROPIC_API_KEY missing — using deterministic fallback")
        return None
    client = anthropic.Anthropic(api_key=api_key)
    model = os.environ.get("CLAUDE_MODEL", "claude-opus-4-5")

    user_msg = (
        "Invoice under review:\n"
        f"{json.dumps(_invoice_brief(invoice), indent=2, default=str)}\n\n"
        "Specialist agent reports:\n"
        f"{json.dumps(reports, indent=2, default=str)}\n\n"
        "Call submit_verdict with your decision."
    )

    try:
        resp = client.messages.create(
            model=model, max_tokens=1024, temperature=0,
            system=SYSTEM_PROMPT,
            tools=[SUBMIT_VERDICT_TOOL],
            tool_choice={"type": "tool", "name": "submit_verdict"},
            messages=[{"role": "user", "content": user_msg}],
        )
    except Exception as exc:
        log.warning("⚠️  Supervisor Claude call failed (%s) — falling back", exc)
        return None

    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "submit_verdict":
            out = dict(block.input)
            out["decided_by"] = "claude"
            return out
    return None


def _invoice_brief(invoice: dict) -> dict:
    keep = ("invoice_number", "vendor_name", "po_reference", "total_amount",
            "invoice_date", "due_date", "currency", "line_items", "scenario_id")
    return {k: invoice.get(k) for k in keep if k in invoice}


def _fallback_decision(reports: list[dict]) -> dict:
    """Severity roll-up used when Claude isn't reachable. Keeps the demo alive."""
    worst = Severity.INFO
    drivers: list[str] = []
    for r in reports:
        for s in r.get("signals") or []:
            sev = Severity(s["severity"])
            if SEVERITY_RANK[sev] > SEVERITY_RANK[worst]:
                worst = sev
                drivers = [f"{r['agent']}::{s['code']}"]
            elif sev == worst:
                drivers.append(f"{r['agent']}::{s['code']}")
    if worst == Severity.CRITICAL:
        verdict, score = Verdict.BLOCK, 90
    elif worst == Severity.HIGH:
        verdict, score = Verdict.HOLD, 65
    elif worst == Severity.MEDIUM:
        verdict, score = Verdict.HOLD, 45
    elif worst == Severity.LOW:
        verdict, score = Verdict.APPROVE, 20
    else:
        verdict, score = Verdict.APPROVE, 5
    return {
        "verdict": verdict.value,
        "risk_score": score,
        "summary": (f"Severity rollup: worst={worst.value}; drivers={drivers[:3]}."
                    if drivers else "All specialists clean."),
        "recommended_actions": _default_actions(verdict),
        "decided_by": "fallback",
    }


def _default_actions(verdict: Verdict) -> list[str]:
    if verdict == Verdict.BLOCK:
        return ["Do not pay.", "Open fraud investigation.", "Notify procurement."]
    if verdict == Verdict.HOLD:
        return ["Route to AP manager for human review.", "Verify with vendor by phone."]
    return ["Schedule for payment per Net terms."]
