"""
agents.finalize
───────────────
Terminal node of the DAG. Persists the final verdict + every agent report
to MongoDB after the supervisor has decided and the optional Tier 2
investigators (Fraud Investigator / Vendor Onboarding) have written their
case file.

Centralising persistence here — instead of inside the supervisor — keeps
two invariants:
  • the `match_results` document always reflects the *complete* agent
    team's output, including any investigator reports;
  • the supervisor is purely a decision node, easy to test in isolation
    without side effects.
"""

from __future__ import annotations

import logging

from mongo_client import append_fraud_audit_entry, upsert_match_result

from .base import APState

log = logging.getLogger(__name__)

AGENT_NAME = "finalize"


def finalize_node(state: APState) -> dict:
    invoice = state.get("invoice") or {}
    reports = state.get("reports") or []
    decision = state.get("final_verdict") or {}

    box_file_id = invoice.get("box_file_id") or state.get("invoice_box_file_id")
    scenario_id = invoice.get("scenario_id")

    match_doc = {
        "invoice_box_file_id": box_file_id,
        "invoice_number": invoice.get("invoice_number"),
        "vendor_name": invoice.get("vendor_name"),
        "po_reference": invoice.get("po_reference"),
        "total_amount": invoice.get("total_amount"),
        "scenario_id": scenario_id,
        "verdict": decision.get("verdict"),
        "risk_score": decision.get("risk_score"),
        "summary": decision.get("summary"),
        "recommended_actions": decision.get("recommended_actions"),
        "reports": reports,
        "decided_by": decision.get("decided_by", "claude"),
    }
    upsert_match_result(match_doc)

    for r in reports:
        append_fraud_audit_entry({
            "invoice_box_file_id": box_file_id,
            "agent": r.get("agent"),
            "verdict": r.get("verdict"),
            "signals": r.get("signals"),
            "summary": r.get("summary"),
            "scenario_id": scenario_id,
        })
    append_fraud_audit_entry({
        "invoice_box_file_id": box_file_id,
        "agent": "supervisor",
        "verdict": decision.get("verdict"),
        "summary": decision.get("summary"),
        "risk_score": decision.get("risk_score"),
        "scenario_id": scenario_id,
    })

    log.info("💾  Finalize: persisted verdict=%s with %d agent report(s)",
             decision.get("verdict"), len(reports))
    return {}
