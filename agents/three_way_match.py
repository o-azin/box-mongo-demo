"""
agents.three_way_match
──────────────────────
Confirms the structural integrity of the invoice → PO → receipt triangle:
  • does every invoice line have a matching PO line?
  • does the invoice reference an existing PO at all?
  • do the receipt totals support the invoiced quantities?

Numeric drift (price creep, quantity over-billing) is left to the
Price/Qty Anomaly agent so each report stays narrowly focused.
"""

from __future__ import annotations

import logging
import time

from .base import (
    AgentReport,
    APState,
    RiskSignal,
    Severity,
    Verdict,
    align_invoice_lines,
)

log = logging.getLogger(__name__)

AGENT_NAME = "three_way_match"


def three_way_match_node(state: APState) -> dict:
    started = time.perf_counter()
    invoice = state.get("invoice") or {}
    po = state.get("purchase_order")
    receipts = state.get("receipts") or []
    signals: list[RiskSignal] = []

    inv_no = invoice.get("invoice_number") or "?"
    po_ref = (invoice.get("po_reference") or "").strip()

    # 1) Is there a PO at all?
    if not po_ref:
        signals.append(RiskSignal(
            code="ORPHAN_INVOICE_NO_PO_REF",
            severity=Severity.CRITICAL,
            message=f"Invoice {inv_no} references no purchase order.",
            detail={"invoice_number": inv_no},
        ))
    elif not po:
        signals.append(RiskSignal(
            code="PO_REFERENCE_NOT_FOUND",
            severity=Severity.CRITICAL,
            message=f"Invoice {inv_no} references PO {po_ref}, but no such PO exists in the system.",
            detail={"invoice_number": inv_no, "po_reference": po_ref},
        ))

    # 2) Do receipts exist?
    if po and not receipts:
        signals.append(RiskSignal(
            code="NO_RECEIPT_FOR_PO",
            severity=Severity.HIGH,
            message=f"PO {po_ref} has no goods receipt on file — cannot confirm delivery.",
            detail={"po_reference": po_ref},
        ))

    # 3) Line-item presence: every invoice line should have a PO counterpart
    alignments = align_invoice_lines(invoice, po) if po else []
    phantom_lines = [a for a in alignments if a["po_idx"] is None]
    for ph in phantom_lines:
        line = ph["inv"]
        signals.append(RiskSignal(
            code="PHANTOM_LINE_ITEM",
            severity=Severity.HIGH,
            message=(f"Invoice line '{line.get('description', '?')}' "
                     f"(${line.get('amount', '?')}) has no matching PO line."),
            detail={
                "invoice_line": line,
                "best_similarity_score": ph["score"],
            },
        ))

    # 4) Totals reconciliation (PO total vs invoice total) — informational only,
    # the anomaly agent owns the numeric verdict.
    if po:
        po_total = _to_number(po.get("total_amount"))
        inv_total = _to_number(invoice.get("total_amount"))
        if po_total and inv_total and abs(inv_total - po_total) / po_total > 0.10:
            signals.append(RiskSignal(
                code="TOTALS_DIVERGE",
                severity=Severity.MEDIUM,
                message=(f"Invoice total ${inv_total:,.2f} diverges from "
                         f"PO total ${po_total:,.2f} by more than 10%."),
                detail={"invoice_total": inv_total, "po_total": po_total},
            ))

    # Verdict roll-up for this agent alone
    if any(s.severity == Severity.CRITICAL for s in signals):
        verdict = Verdict.BLOCK
    elif any(s.severity == Severity.HIGH for s in signals):
        verdict = Verdict.HOLD
    elif signals:
        verdict = Verdict.HOLD
    else:
        verdict = Verdict.APPROVE

    summary = _summarize(verdict, signals, po is not None, len(receipts),
                        len(alignments) - len(phantom_lines), len(phantom_lines))

    report = AgentReport(
        agent=AGENT_NAME,
        verdict=verdict,
        signals=signals,
        summary=summary,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
    )
    log.info("🔗  3-Way Match: verdict=%s signals=%d  (%s)",
             verdict.value, len(signals), summary)
    return {"reports": [report.to_dict()]}


def _summarize(verdict: Verdict, signals: list[RiskSignal],
              has_po: bool, n_receipts: int,
              n_matched_lines: int, n_phantom: int) -> str:
    if not has_po:
        return "No matching PO — cannot perform 3-way match."
    parts = [f"{n_matched_lines} line(s) matched PO"]
    if n_phantom:
        parts.append(f"{n_phantom} phantom line(s)")
    if n_receipts:
        parts.append(f"{n_receipts} receipt(s) on file")
    else:
        parts.append("no receipt")
    return "; ".join(parts) + f" → {verdict.value}"


def _to_number(v) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None
