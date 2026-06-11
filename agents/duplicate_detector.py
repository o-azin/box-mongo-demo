"""
agents.duplicate_detector
─────────────────────────
Flags suspected duplicate-submission fraud: another invoice already in
MongoDB for the same vendor + PO reference + total amount, or an
identical invoice_number reused.
"""

from __future__ import annotations

import logging
import time

from mongo_client import find_invoices_by_po_reference

from .base import (
    AgentReport,
    APState,
    RiskSignal,
    Severity,
    Verdict,
)

log = logging.getLogger(__name__)

AGENT_NAME = "duplicate_detector"


def duplicate_detector_node(state: APState) -> dict:
    started = time.perf_counter()
    invoice = state.get("invoice") or {}
    signals: list[RiskSignal] = []

    inv_no = invoice.get("invoice_number") or "?"
    box_file_id = invoice.get("box_file_id")
    po_ref = (invoice.get("po_reference") or "").strip()
    vendor = (invoice.get("vendor_name") or "").strip()
    total = _to_number(invoice.get("total_amount"))

    candidates = find_invoices_by_po_reference(po_ref, exclude_box_file_id=box_file_id) if po_ref else []

    # Same PO + same vendor + same total → almost certainly a re-submission.
    exact_dupes = [
        c for c in candidates
        if (c.get("vendor_name") or "").strip().lower() == vendor.lower()
        and total is not None
        and _to_number(c.get("total_amount")) == total
    ]
    for dup in exact_dupes:
        signals.append(RiskSignal(
            code="DUPLICATE_INVOICE",
            severity=Severity.CRITICAL,
            message=(f"Invoice {inv_no} appears to duplicate previously submitted "
                     f"invoice {dup.get('invoice_number', '?')} "
                     f"(same vendor, same PO {po_ref}, same total ${total:,.2f})."),
            detail={
                "duplicate_invoice_number": dup.get("invoice_number"),
                "duplicate_box_file_id": dup.get("box_file_id"),
                "po_reference": po_ref,
                "total_amount": total,
            },
        ))

    # Same PO + same vendor but different total → potential split-billing or amended re-issue.
    soft_dupes = [
        c for c in candidates
        if c not in exact_dupes
        and (c.get("vendor_name") or "").strip().lower() == vendor.lower()
    ]
    for dup in soft_dupes:
        signals.append(RiskSignal(
            code="MULTIPLE_INVOICES_SAME_PO",
            severity=Severity.MEDIUM,
            message=(f"Vendor has already submitted invoice "
                     f"{dup.get('invoice_number', '?')} against PO {po_ref}."),
            detail={
                "prior_invoice_number": dup.get("invoice_number"),
                "prior_total_amount": _to_number(dup.get("total_amount")),
                "po_reference": po_ref,
            },
        ))

    # Roll up
    if any(s.severity == Severity.CRITICAL for s in signals):
        verdict = Verdict.BLOCK
    elif signals:
        verdict = Verdict.HOLD
    else:
        verdict = Verdict.APPROVE

    if exact_dupes:
        summary = f"{len(exact_dupes)} exact duplicate(s) found → block."
    elif soft_dupes:
        summary = f"{len(soft_dupes)} prior invoice(s) for same PO → review."
    else:
        summary = "No prior submissions match this invoice."

    report = AgentReport(
        agent=AGENT_NAME,
        verdict=verdict,
        signals=signals,
        summary=summary,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
    )
    log.info("👯  Duplicate Detector: verdict=%s signals=%d  (%s)",
             verdict.value, len(signals), summary)
    return {"reports": [report.to_dict()]}


def _to_number(v) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None
