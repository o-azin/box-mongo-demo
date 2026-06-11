"""
agents.price_anomaly
────────────────────
Numerical anomaly detection on aligned invoice/PO/receipt line items:
  • PRICE_CREEP   — unit price on the invoice exceeds PO price beyond tolerance
  • QTY_MISMATCH  — quantity invoiced ≠ quantity ordered on the PO
  • OVERBILLING   — quantity invoiced > quantity actually received on the receipt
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
    line_similarity,
)

log = logging.getLogger(__name__)

AGENT_NAME = "price_anomaly"

# Tolerance for price drift before we flag (5%).
PRICE_TOLERANCE = 0.05


def price_anomaly_node(state: APState) -> dict:
    started = time.perf_counter()
    invoice = state.get("invoice") or {}
    po = state.get("purchase_order")
    receipts = state.get("receipts") or []
    signals: list[RiskSignal] = []

    if not po:
        # Nothing numeric to compare against — the 3-way agent owns the structural verdict.
        return _emit(started, Verdict.APPROVE, signals,
                    "No PO to compare numerically — skipped.")

    alignments = align_invoice_lines(invoice, po)
    receipt_lines = _flatten_receipt_lines(receipts)

    for align in alignments:
        if align["po_idx"] is None:
            continue  # phantom — owned by 3-way agent
        inv_line = align["inv"]
        po_line = align["po"]
        desc = inv_line.get("description", "?")

        inv_qty = _num(inv_line.get("quantity"))
        po_qty = _num(po_line.get("quantity"))
        inv_price = _num(inv_line.get("unit_price"))
        po_price = _num(po_line.get("unit_price"))

        # Price creep — unit price walked up vs the PO
        if inv_price is not None and po_price not in (None, 0):
            drift = (inv_price - po_price) / po_price
            if abs(drift) > PRICE_TOLERANCE:
                sev = Severity.HIGH if abs(drift) > 0.10 else Severity.MEDIUM
                direction = "above" if drift > 0 else "below"
                signals.append(RiskSignal(
                    code="PRICE_CREEP",
                    severity=sev,
                    message=(f"'{desc}': unit price ${inv_price:.2f} is "
                             f"{abs(drift)*100:.1f}% {direction} PO price ${po_price:.2f}."),
                    detail={"description": desc, "invoice_unit_price": inv_price,
                            "po_unit_price": po_price, "drift_pct": round(drift * 100, 2)},
                ))

        # Quantity mismatch vs PO
        if inv_qty is not None and po_qty is not None and inv_qty != po_qty:
            sev = Severity.HIGH if inv_qty > po_qty else Severity.MEDIUM
            signals.append(RiskSignal(
                code="QTY_VS_PO_MISMATCH",
                severity=sev,
                message=(f"'{desc}': invoiced quantity {inv_qty} ≠ PO quantity {po_qty}."),
                detail={"description": desc, "invoice_qty": inv_qty, "po_qty": po_qty},
            ))

        # Over-billing vs receipt
        rcpt_qty = _best_receipt_qty(desc, receipt_lines)
        if inv_qty is not None and rcpt_qty is not None and inv_qty > rcpt_qty:
            signals.append(RiskSignal(
                code="OVERBILLING_VS_RECEIPT",
                severity=Severity.CRITICAL,
                message=(f"'{desc}': invoiced quantity {inv_qty} exceeds quantity "
                         f"actually received ({rcpt_qty})."),
                detail={"description": desc, "invoice_qty": inv_qty,
                        "received_qty": rcpt_qty},
            ))

    # Verdict roll-up
    if any(s.severity == Severity.CRITICAL for s in signals):
        verdict = Verdict.BLOCK
    elif any(s.severity == Severity.HIGH for s in signals):
        verdict = Verdict.HOLD
    elif signals:
        verdict = Verdict.HOLD
    else:
        verdict = Verdict.APPROVE

    summary = _summarize(signals)
    return _emit(started, verdict, signals, summary)


def _flatten_receipt_lines(receipts: list[dict]) -> list[dict]:
    out = []
    for r in receipts:
        out.extend(r.get("line_items") or [])
    return out


def _best_receipt_qty(description: str, receipt_lines: list[dict]) -> float | None:
    best, best_score = None, 0.0
    for rl in receipt_lines:
        score = line_similarity(description, rl.get("description", ""))
        if score > best_score:
            best, best_score = rl, score
    if best is None or best_score < 0.4:
        return None
    return _num(best.get("quantity"))


def _summarize(signals: list[RiskSignal]) -> str:
    if not signals:
        return "Quantities and prices match within tolerance."
    counts: dict[str, int] = {}
    for s in signals:
        counts[s.code] = counts.get(s.code, 0) + 1
    parts = [f"{n}× {code.replace('_', ' ').lower()}" for code, n in counts.items()]
    return "; ".join(parts) + "."


def _num(v) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _emit(started: float, verdict: Verdict, signals: list[RiskSignal], summary: str) -> dict:
    report = AgentReport(
        agent=AGENT_NAME,
        verdict=verdict,
        signals=signals,
        summary=summary,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
    )
    log.info("💸  Price/Qty Anomaly: verdict=%s signals=%d  (%s)",
             verdict.value, len(signals), summary)
    return {"reports": [report.to_dict()]}
