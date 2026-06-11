"""
agents.intake
─────────────
First node of the LangGraph DAG: loads the invoice from MongoDB along with
its linked Purchase Order, Goods Receipts, and best-effort vendor match.
The specialist agents downstream operate purely on this hydrated state.
"""

from __future__ import annotations

import logging

from mongo_client import (
    find_invoice,
    find_purchase_order,
    find_receipts_for_po,
    find_vendor,
)

from .base import APState

log = logging.getLogger(__name__)


def intake_node(state: APState) -> dict:
    """Hydrate the state with invoice + PO + receipts + vendor match."""
    box_file_id = state.get("invoice_box_file_id")
    if not box_file_id:
        return {"error": "invoice_box_file_id missing from state"}

    invoice = find_invoice(box_file_id)
    if not invoice:
        return {"error": f"Invoice not found in MongoDB for box_file_id={box_file_id}"}

    po_ref = (invoice.get("po_reference") or "").strip()
    po = find_purchase_order(po_ref) if po_ref else None
    receipts = find_receipts_for_po(po_ref) if po_ref else []
    vendor_match = find_vendor(invoice.get("vendor_name") or "")

    log.info("📥  Intake: invoice=%s po_ref=%r po=%s receipts=%d vendor_match=%s",
             invoice.get("invoice_number"), po_ref,
             "HIT" if po else "MISS", len(receipts),
             (vendor_match or {}).get("match_strategy", "miss"))

    return {
        "invoice": invoice,
        "purchase_order": po,
        "receipts": receipts,
        "vendor_match": vendor_match,
        "reports": [],
    }
