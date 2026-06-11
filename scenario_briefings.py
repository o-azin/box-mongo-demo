"""
scenario_briefings.py
─────────────────────
Per-scenario narrative metadata for the AP Control Tower demo.

For each canned invoice (`scenario_id` ∈ S1..S5) we describe:
  - the story an AP analyst is walking into
  - the red flags that were planted in the data
  - which documents are on file (INV/PO/RCP availability)
  - the expected verdict + agent that should catch each red flag

The UI uses this to render a "what to watch for" panel *before* the user
hits Run, and a "did the agents catch it?" comparison *after* the run.

Truth source: invoices / purchase_orders / receipts collections seeded by
`seed_3way_scenarios.py`.
"""

from __future__ import annotations

# Keys must mirror the verdict literals returned by agents/graph.py
EXPECTED_APPROVE = "approve"
EXPECTED_HOLD = "hold_for_review"
EXPECTED_BLOCK = "block"


# Each red flag points at the agent that *should* fire it. After a run we
# match these against `final["reports"][i]["signals"][j]["code"]` (substring
# match) so the comparison panel doesn't break if signal codes get renamed.
SCENARIO_BRIEFINGS: dict[str, dict] = {
    "S1": {
        "title": "Clean three-way match",
        "tagline": "Routine office-supplies invoice — control case.",
        "story": (
            "Acme Office Supplies bills for 50 ergonomic chairs + 20 standing "
            "desks. Everything ties out cleanly: invoice total equals the PO, "
            "and the receipt confirms full delivery."
        ),
        "documents": {"invoice": True, "po": True, "receipt": True},
        "red_flags": [],  # baseline — nothing should fire
        "expected_verdict": EXPECTED_APPROVE,
        "why": (
            "Demonstrates the agents don't generate false positives on a "
            "perfectly legitimate invoice."
        ),
    },
    "S2": {
        "title": "Phantom line item",
        "tagline": "Vendor added a charge that was never authorized.",
        "story": (
            "Stellar Logistics invoices $9,700 for a May freight haul. The PO "
            "authorized only the $8,500 haul — the invoice tacks on a "
            "$1,200 'fuel surcharge consolidation fee' that does not appear "
            "on either the PO or the receipt."
        ),
        "documents": {"invoice": True, "po": True, "receipt": True},
        "red_flags": [
            {
                "agent": "three_way_match",
                "label": "Extra line on invoice not on PO",
                "match": ["extra", "orphan", "line", "missing"],
            },
            {
                "agent": "three_way_match",
                "label": "Invoice total exceeds PO total by $1,200",
                "match": ["total", "amount", "exceeds"],
            },
        ],
        "expected_verdict": EXPECTED_HOLD,
        "why": (
            "The discrepancy is meaningful (~14% over PO) but bounded; the "
            "supervisor routes it to a human rather than auto-blocking."
        ),
    },
    "S3": {
        "title": "Duplicate invoice (paraphrased)",
        "tagline": "Same fee submitted twice — second one paraphrased to "
                   "evade keyword matching.",
        "story": (
            "Globex Consulting submits INV-1003 for $12,000 ('March advisory "
            "retainer'). A day later they submit INV-1003-B for the same "
            "$12,000 against the same PO, but rephrased as 'Advisory "
            "services – March'. Same vendor, same amount, same period."
        ),
        "documents": {"invoice": True, "po": True, "receipt": True},
        "red_flags": [
            {
                "agent": "duplicate_detector",
                "label": "Near-duplicate invoice (same vendor + amount + "
                         "period, paraphrased description)",
                "match": ["dup", "near", "similar"],
            },
        ],
        "expected_verdict": EXPECTED_BLOCK,
        "why": (
            "Duplicate-payment fraud is high-severity and unambiguous — the "
            "supervisor should block both submissions pending vendor "
            "clarification."
        ),
    },
    "S4": {
        "title": "Vendor impersonation",
        "tagline": "Look-alike vendor name + orphan invoice (no PO, no "
                   "receipt).",
        "story": (
            "Invoice arrives from 'Acme Office Supply' (singular) for "
            "$25,000 of premium chairs. Your real vendor is 'Acme Office "
            "**Supplies**' (plural). There is no matching PO and no goods "
            "receipt — this invoice exists in isolation."
        ),
        "documents": {"invoice": True, "po": False, "receipt": False},
        "red_flags": [
            {
                "agent": "vendor_reputation",
                "label": "Vendor name is a near-match for an existing vendor "
                         "(Atlas Vector Search)",
                "match": ["lookalike", "look-alike", "similar", "impersonat"],
            },
            {
                "agent": "three_way_match",
                "label": "Orphan invoice — no PO or receipt on file",
                "match": ["orphan", "missing po", "no po", "missing receipt"],
            },
        ],
        "expected_verdict": EXPECTED_BLOCK,
        "why": (
            "Classic vendor-impersonation pattern. The combination of a "
            "look-alike name plus the absence of supporting documents is "
            "the textbook block signal."
        ),
    },
    "S5": {
        "title": "Price + quantity drift",
        "tagline": "Real vendor, real PO — but overcharging and over-billing.",
        "story": (
            "Acme Office Supplies invoices 50 ergonomic chairs at $210 each "
            "($10,500). The PO authorized the same 50 chairs at $180 each "
            "($9,000) — a 16.7% unit-price hike. The receipt shows only 48 "
            "chairs were actually delivered, so the invoice also "
            "over-bills by 2 units."
        ),
        "documents": {"invoice": True, "po": True, "receipt": True},
        "red_flags": [
            {
                "agent": "price_anomaly",
                "label": "Unit price 16.7% higher than PO",
                "match": ["price", "unit", "drift", "anomal"],
            },
            {
                "agent": "price_anomaly",
                "label": "Invoiced quantity (50) exceeds receipt (48)",
                "match": ["qty", "quantity", "delivered", "receipt"],
            },
            {
                "agent": "three_way_match",
                "label": "Invoice total exceeds PO total",
                "match": ["total", "amount", "exceeds"],
            },
        ],
        "expected_verdict": EXPECTED_BLOCK,
        "why": (
            "Two independent specialists flag overlapping issues — high "
            "confidence the supervisor blocks rather than holds."
        ),
    },
}


def get_briefing(scenario_id: str | None) -> dict | None:
    if not scenario_id:
        return None
    return SCENARIO_BRIEFINGS.get(scenario_id)
