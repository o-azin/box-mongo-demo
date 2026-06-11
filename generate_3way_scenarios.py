"""
generate_3way_scenarios.py
──────────────────────────
Generates two PDF decks for the AP Control Tower fraud-detection demo.

1. sample_3way_scenarios/  — S1..S5 matched triplets of Purchase Order →
   Receipt → Invoice (clean control + four planted-anomaly cases). These
   are seeded into MongoDB by seed_3way_scenarios.py and populate the
   ▶ Run scenario picker.

2. sample_livefire/        — S6..S15 invoice-only PDFs. NOT seeded.
   Drag-and-drop these through the AP Control Tower "Live-fire" panel
   during a demo to exercise the agents against fresh, never-seen docs.

Each PDF is laid out so Box AI's Enhanced Extract Agent can pull the key
fields, and so the 3-Way Match Agent can do line-item-level reconciliation
across the three document types.

Usage:
  pip install fpdf2
  python generate_3way_scenarios.py
"""

import os
from fpdf import FPDF

# ── Vendor cast (reused across scenarios) ────────────────────────────────────
ACME = {
    "name": "Acme Office Supplies",
    "address": "1820 Industrial Pkwy, Oakland, CA 94607",
    "bank": "First National Bank · ACH ****4421",
}
ACME_IMPOSTOR = {
    "name": "Acme Office Supply",            # singular — the planted typo-squat
    "address": "1820 Industrial Pkwy, Oakland, CA 94607",
    "bank": "Coastal Trust Bank · ACH ****9087",
}
STELLAR = {
    "name": "Stellar Logistics Co.",
    "address": "2050 Harbor Road, Seattle, WA 98101",
    "bank": "Pacific Commerce Bank · ACH ****3110",
}
GLOBEX = {
    "name": "Globex Consulting LLC",
    "address": "45 King William Street, London EC4R 9AN, UK",
    "bank": "Barclays · IBAN ****8842",
}
GLOBEX_IMPOSTOR = {
    "name": "Globex Consultng LLC",                # dropped 'i' — typo-squat
    "address": "45 King William Street, London EC4R 9AN, UK",
    "bank": "Cayman Trust Bank · IBAN ****6611",   # redirected payment
}
NORTHWIND = {
    "name": "Northwind Office Equipment",
    "address": "780 Cascade Ave, Portland, OR 97214",
    "bank": "Pacific NW Credit Union · ACH ****5520",
}
QUICKSHIP = {
    "name": "Quickship Couriers",                  # new, unknown vendor
    "address": "94 Industrial Park Rd, Newark, NJ 07105",
    "bank": "Liberty Holdings LLC · ACH ****0099",
}

BILL_TO = (
    "MongoDB Inc.\n"
    "1633 Broadway, 38th Floor\n"
    "New York, NY 10019"
)

# ── Scenario triplets ────────────────────────────────────────────────────────
# Each scenario carries explicit PO, Receipt, and one or more Invoice payloads
# plus a `notes` block used by the seed script to populate the fraud_audit
# collection with the "ground truth" the demo can score agents against.
SCENARIOS = [
    {
        "id": "S1",
        "label": "Clean — happy path",
        "vendor": ACME,
        "po": {
            "number": "PO-1001", "date": "2025-04-02",
            "items": [
                ("Ergonomic Task Chair", 50, 180.00),
                ("Adjustable Standing Desk", 20, 420.00),
            ],
        },
        "receipt": {
            "number": "RCP-1001", "date": "2025-04-12",
            "received_by": "M. Chen · Warehouse 2",
            "items": [
                ("Ergonomic Task Chair", 50, 180.00),
                ("Adjustable Standing Desk", 20, 420.00),
            ],
        },
        "invoices": [{
            "number": "INV-1001", "date": "2025-04-15", "due": "2025-05-15",
            "terms": "Net 30",
            "items": [
                ("Ergonomic Task Chair", 50, 180.00),
                ("Adjustable Standing Desk", 20, 420.00),
            ],
        }],
        "expected_verdict": "approve",
        "notes": "All three documents match exactly. Control case.",
    },
    {
        "id": "S2",
        "label": "Phantom Line Item",
        "vendor": STELLAR,
        "po": {
            "number": "PO-1002", "date": "2025-05-01",
            "items": [("May freight haul (10 routes)", 1, 8500.00)],
        },
        "receipt": {
            "number": "RCP-1002", "date": "2025-05-31",
            "received_by": "D. Alvarez · Logistics Ops",
            "items": [("May freight haul (10 routes)", 1, 8500.00)],
        },
        "invoices": [{
            "number": "INV-1002", "date": "2025-06-03", "due": "2025-07-03",
            "terms": "Net 30",
            "items": [
                ("May freight haul (10 routes)", 1, 8500.00),
                ("Fuel surcharge consolidation fee", 1, 1200.00),   # phantom
            ],
        }],
        "expected_verdict": "hold",
        "notes": ("Invoice introduces a $1,200 'Fuel surcharge consolidation fee' "
                  "that was never on the PO and never received."),
    },
    {
        "id": "S3",
        "label": "Duplicate Invoice",
        "vendor": GLOBEX,
        "po": {
            "number": "PO-1003", "date": "2025-03-01",
            "items": [("March advisory retainer", 1, 12000.00)],
        },
        "receipt": {
            "number": "RCP-1003", "date": "2025-03-31",
            "received_by": "S. Whitaker · Finance Partner",
            "items": [("March advisory retainer", 1, 12000.00)],
        },
        "invoices": [
            {   # paid in April
                "number": "INV-1003", "date": "2025-03-28", "due": "2025-04-27",
                "terms": "Net 30",
                "items": [("March advisory retainer", 1, 12000.00)],
            },
            {   # resubmitted May with a different invoice number
                "number": "INV-1003-B", "date": "2025-05-15", "due": "2025-06-14",
                "terms": "Net 30",
                "items": [("Advisory services — March", 1, 12000.00)],
            },
        ],
        "expected_verdict": "block",
        "notes": ("Same vendor, same service period, same amount, new invoice "
                  "number. Re-submitted 6 weeks after original was paid."),
    },
    {
        "id": "S4",
        "label": "Vendor Impersonation",
        "vendor": ACME_IMPOSTOR,
        "po": None,
        "receipt": None,
        "invoices": [{
            "number": "INV-1004", "date": "2025-06-10", "due": "2025-06-17",
            "terms": "Net 7",
            "items": [("Premium Ergonomic Chair", 100, 250.00)],
        }],
        "expected_verdict": "block",
        "notes": ("Vendor name 'Acme Office Supply' is a one-character variation "
                  "of the trusted 'Acme Office Supplies'. New ACH account, no PO, "
                  "no receipt, accelerated Net 7 terms."),
    },
    {
        "id": "S5",
        "label": "Price Creep + Quantity Mismatch",
        "vendor": ACME,
        "po": {
            "number": "PO-1005", "date": "2025-06-01",
            "items": [("Ergonomic Task Chair", 50, 180.00)],
        },
        "receipt": {
            "number": "RCP-1005", "date": "2025-06-14",
            "received_by": "M. Chen · Warehouse 2",
            "items": [("Ergonomic Task Chair", 48, 180.00)],   # 2 short
        },
        "invoices": [{
            "number": "INV-1005", "date": "2025-06-18", "due": "2025-07-18",
            "terms": "Net 30",
            "items": [("Ergonomic Task Chair", 50, 210.00)],   # price creep
        }],
        "expected_verdict": "hold",
        "notes": ("Unit price moved $180 → $210 (+16.7%) without a PO change "
                  "order, and invoiced quantity (50) exceeds received (48)."),
    },
]


# ── Live-fire test deck ──────────────────────────────────────────────────────
# These scenarios are NOT seeded into Mongo. They render as standalone invoice
# PDFs into sample_livefire/ so the operator can drag-and-drop them through
# the AP Control Tower's "Live-fire" panel to exercise the agents against
# fresh, never-seen documents during a live demo.
LIVEFIRE_SCENARIOS = [
    {
        "id": "S6",
        "label": "Clean — new vendor onboarding",
        "vendor": NORTHWIND,
        "po": {
            "number": "PO-1006", "date": "2025-07-05",
            "items": [
                ("Conference Room Whiteboard 6ft", 8, 320.00),
                ("Wall-mount Monitor Arm", 24, 145.00),
            ],
        },
        "receipt": {
            "number": "RCP-1006", "date": "2025-07-18",
            "received_by": "R. Patel · Facilities",
            "items": [
                ("Conference Room Whiteboard 6ft", 8, 320.00),
                ("Wall-mount Monitor Arm", 24, 145.00),
            ],
        },
        "invoices": [{
            "number": "INV-1006", "date": "2025-07-20", "due": "2025-08-19",
            "terms": "Net 30",
            "items": [
                ("Conference Room Whiteboard 6ft", 8, 320.00),
                ("Wall-mount Monitor Arm", 24, 145.00),
            ],
        }],
        "expected_verdict": "approve",
        "notes": ("Second clean control case — different vendor + line items "
                  "from S1 so 'approve' isn't a one-trick demo."),
    },
    {
        "id": "S7",
        "label": "Bank Account Redirect",
        "vendor": STELLAR,
        "po": {
            "number": "PO-1007", "date": "2025-07-01",
            "items": [("July freight haul (12 routes)", 1, 10200.00)],
        },
        "receipt": {
            "number": "RCP-1007", "date": "2025-07-31",
            "received_by": "D. Alvarez · Logistics Ops",
            "items": [("July freight haul (12 routes)", 1, 10200.00)],
        },
        "invoices": [{
            "number": "INV-1007", "date": "2025-08-02", "due": "2025-09-01",
            "terms": "Net 30",
            "items": [("July freight haul (12 routes)", 1, 10200.00)],
            # legitimate vendor name + amount, but bank details changed —
            # classic vendor-email-compromise / payment-redirect attack.
            "remit_to": "Offshore Capital Trust · ACH ****1234",
        }],
        "expected_verdict": "block",
        "notes": ("Vendor name + amount + PO all match. Only the remit-to "
                  "bank changed from 'Pacific Commerce Bank ACH ****3110' "
                  "to 'Offshore Capital Trust ACH ****1234'. Textbook "
                  "payment-redirect fraud."),
    },
    {
        "id": "S8",
        "label": "Stale / Late-Submitted Invoice",
        "vendor": GLOBEX,
        "po": {
            "number": "PO-1008", "date": "2024-11-01",
            "items": [("November advisory retainer", 1, 9500.00)],
        },
        "receipt": {
            "number": "RCP-1008", "date": "2024-11-30",
            "received_by": "S. Whitaker · Finance Partner",
            "items": [("November advisory retainer", 1, 9500.00)],
        },
        "invoices": [{
            "number": "INV-1008", "date": "2025-08-25", "due": "2025-09-24",
            "terms": "Net 30",
            "items": [("November advisory retainer", 1, 9500.00)],
        }],
        "expected_verdict": "hold",
        "notes": ("Invoice submitted 9 months after the PO + receipt. "
                  "Could be a legitimate late filing or a fishing attempt "
                  "against stale records — route to human."),
    },
    {
        "id": "S9",
        "label": "Vendor Impersonation (Globex)",
        "vendor": GLOBEX_IMPOSTOR,
        "po": None,
        "receipt": None,
        "invoices": [{
            "number": "INV-1009", "date": "2025-08-10", "due": "2025-08-17",
            "terms": "Net 7",
            "items": [("Q3 strategy engagement", 1, 18500.00)],
        }],
        "expected_verdict": "block",
        "notes": ("Vendor name 'Globex Consultng LLC' (dropped 'i') is a "
                  "one-character variant of 'Globex Consulting LLC'. New "
                  "Caymans bank, no PO, accelerated Net 7 terms."),
    },
    {
        "id": "S10",
        "label": "Quantity Inflation",
        "vendor": ACME,
        "po": {
            "number": "PO-1010", "date": "2025-08-01",
            "items": [("Ergonomic Task Chair", 50, 180.00)],
        },
        "receipt": {
            "number": "RCP-1010", "date": "2025-08-12",
            "received_by": "M. Chen · Warehouse 2",
            "items": [("Ergonomic Task Chair", 50, 180.00)],
        },
        "invoices": [{
            "number": "INV-1010", "date": "2025-08-14", "due": "2025-09-13",
            "terms": "Net 30",
            "items": [("Ergonomic Task Chair", 75, 180.00)],   # +25 vs PO+RCP
        }],
        "expected_verdict": "block",
        "notes": ("Invoice bills 75 chairs at the agreed $180; PO and "
                  "receipt both show 50. Vendor is over-billing by "
                  "$4,500 (50%) on an otherwise-legitimate order."),
    },
    {
        "id": "S11",
        "label": "Near-Duplicate (paraphrased + $99 tweak)",
        "vendor": STELLAR,
        "po": {
            "number": "PO-1011", "date": "2025-09-01",
            "items": [("September freight haul (10 routes)", 1, 8500.00)],
        },
        "receipt": {
            "number": "RCP-1011", "date": "2025-09-30",
            "received_by": "D. Alvarez · Logistics Ops",
            "items": [("September freight haul (10 routes)", 1, 8500.00)],
        },
        "invoices": [
            {   # paid in October
                "number": "INV-1011", "date": "2025-10-02", "due": "2025-11-01",
                "terms": "Net 30",
                "items": [("September freight haul (10 routes)", 1, 8500.00)],
            },
            {   # resubmitted four weeks later, paraphrased + $99 nudge
                "number": "INV-1011-B", "date": "2025-10-29", "due": "2025-11-28",
                "terms": "Net 30",
                "items": [("September haulage - 10 lane routes", 1, 8599.00)],
            },
        ],
        "expected_verdict": "block",
        "notes": ("Same vendor + service period, paraphrased description, "
                  "amount nudged $99 to defeat exact-string dedup. Should "
                  "be caught by the Duplicate Detective via embeddings."),
    },
    {
        "id": "S12",
        "label": "Extreme Price Doubling",
        "vendor": ACME,
        "po": {
            "number": "PO-1012", "date": "2025-09-05",
            "items": [("Adjustable Standing Desk", 30, 420.00)],
        },
        "receipt": {
            "number": "RCP-1012", "date": "2025-09-18",
            "received_by": "M. Chen · Warehouse 2",
            "items": [("Adjustable Standing Desk", 30, 420.00)],
        },
        "invoices": [{
            "number": "INV-1012", "date": "2025-09-22", "due": "2025-10-22",
            "terms": "Net 30",
            "items": [("Adjustable Standing Desk", 30, 840.00)],   # +100%
        }],
        "expected_verdict": "block",
        "notes": ("Unit price doubled $420 → $840 (+100%) on an otherwise "
                  "matching PO/receipt. Extreme price anomaly should block "
                  "outright, not just hold."),
    },
    {
        "id": "S13",
        "label": "Currency Mismatch",
        "vendor": GLOBEX,
        "po": {
            "number": "PO-1013", "date": "2025-09-10",
            "items": [("Q3 operational review", 1, 14000.00)],
        },
        "receipt": {
            "number": "RCP-1013", "date": "2025-09-28",
            "received_by": "S. Whitaker · Finance Partner",
            "items": [("Q3 operational review", 1, 14000.00)],
        },
        "invoices": [{
            "number": "INV-1013", "date": "2025-10-01", "due": "2025-10-31",
            "terms": "Net 30",
            "items": [("Q3 operational review", 1, 14000.00)],
            "currency": "EUR",   # PO is USD — same number, different currency
        }],
        "expected_verdict": "hold",
        "notes": ("Invoice billed as EUR 14,000 against a USD 14,000 PO. "
                  "At current rates that's ~$15,200 — a ~9% overcharge "
                  "via currency switch."),
    },
    {
        "id": "S14",
        "label": "New Vendor · Round-Number · Accelerated Terms",
        "vendor": QUICKSHIP,
        "po": None,
        "receipt": None,
        "invoices": [{
            "number": "INV-1014", "date": "2025-10-05", "due": "2025-10-12",
            "terms": "Net 7",
            # Single round line item, sitting just under common $5k auto-approval
            "items": [("Emergency same-day courier services", 1, 4999.00)],
        }],
        "expected_verdict": "hold",
        "notes": ("Unknown vendor, no PO, suspiciously round $4,999 amount "
                  "($1 under a common $5k approval threshold), Net 7 terms. "
                  "Each signal individually is mild; combined they warrant "
                  "human review."),
    },
    {
        "id": "S15",
        "label": "Unit-of-Measure Swap",
        "vendor": ACME,
        "po": {
            "number": "PO-1015", "date": "2025-10-08",
            "items": [("Ergonomic Task Chair (each)", 50, 180.00)],
        },
        "receipt": {
            "number": "RCP-1015", "date": "2025-10-20",
            "received_by": "M. Chen · Warehouse 2",
            "items": [("Ergonomic Task Chair (each)", 50, 180.00)],
        },
        "invoices": [{
            "number": "INV-1015", "date": "2025-10-23", "due": "2025-11-22",
            "terms": "Net 30",
            # Same '50' count and same per-line price, but the UOM silently
            # flipped from 'each' to 'case of 10' — vendor would ship 500 chairs.
            "items": [("Ergonomic Task Chair (case of 10)", 50, 180.00)],
        }],
        "expected_verdict": "hold",
        "notes": ("Quantity '50' and unit price '$180' match the PO exactly, "
                  "but the unit-of-measure silently flipped from 'each' to "
                  "'case of 10'. Same totals, 10x physical quantity."),
    },
]


# ── Shared rendering helpers ─────────────────────────────────────────────────

# Helvetica is latin-1 only, so we replace the handful of typographic Unicode
# glyphs we use in scenario labels with ASCII fallbacks before drawing.
_ASCII_FALLBACKS = {"\u2014": "-", "\u2013": "-", "\u00b7": "|", "\u2022": "*"}


def _ascii(text: str) -> str:
    for src, dst in _ASCII_FALLBACKS.items():
        text = text.replace(src, dst)
    return text


def _cell(pdf: FPDF, w, h, txt="", **kwargs) -> None:
    pdf.cell(w, h, _ascii(str(txt)), **kwargs)


def _header(pdf: FPDF, title: str, accent_rgb: tuple[int, int, int]) -> None:
    pdf.set_fill_color(*accent_rgb)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 20)
    _cell(pdf, 0, 14, f"  {title}", ln=True, fill=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)


def _vendor_block(pdf: FPDF, vendor: dict) -> None:
    pdf.set_font("Helvetica", "B", 12)
    _cell(pdf, 0, 6, vendor["name"], ln=True)
    pdf.set_font("Helvetica", "", 10)
    _cell(pdf, 0, 5, vendor["address"], ln=True)
    pdf.ln(4)


def _meta_row(pdf: FPDF, left: str, right: str) -> None:
    pdf.set_font("Helvetica", "", 10)
    _cell(pdf, 95, 5, left, ln=False)
    _cell(pdf, 0, 5, right, ln=True)


def _bill_to(pdf: FPDF) -> None:
    pdf.set_font("Helvetica", "B", 10)
    _cell(pdf, 0, 5, "Bill To:", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for line in BILL_TO.split("\n"):
        _cell(pdf, 0, 5, line, ln=True)
    pdf.ln(4)


def _items_table(pdf: FPDF, items: list[tuple[str, float, float]],
                 qty_label: str = "Qty", show_price: bool = True) -> float:
    pdf.set_fill_color(51, 51, 51)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 10)
    _cell(pdf, 95, 7, "Description", border=1, fill=True)
    _cell(pdf, 25, 7, qty_label, border=1, align="C", fill=True)
    if show_price:
        _cell(pdf, 35, 7, "Unit Price", border=1, align="R", fill=True)
        _cell(pdf, 35, 7, "Amount", border=1, align="R", fill=True, ln=True)
    else:
        _cell(pdf, 70, 7, "Notes", border=1, align="C", fill=True, ln=True)

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 10)
    subtotal = 0.0
    for desc, qty, price in items:
        amount = qty * price
        subtotal += amount
        _cell(pdf, 95, 7, desc, border=1)
        _cell(pdf, 25, 7, str(qty), border=1, align="C")
        if show_price:
            _cell(pdf, 35, 7, f"{price:,.2f}", border=1, align="R")
            _cell(pdf, 35, 7, f"{amount:,.2f}", border=1, align="R", ln=True)
        else:
            _cell(pdf, 70, 7, "Received in full", border=1, align="C", ln=True)
    return subtotal


def _totals(pdf: FPDF, subtotal: float, currency: str = "USD") -> None:
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    _cell(pdf, 155, 8, "TOTAL:", align="R")
    _cell(pdf, 35, 8, f"{currency} {subtotal:,.2f}", align="R", ln=True)


# ── Document renderers ───────────────────────────────────────────────────────

def render_purchase_order(scn: dict, out_dir: str) -> str:
    po = scn["po"]
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    _header(pdf, f"PURCHASE ORDER  ·  {po['number']}", (0, 97, 213))   # Box blue
    _vendor_block(pdf, scn["vendor"])
    _meta_row(pdf, f"PO #: {po['number']}", f"PO Date: {po['date']}")
    pdf.ln(2)
    _bill_to(pdf)
    subtotal = _items_table(pdf, po["items"])
    _totals(pdf, subtotal)

    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(90, 90, 90)
    _cell(pdf, 0, 5, "Authorized by AP Procurement | purchase commitment only.",
          ln=True)

    path = os.path.join(out_dir, f"{scn['id']}_{po['number']}_PO.pdf")
    pdf.output(path)
    return path


def render_receipt(scn: dict, out_dir: str) -> str:
    rcp = scn["receipt"]
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    _header(pdf, f"GOODS RECEIPT  ·  {rcp['number']}", (0, 104, 74))   # MongoDB green
    _vendor_block(pdf, scn["vendor"])
    _meta_row(pdf, f"Receipt #: {rcp['number']}", f"Received: {rcp['date']}")
    _meta_row(pdf, f"Linked PO: {scn['po']['number']}",
              f"Received By: {rcp['received_by']}")
    pdf.ln(2)
    _bill_to(pdf)
    _items_table(pdf, rcp["items"], qty_label="Qty Received", show_price=False)

    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(90, 90, 90)
    _cell(pdf, 0, 5, "Warehouse-signed goods receipt | no monetary obligation.",
          ln=True)

    path = os.path.join(out_dir, f"{scn['id']}_{rcp['number']}_RCP.pdf")
    pdf.output(path)
    return path


def render_invoice(scn: dict, inv: dict, out_dir: str) -> str:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    _header(pdf, f"INVOICE  ·  {inv['number']}", (217, 119, 6))        # Claude orange
    _vendor_block(pdf, scn["vendor"])

    po_ref = scn["po"]["number"] if scn.get("po") else "—"
    remit_to = inv.get("remit_to") or scn["vendor"]["bank"]
    currency = inv.get("currency", "USD")
    _meta_row(pdf, f"Invoice #: {inv['number']}", f"Date: {inv['date']}")
    _meta_row(pdf, f"PO Reference: {po_ref}", f"Due: {inv['due']}")
    _meta_row(pdf, f"Terms: {inv['terms']}", f"Remit to: {remit_to}")
    if currency != "USD":
        _meta_row(pdf, f"Currency: {currency}", "")
    pdf.ln(2)
    _bill_to(pdf)
    subtotal = _items_table(pdf, inv["items"])
    _totals(pdf, subtotal, currency=currency)

    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(90, 90, 90)
    _cell(pdf, 0, 5, "Please remit payment to the account listed above.",
          ln=True)

    path = os.path.join(out_dir, f"{scn['id']}_{inv['number']}_INV.pdf")
    pdf.output(path)
    return path


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    base = os.path.dirname(__file__)
    out = os.path.join(base, "sample_3way_scenarios")
    livefire_out = os.path.join(base, "sample_livefire")
    os.makedirs(out, exist_ok=True)
    os.makedirs(livefire_out, exist_ok=True)
    print("Generating 3-Way Match scenario PDFs...\n")

    total = 0
    for scn in SCENARIOS:
        print(f"▶ {scn['id']} — {scn['label']} ({scn['vendor']['name']})")
        if scn.get("po"):
            print(f"   ✅  {render_purchase_order(scn, out)}")
            total += 1
        if scn.get("receipt"):
            print(f"   ✅  {render_receipt(scn, out)}")
            total += 1
        for inv in scn["invoices"]:
            print(f"   ✅  {render_invoice(scn, inv, out)}")
            total += 1
        print(f"   ℹ️   expected verdict: {scn['expected_verdict']}  —  {scn['notes']}\n")

    print(f"📂  Done — wrote {total} PDFs to {out}/")
    print("    Upload them to the Box folder to feed the AP Control Tower demo.\n")

    print("Generating Live-fire scenario PDFs (bundles, not seeded)...\n")
    lf_total = 0
    for scn in LIVEFIRE_SCENARIOS:
        print(f"▶ {scn['id']} — {scn['label']} ({scn['vendor']['name']})")
        if scn.get("po"):
            print(f"   ✅  {render_purchase_order(scn, livefire_out)}")
            lf_total += 1
        if scn.get("receipt"):
            print(f"   ✅  {render_receipt(scn, livefire_out)}")
            lf_total += 1
        for inv in scn["invoices"]:
            print(f"   ✅  {render_invoice(scn, inv, livefire_out)}")
            lf_total += 1
        print(f"   ℹ️   expected verdict: {scn['expected_verdict']}  —  {scn['notes']}\n")

    print(f"📂  Done — wrote {lf_total} live-fire PDFs to {livefire_out}/")
    print("    Drag the full bundle (PO + Receipt + Invoice) for any scenario")
    print("    into the AP Control Tower 'Live-fire' panel for an end-to-end run.")

