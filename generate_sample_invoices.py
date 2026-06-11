"""
generate_sample_invoices.py
───────────────────────────
Generates a set of sample invoice PDFs in the sample_invoices/ folder
spanning multiple industries, currencies and invoice structures.
Upload these to your Box "Invoices" folder to test the pipeline.

Usage:
  pip install fpdf2
  python generate_sample_invoices.py
"""

import os
from fpdf import FPDF

INVOICES = [
    {
        "file": "acme_corp_invoice.pdf",
        "vendor_name": "Acme Corporation",
        "vendor_address": "123 Innovation Blvd, San Francisco, CA 94105",
        "invoice_number": "INV-2025-0042",
        "invoice_date": "2025-03-15",
        "due_date": "2025-04-14",
        "bill_to": "MongoDB Inc.\n1633 Broadway, 38th Floor\nNew York, NY 10019",
        "items": [
            ("Cloud Infrastructure Consulting", 40, 150.00),
            ("Database Migration Services", 20, 200.00),
            ("Security Audit", 1, 2500.00),
        ],
        "tax_rate": 0.08875,
        "currency": "USD",
        "payment_terms": "Net 30",
    },
    {
        "file": "globex_invoice.pdf",
        "vendor_name": "Globex International Ltd.",
        "vendor_address": "45 King William Street, London EC4R 9AN, UK",
        "invoice_number": "GX-78431",
        "invoice_date": "2025-03-20",
        "due_date": "2025-04-19",
        "bill_to": "MongoDB Ltd.\n3rd Floor, 1 Sheldon Square\nLondon W2 6TT, UK",
        "items": [
            ("Annual SaaS License - Enterprise Tier", 1, 18000.00),
            ("Premium Support Package", 1, 3600.00),
            ("Data Export Module", 1, 1200.00),
        ],
        "tax_rate": 0.20,
        "currency": "GBP",
        "payment_terms": "Net 30",
    },
    {
        "file": "designstudio_invoice.pdf",
        "vendor_name": "DesignStudio Creative Agency",
        "vendor_address": "800 Wilshire Blvd, Suite 200, Los Angeles, CA 90017",
        "invoice_number": "DS-2025-117",
        "invoice_date": "2025-04-01",
        "due_date": "2025-04-15",
        "bill_to": "MongoDB Inc.\n1633 Broadway, 38th Floor\nNew York, NY 10019",
        "items": [
            ("Brand Guidelines Refresh", 1, 8500.00),
            ("Conference Booth Design", 1, 4200.00),
            ("Social Media Asset Pack (50 assets)", 1, 3000.00),
        ],
        "tax_rate": 0.0925,
        "currency": "USD",
        "payment_terms": "Due on Receipt",
    },
    {
        "file": "acme_corp_invoice_2.pdf",
        "vendor_name": "Acme Corporation",
        "vendor_address": "123 Innovation Blvd, San Francisco, CA 94105",
        "invoice_number": "INV-2025-0057",
        "invoice_date": "2025-04-10",
        "due_date": "2025-05-10",
        "bill_to": "MongoDB Inc.\n1633 Broadway, 38th Floor\nNew York, NY 10019",
        "items": [
            ("Cloud Infrastructure Consulting", 60, 150.00),
            ("Performance Tuning Workshop", 2, 3500.00),
        ],
        "tax_rate": 0.08875,
        "currency": "USD",
        "payment_terms": "Net 30",
    },
    {
        "file": "northwind_logistics_invoice.pdf",
        "vendor_name": "Northwind Logistics LLC",
        "vendor_address": "2050 Harbor Road, Seattle, WA 98101",
        "invoice_number": "NW-2025-3318",
        "invoice_date": "2025-04-12",
        "due_date": "2025-05-27",
        "bill_to": "MongoDB Inc.\n1633 Broadway, 38th Floor\nNew York, NY 10019",
        "items": [
            ("Freight - SEA to JFK (3 pallets)", 3, 1450.00),
            ("Customs Brokerage Fee", 1, 425.00),
            ("Last-Mile Delivery & Insurance", 3, 180.00),
            ("Fuel Surcharge", 1, 312.50),
        ],
        "tax_rate": 0.10,
        "currency": "USD",
        "payment_terms": "Net 45",
    },
    {
        "file": "pinnacle_legal_invoice.pdf",
        "vendor_name": "Pinnacle Legal Partners LLP",
        "vendor_address": "70 Gracechurch Street, London EC3V 0HR, UK",
        "invoice_number": "PLP-2025-00214",
        "invoice_date": "2025-04-18",
        "due_date": "2025-05-18",
        "bill_to": "MongoDB Ltd.\n3rd Floor, 1 Sheldon Square\nLondon W2 6TT, UK",
        "items": [
            ("Senior Counsel - Contract Review", 18, 525.00),
            ("Associate - Due Diligence Support", 32, 285.00),
            ("Filing & Disbursement Fees", 1, 1240.00),
        ],
        "tax_rate": 0.20,
        "currency": "GBP",
        "payment_terms": "Net 30",
    },
    {
        "file": "cloudpeak_hosting_invoice.pdf",
        "vendor_name": "CloudPeak Hosting GmbH",
        "vendor_address": "Friedrichstrasse 88, 10117 Berlin, Germany",
        "invoice_number": "CPH-2025-04-9921",
        "invoice_date": "2025-04-01",
        "due_date": "2025-04-15",
        "bill_to": "MongoDB GmbH\nMaximilianstrasse 13\n80539 Munich, Germany",
        "items": [
            ("Dedicated Bare-Metal Server (April 2025)", 1, 1850.00),
            ("Object Storage - 12 TB", 12, 22.50),
            ("Outbound Bandwidth - 4.2 TB", 4.2, 95.00),
            ("Managed Backup Service", 1, 240.00),
        ],
        "tax_rate": 0.19,
        "currency": "EUR",
        "payment_terms": "Net 14",
    },
    {
        "file": "sakura_trading_invoice.pdf",
        "vendor_name": "Sakura Trading Co.",
        "vendor_address": "2-4-1 Marunouchi, Chiyoda-ku, Tokyo 100-6390, Japan",
        "invoice_number": "ST-2025-04-077",
        "invoice_date": "2025-04-22",
        "due_date": "2025-06-06",
        "bill_to": "MongoDB Inc.\n1633 Broadway, 38th Floor\nNew York, NY 10019",
        "items": [
            ("Premium Stationery Set - 200 units", 200, 18.40),
            ("Conference Welcome Gifts", 150, 32.00),
            ("Air Freight - Tokyo to JFK", 1, 2150.00),
            ("Export Documentation Fee", 1, 320.00),
        ],
        "tax_rate": 0.00,
        "currency": "USD",
        "payment_terms": "Net 45",
    },
    {
        "file": "bloom_marketing_invoice.pdf",
        "vendor_name": "Bloom Marketing Studio",
        "vendor_address": "120 Adelaide Street West, Suite 2400, Toronto, ON M5H 1T1, Canada",
        "invoice_number": "BM-2025-Q2-014",
        "invoice_date": "2025-04-25",
        "due_date": "2025-05-25",
        "bill_to": "MongoDB Canada ULC\n199 Bay Street, Suite 4000\nToronto, ON M5L 1A9",
        "items": [
            ("Q2 Paid Search Campaign Management", 1, 6800.00),
            ("LinkedIn Sponsored Content (10 posts)", 10, 425.00),
            ("Landing Page A/B Testing & Analytics", 1, 2400.00),
            ("Quarterly Reporting Dashboard", 1, 950.00),
        ],
        "tax_rate": 0.13,
        "currency": "CAD",
        "payment_terms": "Net 30",
    },
]


def make_invoice(inv: dict, out_dir: str):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_font("Helvetica", "B", 24)
    pdf.cell(0, 12, "INVOICE", ln=True, align="R")
    pdf.ln(4)

    # Vendor info
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 6, inv["vendor_name"], ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 5, inv["vendor_address"], ln=True)
    pdf.ln(6)

    # Invoice meta
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(95, 5, f"Invoice #: {inv['invoice_number']}", ln=False)
    pdf.cell(0, 5, f"Date: {inv['invoice_date']}", ln=True)
    pdf.cell(95, 5, f"Due Date: {inv['due_date']}", ln=False)
    pdf.cell(0, 5, f"Terms: {inv['payment_terms']}", ln=True)
    pdf.ln(4)

    # Bill To
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 5, "Bill To:", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for line in inv["bill_to"].split("\n"):
        pdf.cell(0, 5, line, ln=True)
    pdf.ln(6)

    # Table header
    pdf.set_fill_color(51, 51, 51)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(90, 7, "Description", border=1, fill=True)
    pdf.cell(25, 7, "Qty", border=1, align="C", fill=True)
    pdf.cell(35, 7, "Unit Price", border=1, align="R", fill=True)
    pdf.cell(40, 7, "Amount", border=1, align="R", fill=True, ln=True)

    # Table rows
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 10)
    subtotal = 0.0
    for desc, qty, price in inv["items"]:
        amount = qty * price
        subtotal += amount
        pdf.cell(90, 7, desc, border=1)
        pdf.cell(25, 7, str(qty), border=1, align="C")
        pdf.cell(35, 7, f"{price:,.2f}", border=1, align="R")
        pdf.cell(40, 7, f"{amount:,.2f}", border=1, align="R", ln=True)

    # Totals
    tax = round(subtotal * inv["tax_rate"], 2)
    total = subtotal + tax
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(150, 6, "Subtotal:", align="R")
    pdf.cell(40, 6, f"{inv['currency']} {subtotal:,.2f}", align="R", ln=True)
    pdf.cell(150, 6, f"Tax ({inv['tax_rate']*100:.2f}%):", align="R")
    pdf.cell(40, 6, f"{inv['currency']} {tax:,.2f}", align="R", ln=True)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(150, 8, "TOTAL DUE:", align="R")
    pdf.cell(40, 8, f"{inv['currency']} {total:,.2f}", align="R", ln=True)

    path = os.path.join(out_dir, inv["file"])
    pdf.output(path)
    print(f"  ✅  {path}")


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "sample_invoices")
    os.makedirs(out, exist_ok=True)
    print("Generating sample invoices...\n")
    for inv in INVOICES:
        make_invoice(inv, out)
    print(f"\n📂  Done! Upload these from {out}/ to your Box 'Invoices' folder.")
