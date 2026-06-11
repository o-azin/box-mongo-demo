"""
seed_data.py
────────────
Seeds MongoDB with realistic vendor profiles and invoices for demo purposes.
Creates 30+ vendors across diverse industries/locations and 100+ invoices
with Voyage AI embeddings on every vendor for vector/similarity/hybrid search.

Usage:
  python seed_data.py            # seed with embeddings
  python seed_data.py --skip-embeddings  # seed without (faster, no Voyage API calls)
"""

import logging
import os
import random
import sys
from datetime import datetime, timezone, timedelta

import voyageai
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv(override=True)  # .env wins over stale shell exports
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

EMBED_MODEL = "voyage-3-large"

# ── Vendor data ──────────────────────────────────────────────────────────────
VENDORS = [
    # Tech / Software
    {"vendor_name": "Acme Corporation", "vendor_address": "123 Innovation Blvd, San Francisco, CA 94105", "industry": "Cloud Infrastructure", "services": "Cloud Infrastructure Consulting, Database Migration Services, Security Audit"},
    {"vendor_name": "TechNova Solutions", "vendor_address": "456 Silicon Way, Palo Alto, CA 94301", "industry": "AI/ML", "services": "Machine Learning Model Training, AI Infrastructure Setup, Data Pipeline Engineering"},
    {"vendor_name": "CloudPeak Systems", "vendor_address": "789 AWS Lane, Seattle, WA 98101", "industry": "Cloud Services", "services": "AWS Migration, Kubernetes Deployment, Cloud Cost Optimization"},
    {"vendor_name": "DataForge Analytics", "vendor_address": "321 Data Drive, Austin, TX 78701", "industry": "Data Analytics", "services": "Business Intelligence Dashboards, ETL Pipeline Development, Data Warehouse Design"},
    {"vendor_name": "CyberShield Security", "vendor_address": "555 Firewall Ave, Arlington, VA 22201", "industry": "Cybersecurity", "services": "Penetration Testing, SOC Setup, Compliance Audit, Incident Response"},
    {"vendor_name": "QuantumByte Labs", "vendor_address": "101 Qubit Circle, Cambridge, MA 02139", "industry": "Quantum Computing", "services": "Quantum Algorithm Research, Simulation Services, Quantum-Ready Architecture"},
    {"vendor_name": "NeuralPath AI", "vendor_address": "202 Tensor Blvd, San Jose, CA 95112", "industry": "AI/ML", "services": "NLP Model Fine-tuning, Computer Vision Pipeline, LLM Integration"},
    {"vendor_name": "DevOps Prime", "vendor_address": "303 Pipeline St, Portland, OR 97201", "industry": "DevOps", "services": "CI/CD Pipeline Setup, Infrastructure as Code, Monitoring & Alerting"},
    # Design / Creative
    {"vendor_name": "Pixel Perfect Design Studio", "vendor_address": "88 Creative Blvd, Los Angeles, CA 90028", "industry": "Design", "services": "UI/UX Design, Brand Identity, Motion Graphics, Prototyping"},
    {"vendor_name": "Prism Creative Agency", "vendor_address": "44 Artisan Way, Brooklyn, NY 11201", "industry": "Creative Agency", "services": "Brand Strategy, Digital Campaign Design, Video Production"},
    {"vendor_name": "GreenLeaf Design Co", "vendor_address": "22 Sustainability Rd, Portland, OR 97204", "industry": "Sustainable Design", "services": "Eco-friendly Packaging Design, Green Brand Consulting, Sustainable Print"},
    # Consulting / Professional Services
    {"vendor_name": "Summit Strategy Group", "vendor_address": "700 Executive Tower, Chicago, IL 60601", "industry": "Management Consulting", "services": "Digital Transformation Strategy, M&A Advisory, Operational Excellence"},
    {"vendor_name": "Meridian Consulting Partners", "vendor_address": "1500 K Street NW, Washington, DC 20005", "industry": "Government Consulting", "services": "Federal IT Modernization, Policy Analysis, Program Management"},
    {"vendor_name": "Bridgepoint Advisory", "vendor_address": "200 Financial District, Boston, MA 02110", "industry": "Financial Consulting", "services": "Risk Assessment, Regulatory Compliance, Financial Modeling"},
    {"vendor_name": "Catalyst HR Solutions", "vendor_address": "350 People Place, Denver, CO 80202", "industry": "HR Consulting", "services": "Talent Acquisition Strategy, Employee Engagement Programs, HR Tech Implementation"},
    # International
    {"vendor_name": "EuroTech GmbH", "vendor_address": "Hauptstraße 42, 10115 Berlin, Germany", "industry": "Enterprise Software", "services": "SAP Implementation, ERP Customization, Legacy System Migration"},
    {"vendor_name": "Tokyo Digital Ltd", "vendor_address": "3-1-1 Shibuya, Tokyo 150-0002, Japan", "industry": "Digital Marketing", "services": "APAC Market Entry, Localization Services, Cross-border E-commerce"},
    {"vendor_name": "Nordic Cloud AB", "vendor_address": "Storgatan 15, 111 29 Stockholm, Sweden", "industry": "Green Cloud", "services": "Carbon-neutral Hosting, Renewable Energy IT, Nordic Data Center Services"},
    {"vendor_name": "Maple Leaf Technologies", "vendor_address": "100 Bay Street, Toronto, ON M5J 2T3, Canada", "industry": "FinTech", "services": "Payment Processing, Open Banking API, KYC/AML Solutions"},
    {"vendor_name": "Outback Digital Pty", "vendor_address": "42 George Street, Sydney, NSW 2000, Australia", "industry": "Digital Transformation", "services": "Mobile App Development, Cloud Migration, Digital Customer Experience"},
    # Legal / Compliance
    {"vendor_name": "LegalEdge Associates", "vendor_address": "900 Justice Blvd, New York, NY 10007", "industry": "Legal Services", "services": "IP Protection, Contract Review, Tech Licensing, GDPR Compliance"},
    {"vendor_name": "ComplianceFirst Inc", "vendor_address": "450 Regulatory Way, Philadelphia, PA 19103", "industry": "Compliance", "services": "SOX Compliance, HIPAA Audit, Data Privacy Assessment"},
    # Marketing / Growth
    {"vendor_name": "Viral Growth Marketing", "vendor_address": "777 Social Ave, Miami, FL 33130", "industry": "Digital Marketing", "services": "Social Media Strategy, Influencer Campaigns, Growth Hacking, SEO"},
    {"vendor_name": "ContentForge Media", "vendor_address": "333 Story Lane, Nashville, TN 37201", "industry": "Content Marketing", "services": "Technical Writing, Blog Strategy, Podcast Production, Webinar Series"},
    # Hardware / IoT
    {"vendor_name": "SensorGrid IoT", "vendor_address": "600 Connected Way, San Diego, CA 92101", "industry": "IoT", "services": "Industrial IoT Sensors, Edge Computing, Predictive Maintenance Systems"},
    {"vendor_name": "ChipForge Semiconductors", "vendor_address": "800 Silicon Rd, Boise, ID 83702", "industry": "Semiconductors", "services": "Custom ASIC Design, FPGA Programming, Chip Testing Services"},
    # Healthcare Tech
    {"vendor_name": "MedTech Innovations", "vendor_address": "150 Health Park, Rochester, MN 55901", "industry": "Healthcare IT", "services": "EHR Integration, Telemedicine Platform, HIPAA-compliant Cloud"},
    {"vendor_name": "BioData Systems", "vendor_address": "250 Genome Drive, San Diego, CA 92121", "industry": "Biotech", "services": "Genomics Data Pipeline, Clinical Trial Analytics, Lab Information Systems"},
    # Education / Training
    {"vendor_name": "LearnPath Academy", "vendor_address": "50 Education Way, Atlanta, GA 30301", "industry": "EdTech", "services": "LMS Implementation, Technical Training Programs, Certification Courses"},
    {"vendor_name": "SkillBridge Training", "vendor_address": "175 Workshop Ave, Raleigh, NC 27601", "industry": "Professional Training", "services": "Cloud Certification Bootcamp, Agile Coaching, Leadership Development"},
    # Infrastructure / Facilities
    {"vendor_name": "PowerGrid Electric", "vendor_address": "1200 Volt Street, Houston, TX 77001", "industry": "Electrical Services", "services": "Data Center Power Design, UPS Installation, Electrical Safety Audit"},
    {"vendor_name": "CoolAir HVAC Solutions", "vendor_address": "900 Climate Ctrl Blvd, Phoenix, AZ 85001", "industry": "HVAC", "services": "Server Room Cooling, HVAC Maintenance, Energy Efficiency Consulting"},
]


# ── Invoice generation ───────────────────────────────────────────────────────

BILL_TO_COMPANIES = [
    "MongoDB Inc.", "Acme Corp", "TechCorp Global", "Innovate LLC",
    "FutureScale Inc.", "DataDriven Co.", "CloudNative Ltd.",
    "NextGen Enterprises", "Atlas Solutions", "Hyperion Systems",
]

PAYMENT_TERMS = ["Net 15", "Net 30", "Net 45", "Net 60", "Due on Receipt"]
CURRENCIES = ["USD", "USD", "USD", "USD", "EUR", "GBP", "CAD", "AUD"]  # weighted toward USD


def _random_date(start_year=2024, end_year=2025) -> datetime:
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def _generate_invoices(vendors: list[dict], count: int = 120) -> list[dict]:
    """Generate realistic invoice documents."""
    invoices = []
    inv_num = 1000
    for _ in range(count):
        vendor = random.choice(vendors)
        inv_date = _random_date()
        terms = random.choice(PAYMENT_TERMS)
        days_offset = {"Net 15": 15, "Net 30": 30, "Net 45": 45, "Net 60": 60, "Due on Receipt": 0}
        due_date = inv_date + timedelta(days=days_offset.get(terms, 30))
        subtotal = round(random.uniform(500, 75000), 2)
        tax_rate = random.choice([0.0, 0.05, 0.07, 0.085, 0.10, 0.13])
        tax = round(subtotal * tax_rate, 2)
        total = round(subtotal + tax, 2)
        inv_num += 1

        invoices.append({
            "vendor_name": vendor["vendor_name"],
            "vendor_address": vendor["vendor_address"],
            "invoice_number": f"INV-{inv_date.year}-{inv_num:04d}",
            "invoice_date": inv_date.strftime("%Y-%m-%d"),
            "due_date": due_date.strftime("%Y-%m-%d"),
            "bill_to": random.choice(BILL_TO_COMPANIES),
            "subtotal": subtotal,
            "tax_amount": tax,
            "total_amount": total,
            "currency": random.choice(CURRENCIES),
            "payment_terms": terms,
            "line_items_summary": vendor["services"],
            "box_file_id": f"seed_{inv_num}",
            "_created_at": datetime.now(timezone.utc),
            "_updated_at": datetime.now(timezone.utc),
        })
    return invoices


# ── Embedding helper ─────────────────────────────────────────────────────────

def _vendor_text(v: dict) -> str:
    parts = [v["vendor_name"], v.get("vendor_address", "")]
    if v.get("industry"):
        parts.append(f"Industry: {v['industry']}")
    if v.get("services"):
        parts.append(f"Services: {v['services']}")
    return " | ".join(parts)


def _embed_vendors(vendors: list[dict]) -> list[dict]:
    """Add Voyage AI embeddings to vendor docs. Batches to respect rate limits."""
    import time
    vo = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
    texts = [_vendor_text(v) for v in vendors]

    # Voyage free tier: 3 RPM, so batch in groups and pause
    batch_size = 10
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        log.info("  Embedding batch %d–%d of %d...", i + 1, min(i + batch_size, len(texts)), len(texts))
        result = vo.embed(batch, model=EMBED_MODEL)
        all_embeddings.extend(result.embeddings)
        if i + batch_size < len(texts):
            log.info("  Waiting 25s for rate limit...")
            time.sleep(25)

    for v, emb in zip(vendors, all_embeddings):
        v["embedding"] = emb
    return vendors


# ── Main seeding function ────────────────────────────────────────────────────

def seed(skip_embeddings: bool = False):
    client = MongoClient(os.environ["MONGO_URI"])
    db = client[os.environ.get("MONGO_DB_NAME", "box_invoices")]
    inv_col = db[os.environ.get("MONGO_COLLECTION", "invoices")]
    ven_col = db["vendors"]

    # Clear existing data
    log.info("🗑️  Clearing existing data...")
    inv_col.delete_many({})
    ven_col.delete_many({})

    # Prepare vendors
    vendor_docs = []
    for v in VENDORS:
        vendor_docs.append({
            "vendor_name": v["vendor_name"],
            "vendor_address": v["vendor_address"],
            "industry": v.get("industry", ""),
            "services": v.get("services", ""),
            "first_seen_invoice": f"INV-2024-{random.randint(1000,9999):04d}",
            "_created_at": datetime.now(timezone.utc),
            "_updated_at": datetime.now(timezone.utc),
        })

    # Embed vendors
    if not skip_embeddings:
        log.info("🧠  Generating Voyage AI embeddings for %d vendors...", len(vendor_docs))
        vendor_docs = _embed_vendors(vendor_docs)
    else:
        log.info("⏭️  Skipping embeddings (--skip-embeddings)")

    # Insert vendors
    log.info("🏢  Inserting %d vendors...", len(vendor_docs))
    ven_col.insert_many(vendor_docs)

    # Generate & insert invoices
    invoices = _generate_invoices(VENDORS, count=120)
    log.info("📄  Inserting %d invoices...", len(invoices))
    inv_col.insert_many(invoices)

    # Summary
    log.info("✅  Seeding complete!")
    log.info("   Vendors: %d", ven_col.count_documents({}))
    log.info("   Invoices: %d", inv_col.count_documents({}))
    pipeline = [{"$group": {"_id": None, "total": {"$sum": "$total_amount"}}}]
    agg = list(inv_col.aggregate(pipeline))
    if agg:
        log.info("   Total Amount: $%s", f'{agg[0]["total"]:,.2f}')


if __name__ == "__main__":
    skip = "--skip-embeddings" in sys.argv
    seed(skip_embeddings=skip)