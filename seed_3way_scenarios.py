"""
seed_3way_scenarios.py
──────────────────────
Uploads the 14 scenario PDFs from sample_3way_scenarios/ to a dedicated Box
sub-folder, runs Box AI Enhanced Extract against each with the doc-type-
appropriate schema, then upserts the structured records into MongoDB's
purchase_orders, receipts, and invoices collections.

Usage:
  python seed_3way_scenarios.py                  # full upload + extract + upsert
  python seed_3way_scenarios.py --folder-name X  # use a different Box sub-folder
  python seed_3way_scenarios.py --skip-upload    # re-use Box files already there
  python seed_3way_scenarios.py --reset          # wipe the 3 collections first
"""

import argparse
import io
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from box_sdk_gen import (
    CreateFolderParent,
    UploadFileAttributes,
    UploadFileAttributesParentField,
)
from box_sdk_gen.box.errors import BoxAPIError

from box_extractor import (
    get_box_client, extract_document, parse_line_items,
    DOC_TYPE_INVOICE, DOC_TYPE_PO, DOC_TYPE_RECEIPT,
)
from mongo_client import (
    delete_seeded_scenario_docs,
    upsert_purchase_order, upsert_receipt, save_invoice,
    insert_vendor, find_vendor,
)

load_dotenv(override=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

PDF_DIR = os.path.join(os.path.dirname(__file__), "sample_3way_scenarios")
DEFAULT_SUBFOLDER = "AP_Control_Tower"

# Trusted scenario vendors that must exist in the `vendors` collection so the
# Vendor Reputation agent gets an exact match (and so S4's typo-squatter
# "Acme Office Supply" properly trips a lookalike against "Acme Office Supplies").
# S4's vendor is intentionally NOT in this list — it's the impersonator.
TRUSTED_SCENARIO_VENDORS = [
    {"vendor_name": "Acme Office Supplies",
     "vendor_address": "1820 Industrial Pkwy, Oakland, CA 94607",
     "industry": "Office Supplies",
     "services": "Ergonomic chairs, standing desks, office furniture"},
    {"vendor_name": "Stellar Logistics Co.",
     "vendor_address": "501 Harbor Blvd, Long Beach, CA 90802",
     "industry": "Logistics",
     "services": "Freight hauling, last-mile delivery, fleet management"},
    {"vendor_name": "Globex Consulting LLC",
     "vendor_address": "200 Madison Ave, New York, NY 10016",
     "industry": "Management Consulting",
     "services": "Strategy consulting, operations improvement"},
]


def _doc_type_from_filename(name: str) -> str:
    upper = name.upper()
    if "_PO." in upper:
        return DOC_TYPE_PO
    if "_RCP." in upper:
        return DOC_TYPE_RECEIPT
    if "_INV." in upper:
        return DOC_TYPE_INVOICE
    raise ValueError(f"Cannot derive doc_type from filename: {name!r}")


def _ensure_subfolder(client, parent_id: str, name: str) -> str:
    """Find a sub-folder by name under `parent_id`, or create it. Returns id."""
    items = client.folders.get_folder_items(parent_id, limit=1000)
    for entry in (items.entries or []):
        if entry.type == "folder" and entry.name == name:
            return entry.id
    folder = client.folders.create_folder(
        name=name, parent=CreateFolderParent(id=parent_id),
    )
    log.info("📁  Created Box sub-folder '%s' (id=%s)", name, folder.id)
    return folder.id


def _upload_or_reuse(client, folder_id: str, path: str) -> str:
    """Upload a file; if a same-name file already exists in the folder, reuse it."""
    name = os.path.basename(path)
    existing = client.folders.get_folder_items(folder_id, limit=1000)
    for entry in (existing.entries or []):
        if entry.type == "file" and entry.name == name:
            return entry.id
    with open(path, "rb") as fh:
        files = client.uploads.upload_file(
            UploadFileAttributes(
                name=name,
                parent=UploadFileAttributesParentField(id=folder_id),
            ),
            io.BytesIO(fh.read()),
        )
    return files.entries[0].id


def _process_one(folder_id: str, path: str, skip_upload: bool) -> dict:
    name = os.path.basename(path)
    doc_type = _doc_type_from_filename(name)
    client = get_box_client()

    if skip_upload:
        items = client.folders.get_folder_items(folder_id, limit=1000)
        file_id = next((e.id for e in (items.entries or [])
                        if e.type == "file" and e.name == name), None)
        if not file_id:
            raise RuntimeError(f"--skip-upload set but '{name}' not in Box folder")
    else:
        file_id = _upload_or_reuse(client, folder_id, path)

    scenario_id = name.split("_", 1)[0]   # e.g. 'S1', 'S2'
    extracted = extract_document(file_id, doc_type)
    extracted["scenario_id"] = scenario_id
    extracted["source_filename"] = name
    parse_line_items(extracted)

    writers = {
        DOC_TYPE_PO: upsert_purchase_order,
        DOC_TYPE_RECEIPT: upsert_receipt,
        DOC_TYPE_INVOICE: save_invoice,
    }
    mongo_id = writers[doc_type](extracted)
    return {"name": name, "doc_type": doc_type, "scenario": scenario_id,
            "box_file_id": file_id, "mongo_id": mongo_id}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder-name", default=DEFAULT_SUBFOLDER)
    ap.add_argument("--skip-upload", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    parent_id = os.environ.get("BOX_FOLDER_ID")
    if not parent_id:
        log.error("BOX_FOLDER_ID env var is required")
        return 1

    if args.reset:
        log.warning("🗑️  --reset: wiping scenario-tagged docs from ap_documents")
        wiped = delete_seeded_scenario_docs()
        log.warning("    removed %s",
                    ", ".join(f"{k}={v}" for k, v in wiped.items()))

    client = get_box_client()
    folder_id = _ensure_subfolder(client, parent_id, args.folder_name)
    log.info("📂  Using Box folder '%s' (id=%s)", args.folder_name, folder_id)

    pdfs = sorted(os.path.join(PDF_DIR, f) for f in os.listdir(PDF_DIR)
                  if f.endswith(".pdf"))
    log.info("📄  %d PDFs to process from %s", len(pdfs), PDF_DIR)
    started = time.time()

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_process_one, folder_id, p, args.skip_upload): p
                   for p in pdfs}
        for fut in as_completed(futures):
            path = futures[fut]
            try:
                res = fut.result()
                log.info("✅  %s  [%s] -> mongo=%s box=%s",
                         res["name"], res["doc_type"], res["mongo_id"], res["box_file_id"])
                results.append(res)
            except Exception as exc:
                log.error("❌  %s — %s", os.path.basename(path), exc)

    _seed_trusted_vendors()

    elapsed = time.time() - started
    counts = {dt: sum(1 for r in results if r["doc_type"] == dt)
              for dt in (DOC_TYPE_PO, DOC_TYPE_RECEIPT, DOC_TYPE_INVOICE)}
    log.info("📊  Done in %.1fs — POs: %d, Receipts: %d, Invoices: %d (of %d total)",
             elapsed, counts[DOC_TYPE_PO], counts[DOC_TYPE_RECEIPT],
             counts[DOC_TYPE_INVOICE], len(pdfs))
    return 0 if len(results) == len(pdfs) else 2


def _seed_trusted_vendors() -> None:
    """
    Register the legitimate scenario vendors in the `vendors` collection so the
    Vendor Reputation agent gets an exact match for S1/S2/S3/S5 and so the S4
    typo-squatter "Acme Office Supply" properly trips a lookalike signal.
    Idempotent — exact-match vendors are skipped to keep re-runs snappy.
    """
    seeded = 0
    for v in TRUSTED_SCENARIO_VENDORS:
        existing = find_vendor(v["vendor_name"])
        if existing and existing.get("match_strategy") == "exact":
            continue
        insert_vendor({**v, "first_seen_invoice": "AP Control Tower seed"})
        seeded += 1
        log.info("🏢  Seeded trusted vendor: %s", v["vendor_name"])
    if seeded == 0:
        log.info("🏢  All trusted scenario vendors already on file.")


if __name__ == "__main__":
    sys.exit(main())
