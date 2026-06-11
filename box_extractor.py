"""
box_extractor.py
────────────────
Authenticates with Box via Client Credentials Grant and uses the
Box AI Enhanced Extract Agent (Gemini 2.5 Pro) to pull structured
invoice data directly from a file already in Box — no download needed.
"""

import copy
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from box_sdk_gen import (
    AiAgentReference,
    AiAgentReferenceTypeField,
    AiItemAsk,
    AiItemAskTypeField,
    AiItemBase,
    AiItemBaseTypeField,
    BoxClient,
    BoxCCGAuth,
    CCGConfig,
    CreateAiAskMode,
    CreateAiExtractStructuredFields,
    CreateCollaborationItem,
    CreateCollaborationItemTypeField,
    CreateCollaborationAccessibleBy,
    CreateCollaborationAccessibleByTypeField,
    CreateCollaborationRole,
    RestoreFolderFromTrashParent,
)
from box_sdk_gen.box.errors import BoxAPIError

log = logging.getLogger(__name__)

load_dotenv(override=True)  # .env wins over stale shell exports

# ── Invoice fields to extract ─────────────────────────────────────────────────
INVOICE_FIELDS = [
    CreateAiExtractStructuredFields(
        key="vendor_name",
        display_name="Vendor Name",
        description="The company or individual issuing the invoice",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="vendor_address",
        display_name="Vendor Address",
        description="Full mailing address of the vendor",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="invoice_number",
        display_name="Invoice Number",
        description="The unique invoice or reference number",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="invoice_date",
        display_name="Invoice Date",
        description="The date the invoice was issued (YYYY-MM-DD if possible)",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="due_date",
        display_name="Due Date",
        description="The payment due date (YYYY-MM-DD if possible)",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="bill_to",
        display_name="Bill To",
        description="Name of the company or person being billed",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="subtotal",
        display_name="Subtotal",
        description="Amount before taxes and fees",
        type="float",
    ),
    CreateAiExtractStructuredFields(
        key="tax_amount",
        display_name="Tax Amount",
        description="Total tax charged on the invoice",
        type="float",
    ),
    CreateAiExtractStructuredFields(
        key="total_amount",
        display_name="Total Amount",
        description="Final total amount due including taxes and fees",
        type="float",
    ),
    CreateAiExtractStructuredFields(
        key="currency",
        display_name="Currency",
        description="Three-letter ISO currency code (e.g. USD, EUR, GBP)",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="payment_terms",
        display_name="Payment Terms",
        description="Payment terms stated on the invoice (e.g. Net 30, Due on receipt)",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="po_reference",
        display_name="PO Reference",
        description=(
            "The purchase order number this invoice is billed against, if any "
            "(e.g. PO-1001). Look for labels such as 'PO Reference', 'PO #', "
            "'Purchase Order', or 'P.O. Number'. Return an empty string when "
            "no PO is referenced."
        ),
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="line_items_summary",
        display_name="Line Items Summary",
        description="Brief comma-separated summary of the main services or products billed",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="line_items_json",
        display_name="Line Items JSON",
        description=(
            "All line items as a JSON array. Each element must be an object with "
            "keys: description (string), quantity (number), unit_price (number), "
            "amount (number). Example: "
            "[{\"description\":\"Ergonomic Chair\",\"quantity\":50,"
            "\"unit_price\":180.00,\"amount\":9000.00}]. "
            "Return only the JSON array — no markdown fences, no commentary."
        ),
        type="string",
    ),
]


# ── Purchase Order fields ────────────────────────────────────────────────────
PO_FIELDS = [
    CreateAiExtractStructuredFields(
        key="vendor_name", display_name="Vendor Name",
        description="The supplier company issuing the purchase order to",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="vendor_address", display_name="Vendor Address",
        description="Full mailing address of the vendor", type="string",
    ),
    CreateAiExtractStructuredFields(
        key="po_number", display_name="PO Number",
        description="The unique purchase order reference (e.g. PO-1001)",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="po_date", display_name="PO Date",
        description="Date the PO was issued (YYYY-MM-DD if possible)",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="bill_to", display_name="Bill To",
        description="Buyer organization the PO is committed by", type="string",
    ),
    CreateAiExtractStructuredFields(
        key="total_amount", display_name="Total Amount",
        description="Total committed amount on the PO", type="float",
    ),
    CreateAiExtractStructuredFields(
        key="currency", display_name="Currency",
        description="Three-letter ISO currency code (e.g. USD)", type="string",
    ),
    CreateAiExtractStructuredFields(
        key="line_items_summary", display_name="Line Items Summary",
        description="Brief comma-separated summary of items being ordered",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="line_items_json", display_name="Line Items JSON",
        description=(
            "All ordered line items as a JSON array. Each element is an object "
            "with keys: description (string), quantity (number), unit_price "
            "(number), amount (number). Return only the JSON array."
        ),
        type="string",
    ),
]


# ── Goods Receipt fields ─────────────────────────────────────────────────────
RECEIPT_FIELDS = [
    CreateAiExtractStructuredFields(
        key="vendor_name", display_name="Vendor Name",
        description="The supplier whose goods/services were received",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="vendor_address", display_name="Vendor Address",
        description="Full mailing address of the vendor", type="string",
    ),
    CreateAiExtractStructuredFields(
        key="receipt_number", display_name="Receipt Number",
        description="Goods-receipt reference number (e.g. RCP-1001)",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="receipt_date", display_name="Receipt Date",
        description="Date goods were received (YYYY-MM-DD if possible)",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="linked_po_number", display_name="Linked PO Number",
        description="The PO this receipt fulfils (e.g. PO-1001)",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="received_by", display_name="Received By",
        description="Name and/or location of the warehouse staff who signed",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="line_items_summary", display_name="Line Items Summary",
        description="Brief comma-separated summary of items received",
        type="string",
    ),
    CreateAiExtractStructuredFields(
        key="line_items_json", display_name="Line Items JSON",
        description=(
            "All received line items as a JSON array. Each element is an object "
            "with keys: description (string), quantity (number). Unit price is "
            "typically absent on receipts. Return only the JSON array."
        ),
        type="string",
    ),
]


_box_client_cache: BoxClient | None = None


def get_box_client() -> BoxClient:
    """Build a Box client using Client Credentials Grant (cached)."""
    global _box_client_cache
    if _box_client_cache is None:
        config = CCGConfig(
            client_id=os.environ["BOX_CLIENT_ID"],
            client_secret=os.environ["BOX_CLIENT_SECRET"],
            enterprise_id=os.environ["BOX_ENTERPRISE_ID"],
        )
        _box_client_cache = BoxClient(auth=BoxCCGAuth(config=config))
    return _box_client_cache


# ── Box-text shared cache (perf) ─────────────────────────────────────────────
# `extract_invoice` fetches the structured fields and the verbatim text in
# parallel from one Box AI round-trip window. The verbatim text is stashed
# here so the LangChain chunking pipeline can consume it without burning a
# second sequential Box AI call.
_text_cache: dict[str, str] = {}
_text_cache_lock = threading.Lock()


def cache_box_text(file_id: str, text: str) -> None:
    if not text:
        return
    with _text_cache_lock:
        _text_cache[file_id] = text


def pop_box_text(file_id: str) -> str | None:
    with _text_cache_lock:
        return _text_cache.pop(file_id, None)


def _fetch_box_text(file_id: str) -> str:
    """Verbatim-text Box AI call used in parallel with the structured extract."""
    try:
        client = get_box_client()
        response = client.ai.create_ai_ask(
            mode=CreateAiAskMode.SINGLE_ITEM_QA,
            prompt=(
                "Extract and return the complete text content of this document "
                "verbatim. Include all text exactly as it appears."
            ),
            items=[AiItemAsk(id=file_id, type=AiItemAskTypeField.FILE)],
        )
        return response.answer or ""
    except Exception as exc:
        log.warning("⚠️  Parallel Box-text fetch failed for %s: %s", file_id, exc)
        return ""


# ── Structured-extract result cache (perf) ───────────────────────────────────
# Box AI Enhanced Extract is the dominant latency in the "See It Live" flow
# (~10–18 s per call). Re-running the agent on a file we just processed is a
# common demo move ("let me show you again, slower"), so we cache the parsed
# answer per (file_id, schema_key) and return a deep copy on a hit. Cache is
# process-local — first call still pays the full latency.
_extract_cache: dict[tuple[str, str], dict] = {}
_extract_cache_lock = threading.Lock()


def clear_extract_cache(file_id: str | None = None) -> None:
    """Drop the cached extraction(s). Pass *file_id* to evict a single file."""
    with _extract_cache_lock:
        if file_id is None:
            _extract_cache.clear()
        else:
            for key in [k for k in _extract_cache if k[0] == file_id]:
                _extract_cache.pop(key, None)


def _extract_with_schema(file_id: str, fields: list, schema_key: str) -> dict:
    """
    Shared extract path used by extract_invoice/extract_purchase_order/
    extract_receipt. Runs Box AI Enhanced Extract for the supplied schema
    in parallel with the verbatim-text fetch so chunking gets a free ride.

    Results are cached per (file_id, schema_key) so repeat runs on the
    same file return in <1 ms.
    """
    cache_key = (file_id, schema_key)
    with _extract_cache_lock:
        cached = _extract_cache.get(cache_key)
    if cached is not None:
        log.info("⚡ Extract cache hit for %s/%s", file_id, schema_key)
        return copy.deepcopy(cached)

    client = get_box_client()
    agent = AiAgentReference(
        id="enhanced_extract_agent",
        type=AiAgentReferenceTypeField.AI_AGENT_ID,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        text_future = pool.submit(_fetch_box_text, file_id)
        response = client.ai.create_ai_extract_structured(
            items=[AiItemBase(id=file_id, type=AiItemBaseTypeField.FILE)],
            fields=fields,
            ai_agent=agent,
        )
        try:
            text = text_future.result(timeout=60)
        except Exception as exc:
            log.warning("⚠️  Box-text fetch wait timed out for %s: %s", file_id, exc)
            text = ""

    cache_box_text(file_id, text)
    extracted: dict = response.to_dict().get("answer", {})
    extracted["box_file_id"] = file_id

    with _extract_cache_lock:
        _extract_cache[cache_key] = copy.deepcopy(extracted)
    return extracted


def extract_invoice(file_id: str) -> dict:
    """
    Run Box AI Enhanced Extract on *file_id* and return a structured dict
    of invoice fields.  The Enhanced Extract Agent uses Gemini 2.5 Pro with
    chain-of-thought reasoning for higher accuracy on complex documents.

    Concurrently fetches the verbatim document text via a second Box AI call
    and caches it (see `pop_box_text`) so the LangChain chunking pipeline
    avoids a sequential second round-trip — saves ~5–10s per upload.
    """
    return _extract_with_schema(file_id, INVOICE_FIELDS, "invoice")


def extract_purchase_order(file_id: str) -> dict:
    """Run Box AI Enhanced Extract with the Purchase Order schema."""
    return _extract_with_schema(file_id, PO_FIELDS, "purchase_order")


def extract_receipt(file_id: str) -> dict:
    """Run Box AI Enhanced Extract with the Goods Receipt schema."""
    return _extract_with_schema(file_id, RECEIPT_FIELDS, "receipt")


# ── Document type routing ────────────────────────────────────────────────────
DOC_TYPE_INVOICE = "invoice"
DOC_TYPE_PO = "purchase_order"
DOC_TYPE_RECEIPT = "receipt"

_SCHEMA_BY_DOC_TYPE = {
    DOC_TYPE_INVOICE: INVOICE_FIELDS,
    DOC_TYPE_PO: PO_FIELDS,
    DOC_TYPE_RECEIPT: RECEIPT_FIELDS,
}


def extract_document(file_id: str, doc_type: str) -> dict:
    """
    Dispatcher for the three AP document types. Returned dict always carries
    `doc_type` and `box_file_id` so downstream collections stay traceable.
    """
    fields = _SCHEMA_BY_DOC_TYPE.get(doc_type)
    if fields is None:
        raise ValueError(f"Unknown doc_type {doc_type!r} — expected one of "
                         f"{sorted(_SCHEMA_BY_DOC_TYPE)}")
    extracted = _extract_with_schema(file_id, fields, doc_type)
    extracted["doc_type"] = doc_type
    return extracted


_DOC_TYPE_KEYWORDS = (
    ("GOODS RECEIPT", DOC_TYPE_RECEIPT),
    ("PURCHASE ORDER", DOC_TYPE_PO),
    ("INVOICE", DOC_TYPE_INVOICE),
)


def classify_document_type(file_id: str, file_name: str | None = None) -> str:
    """
    Best-effort doc-type classifier for files arriving without an explicit
    type tag (e.g. via the Box upload webhook). Tries, in order:

      1. Filename hint (`*_PO.pdf`, `*_RCP.pdf`, `*_INV.pdf`)
      2. Verbatim text already cached from a previous Box AI call
      3. A fresh Box AI ask for the top-of-page heading

    Falls back to DOC_TYPE_INVOICE since that's the original demo's default.
    """
    if file_name:
        name_upper = file_name.upper()
        if "_PO" in name_upper or name_upper.startswith("PO"):
            return DOC_TYPE_PO
        if "_RCP" in name_upper or "RECEIPT" in name_upper:
            return DOC_TYPE_RECEIPT
        if "_INV" in name_upper or "INVOICE" in name_upper:
            return DOC_TYPE_INVOICE

    cached = pop_box_text(file_id)
    text = cached
    if text is None:
        text = _fetch_box_text(file_id)
    if text:
        cache_box_text(file_id, text)
        head = text[:400].upper()
        for needle, doc_type in _DOC_TYPE_KEYWORDS:
            if needle in head:
                return doc_type
    return DOC_TYPE_INVOICE


# ── Line-item parsing ────────────────────────────────────────────────────────

def parse_line_items(extracted: dict) -> list[dict]:
    """
    Decode the `line_items_json` string emitted by Box AI into a list of dicts.
    Tolerates stray markdown fences and partial responses so the 3-Way Match
    agent gets *something* to compare even when the model hiccups.

    The parsed list is also written back to the dict under `line_items` for
    convenient downstream access — does not overwrite if already populated.
    """
    raw = (extracted or {}).get("line_items_json") or ""
    if not raw:
        return extracted.get("line_items") or []
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].lstrip()
    try:
        import json as _json
        items = _json.loads(cleaned)
    except Exception as exc:
        log.warning("⚠️  line_items_json parse failed: %s", exc)
        return extracted.get("line_items") or []
    if not isinstance(items, list):
        return []
    extracted.setdefault("line_items", items)
    return items


# ── Folder health / self-healing ─────────────────────────────────────────────

def ensure_box_folder_healthy(folder_id: str | None = None,
                              user_login: str | None = None) -> dict:
    """
    Demo-reliability guard for the Box folder the dashboard writes into.

    1. If the folder is in the trash (404 'Item is trashed'), restore it to root.
    2. If `user_login` (env BOX_USER_LOGIN) is set and that user is not yet a
       collaborator, re-add them as co-owner so the folder shows up in their
       Box web UI again. (Box severs collaborations on trash/restore.)

    Returns a small report dict suitable for surfacing in the UI:
        {"folder_id", "folder_name", "actions": [str, ...],
         "ok": bool, "error": str | None}
    """
    folder_id = folder_id or os.environ.get("BOX_FOLDER_ID")
    user_login = user_login or os.environ.get("BOX_USER_LOGIN")
    actions: list[str] = []
    if not folder_id:
        return {"folder_id": None, "folder_name": None, "actions": [],
                "ok": False, "error": "BOX_FOLDER_ID not set"}

    client = get_box_client()

    # 1) Folder reachable?
    try:
        folder = client.folders.get_folder_by_id(folder_id)
    except BoxAPIError as exc:
        msg = str(exc)
        if "trashed" in msg.lower():
            try:
                folder = client.trashed_folders.restore_folder_from_trash(
                    folder_id,
                    parent=RestoreFolderFromTrashParent(id="0"),
                )
                actions.append(f"Restored folder {folder_id!r} from trash")
            except Exception as restore_exc:
                return {"folder_id": folder_id, "folder_name": None,
                        "actions": actions, "ok": False,
                        "error": f"folder is in trash and restore failed: {restore_exc}"}
        else:
            return {"folder_id": folder_id, "folder_name": None,
                    "actions": actions, "ok": False,
                    "error": f"folder fetch failed: {msg[:200]}"}

    # 2) User collaborator present?
    if user_login:
        try:
            existing = client.list_collaborations.get_folder_collaborations(folder_id)
            logins = {(c.accessible_by.login if c.accessible_by else "").lower()
                      for c in (existing.entries or [])}
            if user_login.lower() not in logins:
                client.user_collaborations.create_collaboration(
                    item=CreateCollaborationItem(
                        type=CreateCollaborationItemTypeField.FOLDER,
                        id=folder_id,
                    ),
                    accessible_by=CreateCollaborationAccessibleBy(
                        type=CreateCollaborationAccessibleByTypeField.USER,
                        login=user_login,
                    ),
                    role=CreateCollaborationRole.CO_OWNER,
                )
                actions.append(f"Re-shared folder with {user_login} (co-owner)")
        except Exception as exc:
            log.warning("Could not verify/restore collaboration on %s: %s", folder_id, exc)

    return {"folder_id": folder_id, "folder_name": folder.name,
            "actions": actions, "ok": True, "error": None}
