"""
dashboard.py
────────────
Interactive demo: Box + MongoDB Atlas — the operational alternative to
Box + Databricks.  Five tabs map to the five pillars of the demo narrative.

Run:
  streamlit run dashboard.py
"""

import json
import os
import streamlit as st
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError
import voyageai

from ap_control_tower_ui import render_ap_control_tower

load_dotenv(override=True)  # .env wins over stale shell exports

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Box + MongoDB — Operational Agentic Workflow",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── MongoDB connection ───────────────────────────────────────────────────────
@st.cache_resource
def get_db():
    uri = os.environ.get("MONGO_URI")
    if not uri:
        return None
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        # Force a connection check
        client.admin.command("ping")
        return client[os.environ.get("MONGO_DB_NAME", "box_invoices")]
    except Exception:
        return None

@st.cache_resource
def get_voyage():
    return voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])


def _mongo_unreachable(detail: Exception | None = None) -> None:
    """Render a friendly 'Atlas unreachable' panel with a recovery button,
    then halt the script. Used both for the initial connection check and for
    queries that fail mid-page when a cached handle goes stale (e.g. the
    cluster auto-paused after the connection was first established)."""
    st.error(
        "⚠️ **Cannot reach MongoDB Atlas.**\n\n"
        "Most likely one of:\n"
        "- The **cluster is paused** — free-tier (M0) clusters auto-pause after "
        "inactivity. Un-pause it in [Atlas](https://cloud.mongodb.com) and give it "
        "~1–2 min to resume, then hit **Retry** below.\n"
        "- Your **IP address isn't whitelisted** — add it under "
        "[Atlas → Network Access](https://cloud.mongodb.com).\n"
        "- **VPN / Wi-Fi change** moved your outbound IP.\n"
        "- Your **`MONGO_URI`** in `.env` is missing or invalid."
    )
    if detail is not None:
        with st.expander("Technical details"):
            st.code(f"{type(detail).__name__}: {detail}", language="text")
    if st.button("🔄 Retry connection", key="mongo_retry"):
        get_db.clear()
        st.rerun()
    st.stop()


db = get_db()
if db is None:
    _mongo_unreachable()

from mongo_client import AP_DOCUMENTS_COLLECTION, DOC_TYPE_INVOICE  # noqa: E402

# Invoices live in the polymorphic ap_documents collection now (doc_type=invoice).
# Every read below scopes itself with INV_FILTER / INV_MATCH_STAGE.
inv_col = db[AP_DOCUMENTS_COLLECTION]
ven_col = db["vendors"]
DB_NAME = os.environ.get("MONGO_DB_NAME", "box_invoices")
INV_FILTER = {"doc_type": DOC_TYPE_INVOICE}
INV_MATCH_STAGE = {"$match": INV_FILTER}


# ── Demo self-healing health check (run once per Streamlit session) ──────────
@st.cache_resource
def _demo_health_check() -> dict:
    """
    Startup guard so a cold demo never silently fails:
      • Box folder reachable (auto-restore from trash if needed)
      • Human user still a collaborator on the folder (auto-re-share if not)
      • All vendors have Voyage embeddings (auto-backfill any pending)
    Cached so it runs once per process, not on every rerun.
    """
    report: dict = {"box": None, "embeddings": None, "errors": []}
    try:
        from box_extractor import ensure_box_folder_healthy
        report["box"] = ensure_box_folder_healthy()
    except Exception as exc:
        report["errors"].append(f"Box health check failed: {exc}")
    try:
        from mongo_client import (
            backfill_missing_vendor_embeddings,
            vendor_embedding_health,
        )
        backfill = backfill_missing_vendor_embeddings()
        report["embeddings"] = {**vendor_embedding_health(), "backfill": backfill}
    except Exception as exc:
        report["errors"].append(f"Embedding health check failed: {exc}")
    # Pre-warm the Voyage client so the first user upload doesn't pay the
    # SDK init + auth round-trip cost on its critical path.
    try:
        from mongo_client import _vo
        _vo()
    except Exception as exc:
        report["errors"].append(f"Voyage warm-up failed: {exc}")
    return report


_HEALTH = _demo_health_check()

# ── Logo loading ─────────────────────────────────────────────────────────────
import base64, pathlib

def _load_svg_base64(path: str) -> str:
    data = pathlib.Path(path).read_bytes()
    return base64.b64encode(data).decode()

_MONGO_LOGO_B64 = _load_svg_base64("assets/mongodb_logo.svg")
_MONGO_LOGO_TIGHT_B64 = _load_svg_base64("assets/mongodb_logo_trimmed.svg")
_BOX_LOGO_B64 = _load_svg_base64("assets/box_logo.svg")
_DB_LOGO_B64 = _load_svg_base64("assets/databricks_logo.svg")
_CLAUDE_LOGO_B64 = _load_svg_base64("assets/claude_logo.svg")
_STREAMLIT_LOGO_B64 = _load_svg_base64("assets/streamlit_logo.svg")
_VOYAGE_LOGO_B64 = _load_svg_base64("assets/voyageai_logo.svg")
_LANGCHAIN_LOGO_B64 = _load_svg_base64("assets/langchain_logo.png")
MONGO_LOGO = f'<img src="data:image/svg+xml;base64,{_MONGO_LOGO_B64}" height="30" style="vertical-align:middle;">'
BOX_LOGO = f'<img src="data:image/svg+xml;base64,{_BOX_LOGO_B64}" height="18" style="vertical-align:middle;">'
DB_LOGO = f'<img src="data:image/svg+xml;base64,{_DB_LOGO_B64}" height="32" style="vertical-align:middle;">'
CLAUDE_LOGO = f'<img src="data:image/svg+xml;base64,{_CLAUDE_LOGO_B64}" height="22" style="vertical-align:middle;">'
STREAMLIT_LOGO = f'<img src="data:image/svg+xml;base64,{_STREAMLIT_LOGO_B64}" height="40" style="vertical-align:middle;">'
VOYAGE_LOGO = f'<img src="data:image/svg+xml;base64,{_VOYAGE_LOGO_B64}" height="24" style="vertical-align:middle;">'
LANGCHAIN_LOGO = f'<img src="data:image/png;base64,{_LANGCHAIN_LOGO_B64}" height="22" style="vertical-align:middle;">'
BOX_LOGO_LG = f'<img src="data:image/svg+xml;base64,{_BOX_LOGO_B64}" height="40" style="vertical-align:middle;">'
MONGO_LOGO_LG = f'<img src="data:image/svg+xml;base64,{_MONGO_LOGO_B64}" height="40" style="vertical-align:middle;">'

# ── Brand colors ─────────────────────────────────────────────────────────────
BOX_BLUE = "#0061D5"
MONGO_GREEN = "#00684A"
CLAUDE_ORANGE = "#D97706"
VOYAGE_GREEN = "#00684A"
LANGCHAIN_GREEN = "#1C3C3C"

# ── Theme CSS with brand colors ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Global font – compact web-app sizing */
    html { font-size: 13px !important; }
    .main .block-container,
    .main .block-container p, .main .block-container li,
    .main .block-container td, .main .block-container th,
    .main .block-container div, .main .block-container span,
    .main .block-container label, .main .block-container a { font-size: 13px !important; }
    .main .block-container h1 { font-size: 1.6rem !important; }
    .main .block-container h2 { font-size: 1.3rem !important; }
    .main .block-container h3 { font-size: 1.1rem !important; }
    [data-testid="stSidebar"] { font-size: 13px !important; }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] div, [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label { font-size: 13px !important; }
    [data-testid="stSidebar"] h3 { font-size: 1rem !important; }
    .stTabs [data-baseweb="tab-list"] button,
    .stTabs [data-baseweb="tab-list"] button p { font-size: 13px !important; }

    /* MongoDB Evergreen accents */
    .stTabs [data-baseweb="tab-highlight"] { background-color: #00684A !important; }
    div[data-testid="stMetricValue"] { color: #00684A; font-size: 1.6rem !important; font-weight: 700 !important; }
    .stProgress > div > div > div { background-color: #00ED64 !important; }

    /* Brand-colored badges */
    .badge-box { background:#E8F1FD; color:#0061D5; padding:3px 10px; border-radius:12px; font-size:1em; font-weight:600; }
    .badge-mongo { background:#E6F4ED; color:#00684A; padding:3px 10px; border-radius:12px; font-size:1em; font-weight:600; }
    .badge-claude { background:#FEF3E2; color:#D97706; padding:3px 10px; border-radius:12px; font-size:1em; font-weight:600; }
    .badge-voyage { background:#E6F4ED; color:#00684A; padding:3px 10px; border-radius:12px; font-size:1em; font-weight:600; }

    /* Tool call cards */
    .tool-card {
        border-radius:8px;
        padding:14px 16px;
        margin:8px 0;
        height:100%;
        min-height:140px;
        box-sizing:border-box;
        display:flex;
        flex-direction:column;
        justify-content:center;
        align-items:center;
        text-align:center;
    }
    .tool-card > * { width:100%; }
    .tool-card small { display:inline-block; line-height:1.5; margin-top:4px; }
    .tool-card-box { background:#E8F1FD; border-left:4px solid #0061D5; }
    .tool-card-mongo { background:#E6F4ED; border-left:4px solid #00684A; }
    .tool-card-claude { background:#FEF3E2; border-left:4px solid #D97706; }
    .tool-card-voyage { background:#E6F4ED; border-left:4px solid #00ED64; }
    .tool-card-langchain { background:#F4F8F7; border-left:4px solid #1C3C3C; }

    /* Equal-height cards across Streamlit columns: stretch column children */
    [data-testid="stHorizontalBlock"] [data-testid="column"] > div,
    [data-testid="stHorizontalBlock"] [data-testid="column"] [data-testid="stVerticalBlock"],
    [data-testid="stHorizontalBlock"] [data-testid="column"] [data-testid="stMarkdown"],
    [data-testid="stHorizontalBlock"] [data-testid="column"] [data-testid="stMarkdownContainer"] {
        height: 100%;
    }

    /* Prevent Streamlit from graying out elements while script is running */
    [data-stale="true"] { opacity: 1 !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"{BOX_LOGO} + {MONGO_LOGO}", unsafe_allow_html=True)
    st.markdown("## Operational Agentic Workflow")
    st.markdown("---")
    st.markdown("### The Stack")
    st.markdown(f"""
    <table style="width:100%; border-collapse:collapse; font-size:0.9em;">
        <tr style="border-bottom:2px solid {BOX_BLUE}20;">
            <td style="padding:8px;">{BOX_LOGO}</td>
            <td style="padding:8px; color:{BOX_BLUE}; font-weight:600;">Source of Truth</td>
        </tr>
        <tr style="border-bottom:2px solid {CLAUDE_ORANGE}20;">
            <td style="padding:8px;">{CLAUDE_LOGO}</td>
            <td style="padding:8px; color:{CLAUDE_ORANGE}; font-weight:600;">The Orchestrator</td>
        </tr>
        <tr style="border-bottom:2px solid {LANGCHAIN_GREEN}20;">
            <td style="padding:8px;">{LANGCHAIN_LOGO}</td>
            <td style="padding:8px; color:{LANGCHAIN_GREEN}; font-weight:600;">Doc Chunking</td>
        </tr>
        <tr>
            <td style="padding:8px;">{MONGO_LOGO}</td>
            <td style="padding:8px; color:{MONGO_GREEN}; font-weight:600;">System of Record</td>
        </tr>
    </table>
    """, unsafe_allow_html=True)
    st.markdown("---")
    try:
        inv_count = inv_col.count_documents(INV_FILTER)
        ven_count = ven_col.count_documents({})
        pipeline = [INV_MATCH_STAGE,
                    {"$group": {"_id": None, "total": {"$sum": "$total_amount"}}}]
        agg = list(inv_col.aggregate(pipeline))
        total = agg[0]["total"] if agg else 0
    except PyMongoError as exc:
        _mongo_unreachable(exc)

    col1, col2 = st.columns(2)
    col1.metric("📄 Invoices", inv_count)
    col2.metric("🏢 Vendors", ven_count)
    st.metric("💰 Total Amount", f"${total:,.2f}")
    st.markdown("---")
    st.markdown("### MongoDB Strengths")
    st.markdown("""
    - ⚡ **Real-time** — sub-second ops
    - 📄 **Flexible schema** — polymorphic JSON
    - 🧠 **Vector Search** — built-in
    - 🔮 **Auto-embedding** — Voyage AI inside
    - 🧵 **Agent Memory** — persistent chat history
    - 🔌 **MCP native** — zero boilerplate
    """)
    st.markdown("---")
    if st.button("🔄 Refresh Data"):
        st.rerun()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_why, tab_demo, tab_rag, tab_apct, tab_dashboard, tab_under = st.tabs([
    "🤝 Why Box + MongoDB",
    "🚀 See It Live",
    "💬 Ask Your Documents",
    "🛡️ AP Control Tower",
    "📊 Live Dashboard",
    "🔍 Under the Hood",
])

# Map original tab variables onto the new narrative-driven layout.
# Existing content blocks below keep using tab1..tab7 — only the order changes.
tab1 = tab_demo        # Pipeline Overview content → demo tab
tab5 = tab_dashboard   # Live Operations → dashboard tab
tab6 = tab_why         # Partnership story → why tab
tab7 = tab_rag         # Ask Your Documents → RAG tab
# Tabs 2/3/4 are merged into "Under the Hood" via expanders (handled below)
tab2 = tab3 = tab4 = tab_under

def _arrow(color=None):
    c = color or MONGO_GREEN
    st.markdown(f"<div style='text-align:center; font-size:0.9em; color:{c}; line-height:1; margin:2px 0;'>⬇</div>", unsafe_allow_html=True)


# ── Tab 1: Pipeline Overview ─────────────────────────────────────────────────
with tab1:
    st.markdown("# 🚀 See It Live")
    st.markdown(f"<p style='font-size:0.95em; color:#555; margin-top:-10px;'>Upload an invoice and watch Box + MongoDB Atlas + Claude run the full pipeline end-to-end</p>", unsafe_allow_html=True)

    st.markdown("""
    <p style='font-size:0.95em; line-height:1.6;'>
    Unstructured documents like invoices sit in <b>Box</b>. An AI agent
    <b>automatically extracts, understands, and operationalises</b> that data the moment
    it lands — powering a live application your team uses every day, backed by
    <b>MongoDB Atlas</b>.
    </p>
    """, unsafe_allow_html=True)

    # ── Why MongoDB Atlas ────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Why MongoDB Atlas?")

    st.markdown(f"""
    <table style="width:100%; border-collapse:collapse; font-size:0.9em; margin:12px 0 24px 0;
                  border:1px solid #e0e0e0; border-radius:8px; overflow:hidden;">
        <thead>
            <tr style="background:#001E2B; color:white;">
                <th style="text-align:left; padding:12px 16px;"></th>
                <th style="text-align:left; padding:14px 16px; vertical-align:middle;">{DB_LOGO}</th>
                <th style="text-align:left; padding:14px 16px; vertical-align:middle; white-space:nowrap;"><span style="display:inline-flex; align-items:center; gap:0;"><img src="data:image/svg+xml;base64,{_MONGO_LOGO_TIGHT_B64}" height="28" style="margin-right:-20px;"><span style="color:#00ED64; font-size:0.95em;">MongoDB Atlas</span></span></th>
            </tr>
        </thead>
        <tbody>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:12px 16px; font-weight:600;">Best for</td>
                <td style="padding:12px 16px; background:#fff5f3;">Analytics &amp; BI reporting</td>
                <td style="padding:12px 16px; background:#f0faf5;">Live applications &amp; real-time ops</td>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:12px 16px; font-weight:600;">Data model</td>
                <td style="padding:12px 16px; background:#fff5f3;">Tabular / Delta Tables</td>
                <td style="padding:12px 16px; background:#f0faf5;">Polymorphic JSON — varying invoices natively</td>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:12px 16px; font-weight:600;">Speed</td>
                <td style="padding:12px 16px; background:#fff5f3;">Optimised for throughput</td>
                <td style="padding:12px 16px; background:#f0faf5;"><b>Sub-second</b> reads &amp; writes</td>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:12px 16px; font-weight:600;">AI connectivity</td>
                <td style="padding:12px 16px; background:#fff5f3;">Unity Catalog</td>
                <td style="padding:12px 16px; background:#f0faf5;"><b>MCP Server</b> — native AI agent bridge</td>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:12px 16px; font-weight:600;">Vector Search</td>
                <td style="padding:12px 16px; background:#fff5f3;">Requires separate service</td>
                <td style="padding:12px 16px; background:#f0faf5;"><b>Built-in</b> — same platform, same data</td>
            </tr>
            <tr>
                <td style="padding:12px 16px; font-weight:600;">Primary output</td>
                <td style="padding:12px 16px; background:#fff5f3;">A report or dashboard</td>
                <td style="padding:12px 16px; background:#f0faf5;">A <b>live application</b> or bot</td>
            </tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)

    # ── See It In Action ────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### See It In Action: One Upload → Structured Data + RAG-Ready Index")
    st.markdown("""
    Upload an invoice and watch the full pipeline run end-to-end on **MongoDB Atlas** —
    Box AI extracts the fields, Claude validates and persists them **through the
    MongoDB MCP server** (every write surfaced as a native MCP tool call in the
    Anthropic Console), and LangChain chunks the document for semantic search.
    All in one platform, no glue code, no batch jobs.
    """)

    # Initialise step tracker
    if "demo_step" not in st.session_state:
        st.session_state.demo_step = 0

    # ── Render step cards (callable so we can update mid-stream) ────────────
    def _render_cards(container, active: int):
        with container:
            s1, s2, s3, s4, s5 = st.columns(5)
            cards = [
                (s1, BOX_LOGO_LG, 1, "Upload", "Upload invoice to Box", BOX_BLUE),
                (s2, CLAUDE_LOGO, 2, "Extract", "Claude + Box AI reads PDF", CLAUDE_ORANGE),
                (s3, MONGO_LOGO_LG, 3, "Store & Enrich", "Claude writes to MongoDB Atlas via MongoDB MCP", MONGO_GREEN),
                (s4, LANGCHAIN_LOGO, 4, "Chunk & Index", "LangChain chunks → MongoDB Vector Search", LANGCHAIN_GREEN),
                (s5, "📊", 5, "Live App", "Data is live instantly", MONGO_GREEN),
            ]
            for col, logo, num, title, desc, color in cards:
                if num == active:
                    border, bg, suffix = f"3px solid {color}", f"{color}12", " ⬅"
                elif num < active:
                    border, bg, suffix = f"2px solid {color}", f"{color}08", " ✓"
                else:
                    border, bg, suffix = f"2px solid {color}40", f"{color}05", ""
                with col:
                    st.markdown(f"""
                    <div style="border:{border}; border-radius:8px; padding:8px 10px; text-align:center;
                                height:100px; background:{bg};">
                        <div style="margin:3px 0;">{logo}</div>
                        <div style="font-weight:700; margin:3px 0; color:{color}; font-size:0.85em;">{num}. {title}{suffix}</div>
                        <div style="font-size:0.75em; color:#666;">{desc}</div>
                    </div>
                    """, unsafe_allow_html=True)

    card_placeholder = st.empty()
    current = st.session_state.demo_step
    _render_cards(card_placeholder, current)

    # ── Upload ───────────────────────────────────────────────────────────────
    stage = st.session_state.get("demo_pipeline_stage", "")

    if stage not in ("uploaded", "done"):
        st.markdown("")
        # ── Chunking strategy selector ───────────────────────────────────────
        # Lets the user pick how LangChain will split this document before the
        # pipeline runs. Selection persists in session state so each upload
        # uses the most recently chosen strategy. The "Compare Strategies"
        # panel under "🔍 Under the Hood" reads from these same keys.
        from chunk_and_embed import (
            DEFAULT_STRATEGY as _DEFAULT_CHUNK_STRATEGY,
            STRATEGIES as _CHUNK_STRATEGIES,
            CHUNK_SIZE as _DEFAULT_CHUNK_SIZE,
            CHUNK_OVERLAP as _DEFAULT_CHUNK_OVERLAP,
        )
        st.session_state.setdefault("chunk_strategy", _DEFAULT_CHUNK_STRATEGY)
        st.session_state.setdefault("chunk_size", _DEFAULT_CHUNK_SIZE)
        st.session_state.setdefault("chunk_overlap", _DEFAULT_CHUNK_OVERLAP)

        with st.expander("⚙️ Chunking strategy "
                         f"(currently: **{_CHUNK_STRATEGIES[st.session_state.chunk_strategy]['label']}**)",
                         expanded=False):
            strat_keys = list(_CHUNK_STRATEGIES.keys())
            strat_labels = [_CHUNK_STRATEGIES[k]["label"] for k in strat_keys]
            cur_idx = strat_keys.index(st.session_state.chunk_strategy)
            sel_label = st.selectbox(
                "LangChain text splitter",
                strat_labels,
                index=cur_idx,
                key="chunk_strategy_label",
                help="Choose the LangChain splitter used for this upload.",
            )
            st.session_state.chunk_strategy = strat_keys[strat_labels.index(sel_label)]
            meta = _CHUNK_STRATEGIES[st.session_state.chunk_strategy]
            st.caption(meta["description"])

            cs_col, co_col = st.columns(2)
            with cs_col:
                st.session_state.chunk_size = st.number_input(
                    f"Chunk size ({meta['size_unit']})",
                    min_value=100, max_value=4000,
                    value=int(st.session_state.chunk_size), step=50,
                    key="chunk_size_input",
                    disabled=not meta["supports_size"],
                    help=("Ignored — semantic chunker uses embedding similarity "
                          "to choose breakpoints.") if not meta["supports_size"] else None,
                )
            with co_col:
                st.session_state.chunk_overlap = st.number_input(
                    f"Chunk overlap ({meta['size_unit']})",
                    min_value=0, max_value=1000,
                    value=int(st.session_state.chunk_overlap), step=10,
                    key="chunk_overlap_input",
                    disabled=not meta["supports_overlap"],
                    help=("Ignored — semantic chunker breakpoints don't overlap.")
                          if not meta["supports_overlap"] else None,
                )

        uploaded_file = st.file_uploader(
            "Drop an invoice PDF",
            type=["pdf", "png", "jpg", "jpeg", "docx"],
            key="demo_invoice_upload",
            label_visibility="collapsed",
        )
        if uploaded_file:
            # Inject CSS to make the upload button Box blue
            st.markdown(f"""<style>
                div[data-testid="stButton"] > button {{
                    background-color: {BOX_BLUE} !important;
                    color: white !important; border: none !important;
                    font-weight: 600 !important;
                }}
                div[data-testid="stButton"] > button:hover {{
                    background-color: #004DA3 !important;
                    color: white !important;
                }}
            </style>""", unsafe_allow_html=True)
            if st.button("📦 Upload to Box & Run Pipeline", use_container_width=True):
                with st.spinner("Uploading to Box..."):
                    from box_extractor import get_box_client
                    from box_sdk_gen import UploadFileAttributes, UploadFileAttributesParentField
                    from box_sdk_gen.box.errors import BoxAPIError
                    import io, time as _time
                    box_client = get_box_client()
                    folder_id = os.environ.get("BOX_FOLDER_ID", "0")
                    file_bytes = uploaded_file.read()
                    file_stream = io.BytesIO(file_bytes)
                    orig_name = uploaded_file.name
                    try:
                        box_files = box_client.uploads.upload_file(
                            UploadFileAttributes(
                                name=orig_name,
                                parent=UploadFileAttributesParentField(id=folder_id),
                            ),
                            file_stream,
                        )
                    except BoxAPIError:
                        # File with same name exists — retry with timestamp
                        stem, dot, ext = orig_name.rpartition(".")
                        ts = _time.strftime("%Y%m%d_%H%M%S")
                        new_name = f"{stem}_{ts}.{ext}" if dot else f"{orig_name}_{ts}"
                        file_stream.seek(0)
                        box_files = box_client.uploads.upload_file(
                            UploadFileAttributes(
                                name=new_name,
                                parent=UploadFileAttributesParentField(id=folder_id),
                            ),
                            file_stream,
                        )
                    box_file = box_files.entries[0]
                    st.session_state.demo_file_id = box_file.id
                    st.session_state.demo_file_name = box_file.name
                    st.session_state.demo_step = 1
                    st.session_state.demo_pipeline_stage = "uploaded"
                st.rerun()

    # ── Agent run ────────────────────────────────────────────────────────────
    if stage == "uploaded":
        import json as _json
        import threading
        from agent import run_agent_streaming

        fid = st.session_state.demo_file_id
        fname = st.session_state.demo_file_name

        def _update_step(n):
            st.session_state.demo_step = n
            _render_cards(card_placeholder, n)

        # Card 2 = Claude (upload to Box is already done)
        _update_step(2)

        st.markdown("---")
        # Live status line that updates as the agent works
        status_placeholder = st.empty()
        status_placeholder.info("⏳ **Claude is thinking…** waiting for first tool call")
        log = st.container()

        # ── Prepare LangChain chunking — kicked off as soon as Box AI is ready ──
        # Newly-uploaded files take a few seconds to be indexed by Box AI. We launch
        # the chunking thread the moment the agent's first Box AI tool succeeds,
        # which proves the file is queryable. The thread then runs in parallel with
        # the rest of the agent's work (vendor lookup, upserts, etc.).
        chunk_state: dict = {"status": "pending", "thread": None}

        # Snapshot the strategy / size selections at thread-launch time. Reading
        # st.session_state from a worker thread is unsupported by Streamlit, so
        # we capture the values here on the main thread.
        _chunk_strategy = st.session_state.get("chunk_strategy", "recursive")
        _chunk_size = int(st.session_state.get("chunk_size", 500))
        _chunk_overlap = int(st.session_state.get("chunk_overlap", 100))

        def _run_chunking():
            try:
                from chunk_and_embed import chunk_and_store, get_box_file_text
                doc_text = get_box_file_text(fid)
                if doc_text and doc_text.strip():
                    chunk_state.update(chunk_and_store(
                        fid, fname, text=doc_text,
                        strategy=_chunk_strategy,
                        chunk_size=_chunk_size,
                        chunk_overlap=_chunk_overlap,
                    ))
                    chunk_state["status"] = "done"
                else:
                    chunk_state["status"] = "empty"
            except Exception as exc:
                chunk_state["status"] = "error"
                chunk_state["error"] = str(exc)

        def _start_chunk_thread():
            if chunk_state["thread"] is not None:
                return
            chunk_state["status"] = "running"
            t = threading.Thread(target=_run_chunking, daemon=True)
            chunk_state["thread"] = t
            t.start()
            from chunk_and_embed import STRATEGIES as _STRATS
            _strat_label = _STRATS.get(_chunk_strategy, {}).get("label", _chunk_strategy)
            with log:
                st.markdown(
                    f'<div style="border-left:3px solid {LANGCHAIN_GREEN}; padding:6px 12px; margin:4px 0; font-size:0.9em;">'
                    f'{LANGCHAIN_LOGO} 🦜 LangChain started chunking in parallel '
                    f'(strategy: <b>{_strat_label}</b>)…</div>',
                    unsafe_allow_html=True,
                )

        # Map tools to step numbers and labels
        TOOL_STEP = {
            "extract_invoice_from_box": (2, "Box AI extracting invoice…"),
            "search_similar_vendors":   (3, "Searching vendor memory…"),
            "find_vendor":              (3, "Looking up vendor…"),
            "insert_vendor":            (3, "Saving vendor to Atlas…"),
            "save_invoice":             (3, "Storing invoice in Atlas…"),
            "mcp:mongodb.count":        (3, "Verifying write via MongoDB MCP…"),
            "mcp:mongodb.find":         (3, "Querying MongoDB via MCP…"),
            "mcp:mongodb.aggregate":    (3, "Aggregating via MongoDB MCP…"),
        }

        # Track tools whose `tool_call` event has fired but `tool_result` hasn't.
        # If a second tool starts before the first completes, Claude asked for
        # them in a single turn → render a "running in parallel" banner so the
        # demo audience sees the concurrency.
        active_tools: dict[str, str] = {}   # tool name → short label
        parallel_banner_emitted = False     # one banner per parallel batch

        def _refresh_status_banner():
            if not active_tools:
                return
            if len(active_tools) == 1:
                name, label = next(iter(active_tools.items()))
                status_placeholder.info(f"🔧 **{name}** — {label}")
            else:
                names = " + ".join(f"**{n}**" for n in active_tools)
                status_placeholder.info(
                    f"⚡ Running {len(active_tools)} tools in parallel: {names}"
                )

        for event in run_agent_streaming(fid, fname):

            if event["type"] == "session_created":
                sid = event.get("session_id", "")
                url = event.get("url", "")
                with log:
                    st.markdown(
                        f'<div style="border-left:3px solid #D97757; padding:6px 12px; margin:4px 0; font-size:0.9em;">'
                        f'🤖 Claude managed-agent session <code>{sid}</code> created — '
                        f'<a href="{url}" target="_blank">view live in Console ↗</a></div>',
                        unsafe_allow_html=True,
                    )

            elif event["type"] == "tool_call":
                tool = event["name"]
                step_num, label = TOOL_STEP.get(tool, (2, "Claude is reasoning…"))
                _update_step(step_num)
                active_tools[tool] = label
                # When the second concurrent tool fires, drop a single banner
                # row into the log so the parallelism is visible after the
                # status placeholder moves on.
                if len(active_tools) >= 2 and not parallel_banner_emitted:
                    with log:
                        names_html = " + ".join(
                            f"<code>{n}</code>" for n in active_tools
                        )
                        st.markdown(
                            f'<div style="border-left:3px solid {CLAUDE_ORANGE}; '
                            f'padding:6px 12px; margin:4px 0; font-size:0.9em;">'
                            f'⚡ Claude dispatched {len(active_tools)} tools in '
                            f'parallel: {names_html}</div>',
                            unsafe_allow_html=True,
                        )
                    parallel_banner_emitted = True
                _refresh_status_banner()

            elif event["type"] == "tool_result":
                tool = event["name"]
                result = event["result"]
                active_tools.pop(tool, None)
                if not active_tools:
                    parallel_banner_emitted = False

                with log:
                    if tool == "extract_invoice_from_box":
                        st.session_state.demo_extracted = result
                        _update_step(2)
                        v = result.get("vendor_name", "—")
                        amt = result.get("total_amount", "—")
                        cur = result.get("currency", "")
                        st.markdown(f'<div style="border-left:3px solid {BOX_BLUE}; padding:6px 12px; margin:4px 0; font-size:0.9em;">{BOX_LOGO} ✅ Extracted — <b>{v}</b> · {cur} {amt}</div>', unsafe_allow_html=True)

                    elif tool == "search_similar_vendors":
                        n = len(result) if result else 0
                        if n:
                            top_score = float((result[0] or {}).get("score") or 0)
                            txt = f"Found {n} similar vendor{'s' if n != 1 else ''} (top score {top_score:.2f})"
                        else:
                            txt = "No similar vendors above relevance threshold"
                        st.markdown(f'<div style="border-left:3px solid {MONGO_GREEN}; padding:6px 12px; margin:4px 0; font-size:0.9em;">{MONGO_LOGO} ✅ {txt}</div>', unsafe_allow_html=True)
                        if n:
                            with st.expander("🔎 View vendor matches", expanded=False):
                                st.json(result)

                    elif tool == "find_vendor":
                        txt = "Vendor exists" if result else "New vendor"
                        st.markdown(f'<div style="border-left:3px solid {MONGO_GREEN}; padding:6px 12px; margin:4px 0; font-size:0.9em;">{MONGO_LOGO} ✅ {txt}</div>', unsafe_allow_html=True)

                    elif tool == "insert_vendor":
                        st.markdown(f'<div style="border-left:3px solid {MONGO_GREEN}; padding:6px 12px; margin:4px 0; font-size:0.9em;">{MONGO_LOGO} ✅ Vendor saved + auto-embedded</div>', unsafe_allow_html=True)

                    elif tool == "save_invoice":
                        st.markdown(f'<div style="border-left:3px solid {MONGO_GREEN}; padding:6px 12px; margin:4px 0; font-size:0.9em;">{MONGO_LOGO} ✅ Invoice stored</div>', unsafe_allow_html=True)

                # Box AI has now successfully indexed the file — safe to start
                # LangChain chunking in parallel with the rest of the agent's work.
                if tool == "extract_invoice_from_box":
                    _start_chunk_thread()

                if active_tools:
                    # Other parallel tools are still in flight — keep the
                    # parallelism visible instead of overwriting with a
                    # single-tool "done" message.
                    _refresh_status_banner()
                else:
                    status_placeholder.info(f"✅ **{tool}** done — Claude is thinking…")

            elif event["type"] == "summary":
                st.session_state.demo_summary = event["text"]

        # ── Wait for parallel LangChain chunking to finish ───────────────────
        # If the agent never produced an extract event (rare), kick off chunking
        # now as a fallback so the demo always has chunks to query.
        if chunk_state["thread"] is None:
            _start_chunk_thread()

        _update_step(4)
        status_placeholder.info("🦜 **LangChain** — finalising parallel chunking + indexing…")
        chunk_state["thread"].join(timeout=180)

        with log:
            status = chunk_state.get("status")
            if status == "done":
                n_chunks = chunk_state.get("total_chunks", 0)
                _used_strat = chunk_state.get("chunk_strategy", _chunk_strategy)
                from chunk_and_embed import STRATEGIES as _STRATS_DONE
                _used_label = _STRATS_DONE.get(_used_strat, {}).get("label", _used_strat)
                st.markdown(
                    f'<div style="border-left:3px solid {LANGCHAIN_GREEN}; padding:6px 12px; margin:4px 0; font-size:0.9em;">'
                    f'{LANGCHAIN_LOGO} ✅ LangChain (<b>{_used_label}</b>) split into <b>{n_chunks} chunks</b> → '
                    f'embedded with <b>MongoDB Voyage AI</b> → indexed in MongoDB Atlas (ran in parallel with Claude)</div>',
                    unsafe_allow_html=True,
                )
                st.session_state.demo_chunks = n_chunks
            elif status == "empty":
                st.markdown(
                    f'<div style="border-left:3px solid {LANGCHAIN_GREEN}; padding:6px 12px; margin:4px 0; font-size:0.9em;">'
                    f'{LANGCHAIN_LOGO} ⚠️ No text content extracted — chunking skipped</div>',
                    unsafe_allow_html=True,
                )
                st.session_state.demo_chunks = 0
            else:
                err = chunk_state.get("error", "still running")
                st.markdown(
                    f'<div style="border-left:3px solid {LANGCHAIN_GREEN}; padding:6px 12px; margin:4px 0; font-size:0.9em;">'
                    f'{LANGCHAIN_LOGO} ⚠️ Chunking skipped: {err}</div>',
                    unsafe_allow_html=True,
                )
                st.session_state.demo_chunks = 0

        status_placeholder.success("✅ **Pipeline complete!**")
        # Done — select Live App card
        st.session_state.demo_step = 5
        st.session_state.demo_pipeline_stage = "done"
        st.rerun()

    # ── Done state ───────────────────────────────────────────────────────────
    if stage == "done":
        st.markdown("---")
        # Structured summary with correct colors per section
        extracted = st.session_state.get("demo_extracted", {})
        v_name = extracted.get("vendor_name", "—")
        inv_num = extracted.get("invoice_number", "—")
        amt = extracted.get("total_amount", "—")
        cur = extracted.get("currency", "")
        due = extracted.get("due_date", "—")

        st.markdown(f'<div style="border-left:3px solid {BOX_BLUE}; padding:6px 12px; margin:5px 0; font-size:0.9em;">{BOX_LOGO} <b>{inv_num}</b> — {v_name} · {cur} {amt} · Due: {due}</div>', unsafe_allow_html=True)
        st.markdown(f"""<div style="border-left:3px solid {CLAUDE_ORANGE}; padding:10px 14px; margin:5px 0; font-size:0.9em;">
            {CLAUDE_LOGO} <b>Claude orchestrated</b> extraction → vendor check → storage autonomously<br>
            <div style="margin-top:8px; padding:6px 10px; background:{CLAUDE_ORANGE}10; border-radius:6px; font-size:0.85em;">
                📍 <b>See Claude's reasoning:</b> Check the tool calls above ↑ — each ✅ line is a real-time
                tool call Claude made autonomously.<br>
                🔗 <b>API logs:</b> <a href="https://platform.claude.com" target="_blank" style="color:{CLAUDE_ORANGE}; font-weight:700;">platform.claude.com ↗</a> → <b>Logs</b> to see the full request/response trace.
            </div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""<div style="border-left:3px solid {MONGO_GREEN}; padding:10px 14px; margin:5px 0; font-size:0.9em;">
            {MONGO_LOGO} <b>MongoDB Atlas</b> persisted everything in one round-trip:
            <ul style="margin:6px 0 0 0; padding-left:22px;">
                <li>🏢 <b>Vendor</b> inserted into <code>vendors</code> collection</li>
                <li>🧬 <b>Voyage AI</b> auto-embedded the vendor profile (1024-dim vector, no separate pipeline)</li>
                <li>📄 <b>Invoice</b> stored in <code>invoices</code> collection, linked to the vendor</li>
                <li>🔎 <b>Atlas Vector Search</b> index updated — vendor is now semantically searchable</li>
            </ul>
        </div>""", unsafe_allow_html=True)
        n_chunks = st.session_state.get("demo_chunks", 0)
        if n_chunks:
            chunk_state = st.session_state.get("chunk_thread_state", {}) or {}
            _used_strat = chunk_state.get("chunk_strategy", "recursive")
            from chunk_and_embed import STRATEGIES as _STRATS_SUM
            _used_label = _STRATS_SUM.get(_used_strat, {}).get("label", _used_strat)
            st.markdown(f"""<div style="border-left:3px solid {LANGCHAIN_GREEN}; padding:10px 14px; margin:5px 0; font-size:0.9em;">
                {LANGCHAIN_LOGO} <b>LangChain</b> ran the unstructured-document pipeline in parallel:
                <ul style="margin:6px 0 0 0; padding-left:22px;">
                    <li>✂️ Split text using <b>{_used_label}</b> → <b>{n_chunks} chunks</b></li>
                    <li>🧬 <b>Voyage AI</b> embedded each chunk (auto-embedded via <code>langchain-mongodb</code>)</li>
                    <li>🗂️ Stored in <code>document_chunks</code> collection &amp; indexed in Atlas Vector Search</li>
                </ul>
            </div>""", unsafe_allow_html=True)

        st.markdown("")
        live_cols = st.columns(3)
        with live_cols[0]:
            st.metric("📄 Invoices", inv_col.count_documents(INV_FILTER))
        with live_cols[1]:
            st.metric("🏢 Vendors", ven_col.count_documents({}))
        with live_cols[2]:
            pipeline_agg = [INV_MATCH_STAGE,
                            {"$group": {"_id": None, "total": {"$sum": "$total_amount"}}}]
            agg_result = list(inv_col.aggregate(pipeline_agg))
            total_amt = agg_result[0]["total"] if agg_result else 0
            st.metric("💰 Total", f"${total_amt:,.2f}")

        if st.button("🔄 Process Another"):
            st.session_state.demo_step = 0
            st.session_state.demo_pipeline_stage = "idle"
            for key in ("demo_file_id", "demo_file_name", "demo_extracted", "demo_summary", "demo_chunks"):
                st.session_state.pop(key, None)
            st.rerun()

    st.markdown("""
    <div style="background:#f0faf5; border-left:4px solid #00684A; padding:14px 18px; border-radius:6px; margin:16px 0;">
        <b>What Atlas handles for you:</b>
        <ul style="margin:8px 0 0 0; padding-left:22px;">
            <li>Schema flexibility (no migrations)</li>
            <li>Vector Search (no separate vector DB)</li>
            <li>Voyage AI embeddings (no separate embeddings provider)</li>
            <li>Agent chat memory (no separate state store)</li>
            <li>MCP Server (no custom driver code)</li>
            <li>Real-time triggers (no batch scheduling)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # ── End-to-End Flow ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### End-to-End Flow")
    st.caption(
        "Two stages, mirroring the tab layout above. **Stage 1 — Ingest** "
        "(what you see in *See It Live*) lands every document in Atlas. "
        "**Stage 2 — Inspect & Ask** is what you do with everything Atlas stored: "
        "fraud audit (*AP Control Tower*) and natural-language Q&A (*Ask Your Documents*)."
    )

    def _step_row(num, logo, title, desc, color):
        """Render a numbered step as a full-width horizontal bar."""
        st.markdown(
            f'<div style="display:flex; align-items:center; gap:14px; '
            f'border-left:4px solid {color}; background:{color}08; '
            f'border-radius:0 8px 8px 0; padding:12px 18px; margin:0;">'
            f'<div style="min-width:36px; height:36px; border-radius:50%; '
            f'background:{color}; color:white; font-weight:800; font-size:1em; '
            f'display:flex; align-items:center; justify-content:center;">{num}</div>'
            f'<div style="min-width:40px;">{logo}</div>'
            f'<div>'
            f'<div style="font-weight:700; font-size:0.9em; color:#111;">{title}</div>'
            f'<div style="font-size:0.78em; color:#555;">{desc}</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    def _step_row_plain(num, emoji, title, desc, color="#777"):
        """Render a numbered step without a branded logo."""
        st.markdown(
            f'<div style="display:flex; align-items:center; gap:14px; '
            f'border-left:4px solid {color}; background:{color}08; '
            f'border-radius:0 8px 8px 0; padding:12px 18px; margin:0;">'
            f'<div style="min-width:36px; height:36px; border-radius:50%; '
            f'background:{color}; color:white; font-weight:800; font-size:1em; '
            f'display:flex; align-items:center; justify-content:center;">{num}</div>'
            f'<div style="font-size:1.5em; min-width:40px; text-align:center;">{emoji}</div>'
            f'<div>'
            f'<div style="font-weight:700; font-size:0.9em; color:#111;">{title}</div>'
            f'<div style="font-size:0.78em; color:#555;">{desc}</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    _down = (
        '<div style="text-align:left; margin-left:22px; line-height:1;">'
        '<span style="color:#ccc; font-size:1.3em;">↓</span></div>'
    )

    # ── STAGE 1 banner ──
    st.markdown(
        f'<div style="background:{BOX_BLUE}; color:white; padding:10px 16px; '
        f'border-radius:6px; margin:14px 0 10px 0; font-weight:700; font-size:0.9em; '
        f'letter-spacing:0.08em;">'
        f'🛫 STAGE 1 — INGEST &nbsp;'
        f'<span style="font-weight:400; font-size:0.85em; opacity:0.85;">'
        f'land every document in Atlas (matches the *See It Live* tab)</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── UPLOAD PIPELINE ──
    st.markdown(
        '<div style="font-weight:700; font-size:0.85em; color:#888; text-transform:uppercase; '
        'letter-spacing:1.5px; margin-bottom:6px; margin-top:4px;">Upload Pipeline</div>',
        unsafe_allow_html=True,
    )

    # Step 1 — Box upload
    _step_row("1", BOX_LOGO, "Box — Document Uploaded",
              "Invoice PDF lands in a governed Box folder", BOX_BLUE)
    st.markdown(_down, unsafe_allow_html=True)

    # Step 2 — Source of truth: Box document text
    _step_row("2", BOX_LOGO, "Box — Document Available",
              "Same source document fans out to two parallel paths below", BOX_BLUE)

    # Visual fork — single arrow splits into two
    st.markdown(
        '<div style="display:flex; justify-content:center; align-items:center; margin:6px 0 0 0;">'
        '<div style="font-size:1.4em; color:#bbb;">⤵   ⤴</div>'
        '</div>'
        '<div style="text-align:center; font-size:0.75em; color:#888; '
        'text-transform:uppercase; letter-spacing:1px; margin:2px 0 8px 0;">'
        '↓ Two paths run in parallel ↓</div>',
        unsafe_allow_html=True,
    )

    # ── Two parallel columns: Structured (Claude) vs Unstructured (LangChain) ──
    pcol_a, pcol_gap, pcol_b = st.columns([10, 1, 10])

    with pcol_a:
        st.markdown(
            f'<div style="font-weight:700; font-size:0.78em; color:{CLAUDE_ORANGE}; '
            f'text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;">'
            f'Path A — Structured Data</div>',
            unsafe_allow_html=True,
        )
        _step_row("3A", BOX_LOGO, "Box AI Extract",
                  "Gemini 2.5 Pro → structured JSON fields", BOX_BLUE)
        st.markdown(_down, unsafe_allow_html=True)
        _step_row("4A", CLAUDE_LOGO, "Claude Agent",
                  "Validates fields and resolves vendor via Atlas Vector Search "
                  "(vendor-memory lookup)", CLAUDE_ORANGE)
        st.markdown(_down, unsafe_allow_html=True)
        _step_row("5A", MONGO_LOGO, "MongoDB MCP → Atlas",
                  "Claude calls the MongoDB MCP server to persist the vendor + invoice "
                  "and verify the write — every call visible in the Anthropic Console",
                  MONGO_GREEN)

    with pcol_gap:
        st.markdown(
            '<div style="height:100%; border-left:2px dashed #ddd; '
            'margin:10px auto; min-height:280px;"></div>',
            unsafe_allow_html=True,
        )

    with pcol_b:
        st.markdown(
            f'<div style="font-weight:700; font-size:0.78em; color:{LANGCHAIN_GREEN}; '
            f'text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;">'
            f'Path B — Unstructured Data (RAG)</div>',
            unsafe_allow_html=True,
        )
        _step_row("3B", LANGCHAIN_LOGO, "LangChain — Chunk",
                  "Full document text split into overlapping chunks", LANGCHAIN_GREEN)
        st.markdown(_down, unsafe_allow_html=True)
        _step_row("4B", MONGO_LOGO, "MongoDB Voyage AI — Embed",
                  "Each chunk → 1024-dim vector via voyage-3-large (Voyage AI is a MongoDB company)", MONGO_GREEN)
        st.markdown(_down, unsafe_allow_html=True)
        _step_row("5B", MONGO_LOGO, "Atlas Vector Search — Index",
                  "Chunks + vectors indexed for semantic retrieval", MONGO_GREEN)

    # Converge marker
    st.markdown(
        '<div style="text-align:center; font-size:1.4em; color:#bbb; margin:8px 0 0 0;">⤵   ⤴</div>'
        '<div style="text-align:center; font-size:0.75em; color:#888; '
        'text-transform:uppercase; letter-spacing:1px; margin:2px 0 0 0;">'
        'Both paths land in MongoDB Atlas</div>',
        unsafe_allow_html=True,
    )

    # ── Divider ──
    st.markdown(
        '<div style="border-top:2px dashed #ddd; margin:20px 0 12px 0;"></div>',
        unsafe_allow_html=True,
    )

    # ── STAGE 2 banner ──
    st.markdown(
        f'<div style="background:{MONGO_GREEN}; color:white; padding:10px 16px; '
        f'border-radius:6px; margin:6px 0 10px 0; font-weight:700; font-size:0.9em; '
        f'letter-spacing:0.08em;">'
        f'🔍 STAGE 2 — INSPECT &amp; ASK &nbsp;'
        f'<span style="font-weight:400; font-size:0.85em; opacity:0.85;">'
        f'what you do with everything Atlas stored — two read patterns in parallel</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Two parallel columns: AP Control Tower (fraud audit) vs Ask Your Documents (RAG) ──
    qcol_a, qcol_gap, qcol_b = st.columns([10, 1, 10])

    with qcol_a:
        st.markdown(
            f'<div style="font-weight:700; font-size:0.78em; color:{CLAUDE_ORANGE}; '
            f'text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;">'
            f'🛡️ AP Control Tower — Fraud Audit</div>',
            unsafe_allow_html=True,
        )
        _step_row_plain("1", "📥", "Invoice ready for audit",
                        "Triggered on save or run on-demand from the tab", "#555")
        st.markdown(_down, unsafe_allow_html=True)
        _step_row_plain("2", "🦜", "LangGraph — fan-out to 4 specialists",
                        "3-Way Match · Duplicate · Vendor Reputation · Price Anomaly "
                        "(runs in parallel — each reads context via MongoDB MCP)",
                        CLAUDE_ORANGE)
        st.markdown(_down, unsafe_allow_html=True)
        _step_row("3", CLAUDE_LOGO, "Claude Risk Supervisor",
                  "Reads all 4 reports → Approve / Hold / Block + plain-English summary",
                  CLAUDE_ORANGE)
        st.markdown(_down, unsafe_allow_html=True)
        _step_row("4", MONGO_LOGO, "MongoDB MCP → Atlas — Verdict + audit trail",
                  "match_results (verdict, risk, signals) + fraud_audit (narrative) "
                  "persisted through the MongoDB MCP server",
                  MONGO_GREEN)

    with qcol_gap:
        st.markdown(
            '<div style="height:100%; border-left:2px dashed #ddd; '
            'margin:10px auto; min-height:280px;"></div>',
            unsafe_allow_html=True,
        )

    with qcol_b:
        st.markdown(
            f'<div style="font-weight:700; font-size:0.78em; color:{LANGCHAIN_GREEN}; '
            f'text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;">'
            f'💬 Ask Your Documents — Grounded Q&amp;A</div>',
            unsafe_allow_html=True,
        )
        _step_row_plain("A", "💬", "User asks a question",
                        "Natural language — e.g. \"Which invoices mention Kubernetes?\"", "#555")
        st.markdown(_down, unsafe_allow_html=True)
        _step_row("B", MONGO_LOGO, "MongoDB Atlas Vector Search",
                  "Finds the most relevant document chunks by semantic similarity",
                  MONGO_GREEN)
        st.markdown(_down, unsafe_allow_html=True)
        _step_row("C", CLAUDE_LOGO, "Claude — answer with context",
                  "Reads the retrieved chunks and composes a grounded answer",
                  CLAUDE_ORANGE)
        st.markdown(_down, unsafe_allow_html=True)
        _step_row_plain("D", "✅", "Grounded answer",
                        "Response backed by your actual documents — not hallucinations",
                        "#2e7d32")

    # ── Three Pillars ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### What MongoDB Brings to the Table")

    pillars = [
        ("📄", "Schema Flexibility",
         "Invoices are messy — Vendor A has \"VAT ID\", "
         "Vendor B has \"Tax Number\". MongoDB's JSON model stores this "
         "<b>polymorphic data natively</b>."),
        ("🧠", "Agentic Memory",
         "The agent uses <b>Vector Search</b> to ask: "
         "<i>\"Have I seen this vendor before? Did their price jump 20%?\"</i> "
         "MongoDB is both the <b>system of record</b> and the <b>vector store</b>."),
        ("🔌", "MCP = Zero-code analytics",
         "The MongoDB MCP Server lets Claude (or any agent) call "
         "<code>find</code>, <code>aggregate</code>, <code>collection-schema</code> "
         "as natural tool calls — the same protocol Claude Desktop and Cursor use. "
         "Used here for read-only inspection; writes go through the PyMongo driver."),
    ]

    pillar_cols = st.columns(3)
    for col, (icon, title, body) in zip(pillar_cols, pillars):
        col.markdown(
            f"""<div style='background:#E8F6EC; border-radius:6px;
                            padding:12px 16px 10px 16px; height:130px;
                            display:flex; flex-direction:column; gap:6px;
                            box-sizing:border-box; overflow:hidden;'>
                <div style='font-weight:700; font-size:0.95em; color:#0E5132;'>
                    {icon} {title}
                </div>
                <div style='font-size:0.90em; color:#1F2937; line-height:1.45;
                            flex:1; overflow:hidden;'>
                    {body}
                </div>
            </div>""",
            unsafe_allow_html=True,
        )

# ── "Under the Hood" intro (shown once, above all the deep-dive expanders) ──
with tab_under:
    st.markdown("# 🔍 Under the Hood")
    st.markdown(
        "<p style='font-size:0.95em; color:#555; margin-top:-10px;'>"
        "Optional deep-dives into the components that power the demo. "
        "Expand any section to drill into the technical details.</p>",
        unsafe_allow_html=True,
    )

# ── Under the Hood › Box AI → Claude Agent ─────────────────────────────────
with tab2, st.expander("🤖 Box AI Extract → Claude Agent", expanded=False):
    st.caption("How the Claude Agent autonomously processes an invoice from Box")

    st.markdown("""
    When an invoice PDF is uploaded to Box, the Claude Agent **autonomously**:
    1. Calls **Box AI Enhanced Extract** (Gemini 2.5 Pro) to read the invoice
    2. Gets back structured JSON — vendor, amounts, dates, line items
    3. Checks **MongoDB Atlas Vector Search** — *"Is this a known vendor?"*
    4. Stores the invoice + auto-embeds the vendor in MongoDB Atlas
    """)

    st.markdown("---")
    st.markdown("### What Box AI Extract Returns")
    st.markdown("The agent asks Box AI to extract these fields from any invoice PDF:")

    sample = list(inv_col.find(INV_FILTER, {"_id": 0, "embedding": 0, "box_file_id": 0, "_created_at": 0, "_updated_at": 0, "doc_type": 0}).limit(1))
    if sample:
        st.json(sample[0])
    else:
        st.info("No invoices in the database yet.")

    st.markdown("---")
    st.markdown("### The Agent's System Prompt")
    st.code("""
You are an Accounts Payable Agent. When a file is sent to you from Box:
1. Use Box AI to extract the Vendor Name, Total Amount, and Due Date.
2. Use MongoDB vector search to check if this vendor exists.
3. If the vendor is new, create a vendor profile with an embedding.
4. Upsert the invoice into the invoices collection.
5. Return a plain-English summary of what you did.
    """, language="text")

    with st.expander("🔧 View Claude Agent Tool Definitions"):
        st.code("""
tools = [
    "extract_invoice_from_box"   → Box AI Enhanced Extract (Gemini 2.5 Pro)
    "find_vendor"                → Check if vendor exists in MongoDB
    "search_similar_vendors"     → Vector search for semantically similar vendors
    "insert_vendor"              → Insert new vendor profile + embedding
    "save_invoice"               → Store structured invoice in MongoDB
]
        """, language="python")

# ── Under the Hood › AI-Driven Search ──────────────────────────────────────
with tab3, st.expander("🧠 AI-Driven Search (Vector Search)", expanded=False):
    st.caption("Embed Box content chunks in MongoDB for semantic similarity matching alongside full-text and filtered queries")

    st.markdown("""
    > **The integration superpower.** When a new document arrives in Box, MongoDB Atlas
    > doesn't just store it — it **embeds and indexes** the content for semantic search.
    > The AI agent can ask: *"Have I seen a vendor **like** this before?"*
    >
    > MongoDB is both the **system of record** AND the **vector store** — no separate
    > vector DB needed, reducing cost and complexity.
    """)

    # Embedding pipeline visualization
    st.markdown("---")
    st.markdown("### How Auto-Embedding Works")
    emb1, emb2, emb3 = st.columns(3)
    with emb1:
        st.markdown(f"""<div class="tool-card tool-card-mongo">
            {MONGO_LOGO} <b>Vendor Inserted</b><br>
            <small>Claude calls <code>insert_vendor</code> — auto-embedded by Voyage AI</small>
        </div>""", unsafe_allow_html=True)
    with emb2:
        st.markdown(f"""<div class="tool-card tool-card-voyage">
            {VOYAGE_LOGO} <b>Auto-Embedding</b><br>
            <small><code>voyage-3-large</code> generates 1024-dim vector from vendor profile text<br>
            <i>Voyage AI — a MongoDB company</i></small>
        </div>""", unsafe_allow_html=True)
    with emb3:
        st.markdown(f"""<div class="tool-card tool-card-mongo">
            {MONGO_LOGO} <b>Vector Stored</b><br>
            <small>Embedding saved alongside document — same collection, zero ETL</small>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Try It: Semantic Vendor Search")
    st.markdown("Type a natural-language description and watch MongoDB find semantically similar vendors across **32 vendor profiles** in different industries and countries.")

    col_input, col_examples = st.columns([2, 1])
    with col_input:
        query = st.text_input(
            "Search query",
            placeholder="e.g. 'AI company that does machine learning in California'",
        )
        limit = st.slider("Max results", 1, 10, 5)

    with col_examples:
        st.markdown("**Try these scenarios:**")
        examples = [
            ("🔬 AI and machine learning", "AI machine learning company"),
            ("🏥 Healthcare technology", "healthcare medical tech company"),
            ("🌍 International companies", "company in Europe or Asia"),
            ("🎨 Creative and design", "design agency creative branding"),
            ("🔒 Security and compliance", "cybersecurity compliance audit"),
            ("☁️ Cloud infrastructure", "cloud computing AWS migration"),
        ]
        for label, ex in examples:
            if st.button(label, key=f"ex_{ex}"):
                query = ex

    if query:
        with st.spinner("🔮 MongoDB Voyage AI embedding query → Atlas Vector Search..."):
            from mongo_client import search_similar_vendors
            results = search_similar_vendors(query, limit)

        if results:
            st.success(f"Found **{len(results)}** semantically matching vendors")
            for i, r in enumerate(results, 1):
                score = r.get("score", 0)
                if score >= 0.8:
                    bar_color = "🟢"
                elif score >= 0.5:
                    bar_color = "🟡"
                else:
                    bar_color = "🔴"

                with st.container():
                    c1, c2 = st.columns([3, 1])
                    with c1:
                        st.markdown(f"### {i}. {r.get('vendor_name', 'Unknown')}")
                        st.markdown(f"📍 {r.get('vendor_address', 'N/A')}")
                        if r.get("industry"):
                            st.markdown(f"🏭 **Industry:** {r['industry']}")
                        if r.get("services"):
                            st.markdown(f"🛠️ **Services:** {r['services']}")
                    with c2:
                        st.markdown(f"### {bar_color} {score:.4f}")
                        st.caption("Cosine similarity")
                    st.markdown("---")
        else:
            st.warning("No results found. Run `python setup_vector_index.py` to create the index.")
    else:
        st.info("👆 Enter a description to find semantically similar vendors.")

    # Show what the agent does with this
    st.markdown("---")
    st.markdown("### How the Agent Uses This")
    st.markdown("""
    When the Claude agent processes a new invoice from **Acme Corporation**, it runs:
    """)
    st.code("""
# Agent's internal reasoning:
# "I see vendor 'Acme Corporation'. Let me check if I know them..."

results = search_similar_vendors("Acme Corporation cloud consulting San Francisco")

# Result: Score 0.95 → "I've seen this vendor before. Their last invoice
#          was $12,000. This one is $45,000 — that's a 275% increase.
#          I should flag this for review."
    """, language="python")
    st.markdown("""
    > 💡 **This is the Box + MongoDB edge.** Box governs the content. MongoDB embeds it,
    > indexes it, and makes it searchable — all in one platform, with no separate vector DB.
    """)


# ── Under the Hood › MCP Server ────────────────────────────────────────────
with tab4, st.expander("🔌 MongoDB MCP Server", expanded=False):
    st.caption("See how the MongoDB MCP Server simplifies every database operation to a single tool call")

    st.markdown("""
    > **No drivers. No boilerplate. Just tell the MCP server what you need.**
    > The MongoDB MCP Server turns complex database operations into simple,
    > declarative tool calls — the same way Claude Desktop, VS Code, and Cursor talk to databases.
    """)

    DB_NAME = os.environ.get("MONGO_DB_NAME", "box_invoices")

    # ── Pre-built demo scenarios ─────────────────────────────────────────────
    DEMOS = {
        "📋 List all collections": {
            "tool": "list-collections",
            "args": {"database": DB_NAME},
            "description": "Discover what data exists — one call, no connection code needed.",
        },
        "🔍 Find invoices by vendor": {
            "tool": "find",
            "args": {
                "collection": AP_DOCUMENTS_COLLECTION,
                "database": DB_NAME,
                "filter": {"doc_type": DOC_TYPE_INVOICE, "vendor_name": "Acme Corporation"},
                "projection": {"_id": 0, "invoice_number": 1, "total_amount": 1, "invoice_date": 1, "vendor_name": 1},
                "limit": 5,
            },
            "description": "Query invoices with a filter — the MCP server handles connection, auth, and serialisation.",
        },
        "📊 Aggregate: spend per vendor": {
            "tool": "aggregate",
            "args": {
                "collection": AP_DOCUMENTS_COLLECTION,
                "database": DB_NAME,
                "pipeline": [
                    {"$match": {"doc_type": DOC_TYPE_INVOICE}},
                    {"$group": {"_id": "$vendor_name", "total_spend": {"$sum": "$total_amount"}, "invoice_count": {"$sum": 1}}},
                    {"$sort": {"total_spend": -1}},
                    {"$limit": 10},
                ],
            },
            "description": "Aggregation pipelines work too — group, sort, and limit in one call.",
        },
        "📐 Get collection schema": {
            "tool": "collection-schema",
            "args": {"collection": "vendors", "database": DB_NAME},
            "description": "Inspect the shape of your data — useful for AI agents to understand what fields exist.",
        },
        "🔢 Count documents": {
            "tool": "count",
            "args": {"collection": AP_DOCUMENTS_COLLECTION, "database": DB_NAME,
                     "query": {"doc_type": DOC_TYPE_INVOICE}},
            "description": "Simple count — no boilerplate, no driver setup.",
        },
        "📇 Get collection indexes": {
            "tool": "collection-indexes",
            "args": {"collection": "vendors", "database": DB_NAME},
            "description": "See what indexes exist, including the vector search index.",
        },
    }

    selected_demo = st.selectbox("Choose an operation", list(DEMOS.keys()))
    demo = DEMOS[selected_demo]

    st.info(f"💡 {demo['description']}")

    # Show the MCP request
    col_req, col_res = st.columns(2)

    with col_req:
        st.subheader("📤 MCP Tool Call")
        mcp_request = {"tool": demo["tool"], "arguments": demo["args"]}
        st.code(
            f'session.call_tool(\n'
            f'    "{demo["tool"]}",\n'
            f'    {json.dumps(demo["args"], indent=4)}\n'
            f')',
            language="python",
        )
        st.caption("☝️ This is the **entire** code. No driver, no connection string, no serialisation.")

    with col_res:
        st.subheader("📥 Response")
        if st.button("▶️ Execute", type="primary", key="mcp_exec"):
            with st.spinner(f"Calling MCP tool `{demo['tool']}`..."):
                try:
                    from mcp_mongo import call_tool_sync
                    result = call_tool_sync(demo["tool"], demo["args"])
                    try:
                        import re as _re
                        json_match = _re.search(r'[\[{].*[}\]]', result, _re.DOTALL)
                        if json_match:
                            st.json(json.loads(json_match.group()))
                        else:
                            st.code(result, language="json")
                    except (json.JSONDecodeError, AttributeError):
                        st.code(result)
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.caption("👈 Click **Execute** to run this operation via MCP")

    # ── Comparison: MCP vs Traditional ───────────────────────────────────────
    st.markdown("---")
    with st.expander("⚡ MCP vs Traditional Driver Code — Side by Side"):
        cmp1, cmp2 = st.columns(2)
        with cmp1:
            st.markdown("#### 🔌 With MCP Server")
            st.code("""
# That's it. Seriously.
result = session.call_tool("find", {
    "collection": "invoices",
    "database": "box_invoices",
    "filter": {"vendor_name": "Acme"}
})
            """, language="python")
        with cmp2:
            st.markdown("#### 🔧 Traditional PyMongo")
            st.code("""
import os
from pymongo import MongoClient

uri = os.environ["MONGO_URI"]
client = MongoClient(uri)
db = client["box_invoices"]
col = db["invoices"]

results = list(col.find(
    {"vendor_name": "Acme"},
    {"_id": 0}
))

# + error handling, connection pooling,
# TLS config, retry logic, serialisation...
            """, language="python")

# ── Tab 5: Live Operations ──────────────────────────────────────────────────
with tab5:
    st.header("📊 Live Operations Dashboard")
    st.caption("This is the 'app, not a report' — data is live the moment the agent finishes processing")

    st.markdown("""
    > **The same database the agent writes to powers this dashboard.**
    > It updates in **sub-seconds** as invoices are processed — no batch ETL, no wait.
    """)

    # ── KPI Row ──────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("📄 Total Invoices", inv_count)
    k2.metric("🏢 Total Vendors", ven_count)
    k3.metric("💰 Total Spend", f"${total:,.2f}")
    avg_invoice = total / inv_count if inv_count else 0
    k4.metric("📈 Avg Invoice", f"${avg_invoice:,.2f}")

    st.markdown("---")

    # ── Top Vendors by Spend ─────────────────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("🏆 Top 10 Vendors by Spend")
        top_vendors = list(inv_col.aggregate([
            INV_MATCH_STAGE,
            {"$group": {"_id": "$vendor_name", "total_spend": {"$sum": "$total_amount"}, "count": {"$sum": 1}}},
            {"$sort": {"total_spend": -1}},
            {"$limit": 10},
        ]))
        if top_vendors:
            for i, v in enumerate(top_vendors, 1):
                spend = v["total_spend"]
                pct = (spend / total * 100) if total else 0
                st.markdown(f"**{i}. {v['_id']}** — ${spend:,.2f} ({v['count']} invoices, {pct:.1f}%)")
                st.progress(min(pct / 20, 1.0))  # scale for visual

    with col_right:
        st.subheader("💱 Spend by Currency")
        by_currency = list(inv_col.aggregate([
            INV_MATCH_STAGE,
            {"$group": {"_id": "$currency", "total": {"$sum": "$total_amount"}, "count": {"$sum": 1}}},
            {"$sort": {"total": -1}},
        ]))
        if by_currency:
            for c in by_currency:
                st.markdown(f"**{c['_id']}** — ${c['total']:,.2f} ({c['count']} invoices)")

        st.subheader("📅 Payment Terms Distribution")
        by_terms = list(inv_col.aggregate([
            INV_MATCH_STAGE,
            {"$group": {"_id": "$payment_terms", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
        ]))
        if by_terms:
            for t in by_terms:
                st.markdown(f"**{t['_id']}** — {t['count']} invoices")

    st.markdown("---")

    # ── Recent Invoices ──────────────────────────────────────────────────────
    # Sort by `_id` desc so freshly-ingested invoices float to the top regardless
    # of what date is printed on the PDF (ObjectId encodes insertion timestamp).
    st.subheader("📄 Recent Invoices")
    recent = list(inv_col.find(
        INV_FILTER,
        {"embedding": 0, "_created_at": 0, "_updated_at": 0, "box_file_id": 0, "doc_type": 0},
    ).sort("_id", -1).limit(15))
    for r in recent:
        r.pop("_id", None)
    if recent:
        st.dataframe(recent, width="stretch")

    # ── Vendor Directory ─────────────────────────────────────────────────────
    # Sort by `_id` desc so newly-onboarded vendors (Tier 3 candidates from
    # ingestion) show at the top — same reasoning as Recent Invoices above.
    st.subheader("🏢 Vendor Directory")
    vendors = list(ven_col.find(
        {}, {"embedding": 0, "_created_at": 0, "_updated_at": 0}
    ).sort("_id", -1))
    for v in vendors:
        v.pop("_id", None)
    if vendors:
        st.dataframe(vendors, width="stretch")

    st.markdown("---")
    st.info("💡 **This is the point:** The data powering this dashboard lives in MongoDB Atlas — "
            "the same database the agent writes to. No ETL pipeline, no batch job, no waiting. "
            "One platform serves both the operational write path and the live analytics read path.")

# ── Tab 6: Box + Atlas Partnership ──────────────────────────────────────────
with tab6:
    st.markdown("# 🤝 Box + MongoDB Atlas — Strategic Partnership")
    st.markdown(f"<p style='font-size:0.95em; color:#555; margin-top:-10px;'>AI-powered content intelligence at enterprise scale</p>", unsafe_allow_html=True)

    st.markdown("""
    <p style='font-size:0.95em; line-height:1.6;'>
    <b>Box</b> is the system of record for enterprise content — security, governance, versioning, and lifecycle.
    <b>MongoDB Atlas</b> is the AI-native operational data layer that turns that content into intelligent applications:
    a <b>document model</b> that mirrors Box's content shape, <b>native Vector Search</b> for semantic retrieval,
    <b>real-time aggregations</b> for live analytics, <b>Voyage AI embeddings built in</b> (a MongoDB company),
    the <b>MCP Server</b> for AI agents, and the <b>LangChain</b> partnership for RAG.
    Together: Box keeps the documents governed; MongoDB Atlas makes them <b>queryable, searchable, and AI-ready</b>
    on a single platform — no separate vector database, no ETL, no batch jobs.
    </p>
    """, unsafe_allow_html=True)

    # ── Integration Possibilities Table ──────────────────────────────────────
    st.markdown("---")
    st.markdown("### Integration Possibilities")

    st.markdown(f"""
    <table style="width:100%; border-collapse:collapse; font-size:0.9em; margin:12px 0 24px 0;
                  border:1px solid #e0e0e0; border-radius:8px; overflow:hidden;">
        <thead>
            <tr style="background:#001E2B; color:white;">
                <th style="text-align:left; padding:12px 16px;">Capability</th>
                <th style="text-align:left; padding:14px 16px; vertical-align:middle;">{BOX_LOGO} Box</th>
                <th style="text-align:left; padding:14px 16px; vertical-align:middle; white-space:nowrap;"><span style="display:inline-flex; align-items:center; gap:0;"><img src="data:image/svg+xml;base64,{_MONGO_LOGO_TIGHT_B64}" height="28" style="margin-right:-20px;"><span style="color:#00ED64; font-size:0.95em;">MongoDB Atlas</span></span></th>
                <th style="text-align:left; padding:12px 16px; color:#00ED64;">Together</th>
            </tr>
        </thead>
        <tbody>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:12px 16px; font-weight:600;">🔍 Metadata Querying</td>
                <td style="padding:12px 16px; background:#E8F1FD;">Tags, permissions, versioning</td>
                <td style="padding:12px 16px; background:#f0faf5;">Rich aggregations &amp; flexible queries on JSON documents</td>
                <td style="padding:12px 16px; background:#f0faf5;">Extract Box metadata into MongoDB for <b>queries beyond Box's native search</b></td>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:12px 16px; font-weight:600;">🧠 AI-Driven Search</td>
                <td style="padding:12px 16px; background:#E8F1FD;">AI Extract (Gemini 2.5 Pro)</td>
                <td style="padding:12px 16px; background:#f0faf5;">Vector Search + full-text + filters</td>
                <td style="padding:12px 16px; background:#f0faf5;">Embed Box content chunks for <b>semantic similarity matching</b></td>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:12px 16px; font-weight:600;">📄 Unstructured Data</td>
                <td style="padding:12px 16px; background:#E8F1FD;">Enterprise content storage &amp; governance</td>
                <td style="padding:12px 16px; background:#f0faf5;">Schema-flexible JSON for any format</td>
                <td style="padding:12px 16px; background:#f0faf5;">Process via Box APIs, <b>chunk with LangChain</b>, embed with <b>MongoDB Voyage AI</b>, index in MongoDB Atlas</td>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:12px 16px; font-weight:600;">💰 Cost Efficiency</td>
                <td style="padding:12px 16px; background:#E8F1FD;">Single content platform</td>
                <td style="padding:12px 16px; background:#f0faf5;">No separate vector DB, no ETL pipeline</td>
                <td style="padding:12px 16px; background:#f0faf5;"><b>One platform</b> for app logic, vectors, and search — reduced infra cost</td>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:12px 16px; font-weight:600;">🧵 Agent Memory</td>
                <td style="padding:12px 16px; background:#E8F1FD;">Documents the agent reasons over</td>
                <td style="padding:12px 16px; background:#f0faf5;">Persistent chat history collection</td>
                <td style="padding:12px 16px; background:#f0faf5;">Store multi-turn agent conversations via <b><code>langchain-mongodb</code></b> next to the docs they reference — no separate state store</td>
            </tr>
            <tr>
                <td style="padding:12px 16px; font-weight:600;">🔌 Developer Experience</td>
                <td style="padding:12px 16px; background:#E8F1FD;">Box APIs &amp; SDKs</td>
                <td style="padding:12px 16px; background:#f0faf5;">MCP Server — zero boilerplate</td>
                <td style="padding:12px 16px; background:#f0faf5;">AI agents talk to both platforms with <b>minimal integration code</b></td>
            </tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)

    # ── Three Pillars ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### The Box + MongoDB Integration Pillars")

    _PILLAR_CARD = (
        '<div style="background:#E6F4ED; border-left:4px solid #00684A; '
        'border-radius:8px; padding:14px 16px; margin:8px 0; '
        'min-height:150px; box-sizing:border-box; display:flex; '
        'flex-direction:column; justify-content:center;">'
        '<div style="font-weight:700; font-size:0.95em; margin-bottom:6px;">{title}</div>'
        '<div style="font-size:0.88em; line-height:1.5; color:#222;">{body}</div>'
        '</div>'
    )

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.markdown(_PILLAR_CARD.format(
            title="🔍 Metadata Querying",
            body=("Extract Box file metadata — tags, permissions, custom attributes — "
                  "into MongoDB documents for <b>rich aggregations and flexible queries</b> "
                  "beyond Box's native search."),
        ), unsafe_allow_html=True)
    with p2:
        st.markdown(_PILLAR_CARD.format(
            title="🧠 AI-Driven Search",
            body=("Use <b>MongoDB Vector Search</b> to embed Box content chunks, "
                  "enabling <b>semantic similarity matching</b> alongside "
                  "full-text and filtered queries."),
        ), unsafe_allow_html=True)
    with p3:
        st.markdown(_PILLAR_CARD.format(
            title="📄 Unstructured Data Handling",
            body=("Process large files via Box APIs, chunk with LangChain, "
                  "embed via AI models, and <b>index in MongoDB</b> "
                  "for scalable retrieval at petabyte scale."),
        ), unsafe_allow_html=True)
    with p4:
        st.markdown(_PILLAR_CARD.format(
            title="🧵 Persistent Agent Memory",
            body=("Save multi-turn agent conversations in MongoDB Atlas via "
                  "<b><code>langchain-mongodb</code></b>. Chat history and RAG "
                  "context <b>survive page reloads</b> and live next to the docs "
                  "they reference — no separate state store."),
        ), unsafe_allow_html=True)

    # ── LangChain Chunking Pipeline ──────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🦜🔗 Unstructured Data Pipeline — LangChain × MongoDB Partnership")
    st.markdown("""
    <p style='font-size:0.95em; line-height:1.6;'>
    This demo uses the official <b>LangChain × MongoDB partnership</b> packages:
    <code>langchain-mongodb</code> and <code>langchain-voyageai</code>.
    Large documents in Box are chunked with LangChain, then <b>embedded + indexed
    in one call</b> via <code>MongoDBAtlasVectorSearch</code> — the partnership makes it that simple.
    </p>
    """, unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:#1C3C3C08; border-left:4px solid {LANGCHAIN_GREEN}; padding:10px 14px; border-radius:6px; margin:0 0 16px 0; font-size:0.85em;">
        📢 <b>Official Partnership:</b> LangChain + MongoDB signed a partnership to make MongoDB Atlas
        a complete AI agent backend — vector search, persistent memory, and stateful deployment.
        This demo runs on that stack. <a href="https://www.langchain.com/blog/announcing-the-langchain-mongodb-partnership-the-ai-agent-stack-that-runs-on-the-database-you-already-trust" target="_blank" style="color:{LANGCHAIN_GREEN}; font-weight:600;">Read the announcement ↗</a>
    </div>
    """, unsafe_allow_html=True)

    # Pipeline flow visualization
    lc1, lc2, lc3, lc4 = st.columns(4)
    with lc1:
        st.markdown(f"""<div class="tool-card tool-card-box">
            {BOX_LOGO} <b>Box API</b><br>
            <small>Fetch document text from Box via AI-powered text extraction</small>
        </div>""", unsafe_allow_html=True)
    with lc2:
        st.markdown(f"""<div class="tool-card tool-card-langchain">
            {LANGCHAIN_LOGO} <b>LangChain Chunking</b><br>
            <small><code>RecursiveCharacterTextSplitter</code><br>500 chars · 100 overlap</small>
        </div>""", unsafe_allow_html=True)
    with lc3:
        st.markdown(f"""<div class="tool-card tool-card-voyage">
            {VOYAGE_LOGO} <b>MongoDB Voyage AI</b><br>
            <small><code>voyage-3-large</code><br>1024-dim vectors per chunk<br>
            <i>a MongoDB company</i></small>
        </div>""", unsafe_allow_html=True)
    with lc4:
        st.markdown(f"""<div class="tool-card tool-card-mongo">
            {MONGO_LOGO} <b>MongoDBAtlasVectorSearch</b><br>
            <small><code>langchain-mongodb</code> partnership package<br>Embed + index in one call</small>
        </div>""", unsafe_allow_html=True)

    # Code example
    with st.expander("🔧 View LangChain × MongoDB Pipeline Code"):
        st.code("""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mongodb import MongoDBAtlasVectorSearch    # 🤝 Partnership package
from langchain_voyageai import VoyageAIEmbeddings         # 🤝 Partnership package

# 1. Fetch document text from Box
text = get_box_file_text(file_id)

# 2. Chunk with LangChain
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_text(text)

# 3. Embed + Store — ONE CALL via the partnership package
#    MongoDBAtlasVectorSearch handles embedding AND MongoDB storage together
vector_store = MongoDBAtlasVectorSearch(
    collection=db["document_chunks"],
    embedding=VoyageAIEmbeddings(model="voyage-3-large"),
    index_name="chunk_vector_index",
)
vector_store.add_texts(texts=chunks, metadatas=[{"box_file_id": file_id}] * len(chunks))

# 4. Search — semantic retrieval in one line
results = vector_store.similarity_search("cloud infrastructure setup")
        """, language="python")

    # Live demo
    st.markdown("#### Try It: Chunk a Document")
    from chunk_and_embed import (
        STRATEGIES as _PV_STRATEGIES,
        chunk_text as _pv_chunk_text,
    )
    demo_text = st.text_area(
        "Paste document text to chunk (or use the sample below)",
        value="",
        height=120,
        placeholder="Paste any document text here, or click 'Use Sample Invoice' below...",
    )
    sc1, sc2, sc3 = st.columns([1, 2, 2])
    with sc1:
        use_sample = st.button("📄 Use Sample Invoice")
    with sc2:
        _pv_keys = list(_PV_STRATEGIES.keys())
        _pv_labels = [_PV_STRATEGIES[k]["label"] for k in _pv_keys]
        _pv_default = st.session_state.get("chunk_strategy", "recursive")
        _pv_idx = _pv_keys.index(_pv_default) if _pv_default in _pv_keys else 0
        _pv_sel = st.selectbox(
            "Strategy", _pv_labels, index=_pv_idx, key="pv_strategy",
            help="Same strategy registry used by the live upload pipeline.",
        )
        pv_strategy = _pv_keys[_pv_labels.index(_pv_sel)]
    with sc3:
        _pv_meta = _PV_STRATEGIES[pv_strategy]
        chunk_size = st.slider(
            f"Chunk size ({_pv_meta['size_unit']})",
            200, 1000, int(st.session_state.get("chunk_size", 500)),
            step=50, key="lc_chunk_size",
            disabled=not _pv_meta["supports_size"],
        )

    if use_sample:
        demo_text = (
            "INVOICE #INV-2024-0042\n\n"
            "From: Acme Corporation\n123 Innovation Drive, San Francisco, CA 94105\n\n"
            "To: TechStart Inc.\n456 Startup Lane, Austin, TX 78701\n\n"
            "Date: 2024-03-15\nDue Date: 2024-04-14\nPayment Terms: Net 30\n\n"
            "Line Items:\n"
            "1. Cloud Infrastructure Setup - Enterprise Kubernetes cluster deployment "
            "and configuration with auto-scaling, monitoring, and CI/CD pipeline integration. "
            "Includes security hardening and compliance audit. $15,000.00\n\n"
            "2. AI/ML Pipeline Development - Custom machine learning pipeline for document "
            "classification and entity extraction. Training on proprietary dataset with "
            "fine-tuned transformer models. $22,500.00\n\n"
            "3. MongoDB Atlas Migration - Migration of legacy PostgreSQL database to "
            "MongoDB Atlas with schema redesign, data transformation, index optimization, "
            "and Vector Search configuration for semantic queries. $8,500.00\n\n"
            "Subtotal: $46,000.00\nTax (8.75%): $4,025.00\nTotal: $50,025.00\n\n"
            "Notes: Payment can be made via ACH transfer or wire. "
            "Please reference invoice number in all correspondence."
        )

    if demo_text and demo_text.strip():
        try:
            chunks = _pv_chunk_text(demo_text, strategy=pv_strategy,
                                    chunk_size=chunk_size, chunk_overlap=100)
        except Exception as exc:
            st.error(f"Splitter `{pv_strategy}` failed: {exc}")
            chunks = []
        if chunks:
            st.success(
                f"**LangChain** ({_pv_meta['label']}) split the text into "
                f"**{len(chunks)} chunks**"
                + (f" (size={chunk_size}, overlap=100)" if _pv_meta["supports_size"] else "")
            )
            for i, chunk in enumerate(chunks):
                st.markdown(f"""
                <div style="border-left:3px solid {LANGCHAIN_GREEN}; background:{LANGCHAIN_GREEN}08;
                            border-radius:4px; padding:8px 12px; margin:6px 0; font-size:0.85em;">
                    <b>Chunk {i+1}</b> <span style="color:#888;">({len(chunk)} chars)</span><br>
                    <code style="font-size:0.85em; white-space:pre-wrap;">{chunk[:200]}{'...' if len(chunk) > 200 else ''}</code>
                </div>
                """, unsafe_allow_html=True)

    # ── Cost Story ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### The Cost Advantage")

    _TICK = '<span style="color:#00A35C; font-weight:700; margin-right:4px;">✓</span>'
    st.markdown(f"""
    <div style="background:#f0faf5; border-left:4px solid #00684A; padding:14px 18px; border-radius:6px; margin:16px 0;">
        <b>What this partnership eliminates:</b><br><br>
        ❌ Separate vector database (Pinecone, Weaviate) → {_TICK}<b>MongoDB Vector Search is built in</b><br>
        ❌ Separate embeddings provider (OpenAI, Cohere) → {_TICK}<b>MongoDB Voyage AI is built in</b><br>
        ❌ Separate agent-state store (Redis, Postgres) → {_TICK}<b><code>langchain-mongodb</code> persists chat history natively</b><br>
        ❌ ETL pipelines to move data between systems → {_TICK}<b>Direct Box API → MongoDB ingestion</b><br>
        ❌ Custom driver code for AI agents → {_TICK}<b>MCP Server = zero boilerplate</b><br>
        ❌ Batch processing delays → {_TICK}<b>Sub-second reads & writes, real-time apps</b><br>
        ❌ Multiple platforms to manage → {_TICK}<b>One operational platform for everything</b>
    </div>
    """, unsafe_allow_html=True)

    # ── What This Demo Proves ────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### What This Demo Proves")

    st.markdown("""
    <p style='font-size:0.95em; line-height:1.6;'>
    This live demo shows all four integration pillars working <b>end-to-end</b>:
    </p>
    """, unsafe_allow_html=True)

    _PROOF_CARD = (
        '<div style="border:2px solid {color}; border-radius:8px; '
        'padding:14px 14px; text-align:center; background:{color}05; '
        'min-height:150px; box-sizing:border-box; display:flex; '
        'flex-direction:column; justify-content:center;">'
        '<div style="font-size:1.05em; font-weight:700; color:{color}; margin-bottom:6px;">{title}</div>'
        '<div style="font-size:0.78em; color:#555; line-height:1.45;">{body}</div>'
        '</div>'
    )

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.markdown(_PROOF_CARD.format(
            color=BOX_BLUE,
            title="1. Metadata Querying",
            body="Box AI extracts invoice metadata → stored as queryable MongoDB documents",
        ), unsafe_allow_html=True)
    with d2:
        st.markdown(_PROOF_CARD.format(
            color=MONGO_GREEN,
            title="2. AI-Driven Search",
            body="Vendor profiles embedded with <b>MongoDB Voyage AI</b> → semantic similarity via Vector Search",
        ), unsafe_allow_html=True)
    with d3:
        st.markdown(_PROOF_CARD.format(
            color=LANGCHAIN_GREEN,
            title="3. Unstructured Data",
            body="Box docs → LangChain chunks → <b>MongoDB Voyage AI</b> embeds → MongoDB indexes for scalable retrieval",
        ), unsafe_allow_html=True)
    with d4:
        st.markdown(_PROOF_CARD.format(
            color=MONGO_GREEN,
            title="4. Persistent Agent Memory",
            body="Multi-turn chat history saved in MongoDB Atlas via <b><code>langchain-mongodb</code></b> — survives reloads, no separate state store",
        ), unsafe_allow_html=True)

    st.markdown("")
    st.info("💡 **The bottom line:** Box is the governed repository. MongoDB Atlas powers app logic. "
            "Together, they create AI-powered content intelligence — no extra infrastructure, no ETL, no batch jobs.")

# ── AP Control Tower: multi-agent fraud detection + 3-way match ─────────────
with tab_apct:
    render_ap_control_tower({
        "box": BOX_LOGO,
        "mongo": MONGO_LOGO,
        "claude": CLAUDE_LOGO,
        "langchain": LANGCHAIN_LOGO,
    })

# ── Tab 7: Ask Your Documents ────────────────────────────────────────────────
with tab7:
    st.markdown("# 💬 Ask Your Documents")
    st.markdown(f"<p style='font-size:0.95em; color:#555; margin-top:-10px;'>RAG-powered Q&A — LangChain chunks + MongoDB Vector Search + Claude answers</p>", unsafe_allow_html=True)

    st.markdown("""
    <p style='font-size:0.95em; line-height:1.6;'>
    This is the <b>payoff</b> of the LangChain + MongoDB pipeline. Documents uploaded to Box
    are chunked and indexed in MongoDB Atlas. Now you can ask <b>natural language questions</b>
    and get answers grounded in your actual documents — not hallucinations.
    </p>
    """, unsafe_allow_html=True)

    # Show how it works
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:8px; margin:12px 0; flex-wrap:wrap;">
        <div style="background:#f5f5f5; border:2px solid #999; border-radius:8px; padding:8px 14px; text-align:center;">
            <div style="font-size:1.1em;">💬</div>
            <div style="font-size:0.75em; font-weight:600; color:#555;">Your Question</div>
        </div>
        <div style="font-size:1.2em; color:#999;">→</div>
        <div style="background:{VOYAGE_GREEN}10; border:2px solid {VOYAGE_GREEN}; border-radius:8px; padding:8px 14px; text-align:center;">
            <div>{VOYAGE_LOGO}</div>
            <div style="font-size:0.75em; font-weight:600; color:{VOYAGE_GREEN};">Embed Query</div>
        </div>
        <div style="font-size:1.2em; color:#999;">→</div>
        <div style="background:{MONGO_GREEN}10; border:2px solid {MONGO_GREEN}; border-radius:8px; padding:8px 14px; text-align:center;">
            <div>{MONGO_LOGO}</div>
            <div style="font-size:0.75em; font-weight:600; color:{MONGO_GREEN};">Vector Search</div>
        </div>
        <div style="font-size:1.2em; color:#999;">→</div>
        <div style="background:{CLAUDE_ORANGE}10; border:2px solid {CLAUDE_ORANGE}; border-radius:8px; padding:8px 14px; text-align:center;">
            <div>{CLAUDE_LOGO}</div>
            <div style="font-size:0.75em; font-weight:600; color:{CLAUDE_ORANGE};">Claude Answers</div>
        </div>
        <div style="font-size:1.2em; color:#999;">→</div>
        <div style="background:#f5f5f5; border:2px solid #999; border-radius:8px; padding:8px 14px; text-align:center;">
            <div style="font-size:1.1em;">✅</div>
            <div style="font-size:0.75em; font-weight:600; color:#555;">Grounded Answer</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Check how many chunks exist
    chunk_col = db["document_chunks"]
    chunk_count = chunk_col.count_documents({})

    if chunk_count == 0:
        st.warning(
            "**No documents indexed yet.** Upload an invoice on the **🚀 See It Live** tab first. "
            "The pipeline will automatically chunk and index it for RAG retrieval."
        )

    # ── Chat memory (persisted in MongoDB Atlas) ─────────────────────────────
    # Uses langchain_mongodb.MongoDBChatMessageHistory — the official LangChain
    # × MongoDB partnership integration. Session id lives in browser state;
    # the actual conversation lives in Atlas → rag_chat_history.
    import chat_memory as _cm

    if "rag_session_id" not in st.session_state:
        st.session_state.rag_session_id = _cm.new_session_id()
    session_id = st.session_state.rag_session_id

    rag_messages = _cm.load_turns(session_id)

    st.markdown(
        f"""
        <div style="background:{MONGO_GREEN}10; border-left:4px solid {MONGO_GREEN};
                    border-radius:6px; padding:10px 14px; margin:8px 0 14px 0;
                    font-size:0.88em; line-height:1.5;">
            🧵 <b>Persistent agent memory in MongoDB Atlas.</b>
            This conversation is stored in the <code>rag_chat_history</code> collection
            via <code>langchain-mongodb</code>'s <code>MongoDBChatMessageHistory</code> —
            so multi-turn context (and the chunks each answer was grounded in)
            <b>survives page reloads</b>. Session: <code>{session_id[-12:]}</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    def _render_user_bubble(text: str):
        st.markdown(
            f"<div style='background:#F0F2F6; border-radius:10px; padding:10px 14px; "
            f"margin:10px 0;'><div style='font-weight:600; font-size:0.78em; "
            f"color:#666; margin-bottom:4px;'>You</div>"
            f"<div style='font-size:0.92em;'>{text}</div></div>",
            unsafe_allow_html=True,
        )

    # ── Vendor-search intent detection (regex-based, no LLM call) ────────────
    import re as _re
    _VENDOR_INTENT = _re.compile(
        r"(?:find|show|list|get|search|lookup)\s+(?:me\s+)?"
        r"(?:any\s+|all\s+|some\s+)?(?:similar\s+|other\s+|more\s+)?vendors?"
        r"|vendors?\s+(?:similar|like|matching|that\s+match)\s+",
        _re.IGNORECASE,
    )
    # "the vendor above", "current vendor", "that vendor we discussed", etc. —
    # phrases that match a vendor reference but contain no real name.
    _VAGUE_VENDOR_REF = _re.compile(
        r"^(?:the|that|this|current|previous|same|above|earlier|prior)"
        r"\s+(?:one|vendor|company|supplier|business)\b",
        _re.IGNORECASE,
    )

    def _is_vendor_search_intent(q: str) -> bool:
        return bool(_VENDOR_INTENT.search(q or ""))

    def _extract_vendor_query(q: str) -> str:
        """
        Strip the 'find vendors similar to' wrapper to isolate the target name.
        Returns '' when no concrete target name is left — the caller is then
        expected to resolve the target from chat history.
        """
        cleaned = _re.sub(
            r"^\s*(?:please\s+)?(?:find|show|list|get|search|lookup)\s+"
            r"(?:me\s+)?(?:any\s+|all\s+|some\s+)?(?:similar\s+|other\s+|more\s+)?vendors?"
            r"(?:\s+(?:similar|like|matching|that\s+match))?\s*(?:to|like|named|called)?\s*",
            "",
            q.strip(),
            flags=_re.IGNORECASE,
        )
        cleaned = _re.sub(r"^\s*vendors?\s+(?:similar|like|matching|that\s+match)\s+(?:to|like)?\s*",
                          "", cleaned, flags=_re.IGNORECASE)
        cleaned = cleaned.strip(" .?!\"'")
        # Reject vague placeholders that aren't real vendor names — let the
        # caller resolve from chat-history context instead.
        _vague = {"", "this", "that", "it", "them", "these", "those",
                  "this one", "that one", "this vendor", "that vendor",
                  "the vendor", "current vendor", "above"}
        if cleaned.lower() in _vague:
            return ""
        if _VAGUE_VENDOR_REF.match(cleaned):
            return ""
        return cleaned

    def _vendor_in_focus(history: list[dict]) -> str | None:
        """
        Return the most recently mentioned catalog vendor name in `history`,
        or None if no catalog vendor appears in the last few turns. Used to
        make the 'Find similar vendors' button + intent handler context-aware.
        """
        if not history:
            return None
        try:
            catalog = [
                (v.get("vendor_name") or "").strip()
                for v in db["vendors"].find({}, {"_id": 0, "vendor_name": 1})
            ]
        except Exception:
            return None
        catalog = [n for n in catalog if n]
        if not catalog:
            return None
        # Longest-first so 'Acme Corporation' wins over 'Acme'.
        catalog.sort(key=len, reverse=True)
        for turn in reversed(history[-8:]):
            text = (turn.get("content") or "").lower()
            if not text:
                continue
            for name in catalog:
                if name.lower() in text:
                    return name
        return None

    def _maybe_typo_correct(q: str) -> dict | None:
        """
        Run Atlas Search fuzzy on the chat query. If a strong vendor match
        comes back AND the matched name doesn't already appear in the query,
        return a typo-correction dict for the UI + augmented retrieval.
        Otherwise return None (no caption shown, no augmentation).
        """
        try:
            from mongo_client import vendor_fuzzy_search
            hits = vendor_fuzzy_search(q, limit=1)
        except Exception:
            return None
        if not hits:
            return None
        top = hits[0]
        score = float(top.get("score") or 0.0)
        name = (top.get("vendor_name") or "").strip()
        if not name or score < 1.5:
            return None
        if name.lower() in q.lower():
            return None  # already correctly spelled
        return {"original": q, "corrected": name, "score": round(score, 2)}

    # ── Vendor-hits renderer helpers ─────────────────────────────────────────
    _RRF_K = 60
    _RRF_MAX = 2.0 / (_RRF_K + 1)  # ≈ 0.0328 — both rankings put doc at rank #1

    def _city(addr: str) -> str:
        """Extract the city portion of a US-style address."""
        parts = (addr or "").split(",")
        return parts[1].strip() if len(parts) > 1 else ""

    def _service_tokens(s: str) -> set[str]:
        """Tokenize service descriptions to compute Jaccard-style overlap."""
        if not s:
            return set()
        toks = _re.split(r"[,;/\s]+", s.lower())
        # Drop short/common words that aren't meaningful overlap signals
        stop = {"and", "the", "for", "with", "of", "a", "to", "in", "on"}
        return {t for t in toks if len(t) > 3 and t not in stop}

    def _render_vendor_hits(vs: dict):
        """Render the hybrid vendor search results with per-signal reasoning."""
        results = vs.get("results") or []
        query = vs.get("query", "")

        # Header
        st.markdown(
            f"<div style='border-left:4px solid {MONGO_GREEN}; "
            f"background:{MONGO_GREEN}08; border-radius:6px; padding:14px 18px; "
            f"margin:12px 0;'><div style='font-weight:700; font-size:0.9em; "
            f"color:{MONGO_GREEN}; margin-bottom:8px;'>{MONGO_LOGO} "
            f"Hybrid Vendor Search — RRF fusion of Atlas Search (fuzzy) + Vector Search</div>"
            f"<div style='font-size:0.85em; color:#444; margin-bottom:6px;'>"
            f"Query: <code>{query}</code></div></div>",
            unsafe_allow_html=True,
        )
        if not results:
            st.info("No vendor matches found.")
            return

        # Try to fetch the queried vendor's profile for side-by-side overlap signals
        queried = None
        try:
            queried = db["vendors"].find_one(
                {"vendor_name": {"$regex": f"^{_re.escape(query)}$", "$options": "i"}},
                {"_id": 0, "embedding": 0},
            )
        except Exception:
            queried = None

        if queried:
            st.markdown(
                f"<div style='border:1px dashed {MONGO_GREEN}; border-radius:6px; "
                f"padding:10px 14px; margin:6px 0 14px 0; background:#fff;'>"
                f"<div style='font-size:0.78em; color:#555; margin-bottom:4px;'>"
                f"Comparing against this vendor's profile:</div>"
                f"<b style='color:{MONGO_GREEN};'>{queried.get('vendor_name', '?')}</b>"
                f"<div style='font-size:0.82em; color:#444; margin-top:4px;'>"
                f"🏷️ Industry: <b>{queried.get('industry') or '—'}</b> &nbsp;·&nbsp; "
                f"📍 Location: <b>{queried.get('vendor_address') or '—'}</b><br>"
                f"🛠️ Services: <b>{queried.get('services') or '—'}</b>"
                f"</div></div>",
                unsafe_allow_html=True,
            )

        # Per-result cards — one per ranked vendor
        for i, h in enumerate(results, 1):
            f_rank = h.get("fuzzy_rank")
            v_rank = h.get("vector_rank")
            f_score = float(h.get("fuzzy_score") or 0.0)
            v_score = float(h.get("vector_score") or 0.0)  # cosine in [0,1]
            rrf = float(h.get("rrf_score") or 0.0)
            rrf_pct = min(100, round((rrf / _RRF_MAX) * 100)) if _RRF_MAX else 0

            # Skip self-match (the queried vendor itself when name matches exactly)
            is_self = bool(queried) and (h.get("vendor_name", "").lower() ==
                                         queried.get("vendor_name", "").lower())

            # Match-strength classification
            if f_rank and v_rank:
                badge_label, badge_color = "🤝 Hybrid Match", MONGO_GREEN
                strength_text = f"Both signals agree (lexical + semantic)"
            elif f_rank:
                badge_label, badge_color = "🔤 Lexical Match", "#FB8C00"
                strength_text = "Name spelling match only — different profile"
            else:
                badge_label, badge_color = "🧠 Semantic Match", VOYAGE_GREEN
                strength_text = "Similar profile despite different name"

            self_tag = (
                f" <span style='background:#eee; color:#666; padding:1px 6px; "
                f"border-radius:3px; font-size:0.7em; font-weight:500;'>same vendor</span>"
                if is_self else ""
            )

            # Build the "why it matched" bullets
            why_lines = []
            if f_rank:
                why_lines.append(
                    f"<li>🔤 <b>Atlas Search</b> (fuzzy text on <code>vendor_name</code>) "
                    f"— rank #{f_rank}, Lucene score <b>{f_score:.2f}</b> "
                    f"<span style='color:#888;'>· matched on name spelling</span></li>"
                )
            else:
                why_lines.append(
                    f"<li>🔤 <b>Atlas Search</b> — <span style='color:#888;'>"
                    f"name didn't match (different spelling / brand)</span></li>"
                )
            if v_rank:
                why_lines.append(
                    f"<li>🧠 <b>Vector Search</b> (Voyage embedding of full vendor profile) "
                    f"— rank #{v_rank}, cosine <b>{v_score:.3f}</b> "
                    f"(<b>{int(v_score*100)}%</b> semantic similarity) "
                    f"<span style='color:#888;'>· matched on industry / services / location profile</span></li>"
                )
            else:
                why_lines.append(
                    f"<li>🧠 <b>Vector Search</b> — <span style='color:#888;'>"
                    f"profile not in top semantic neighbors</span></li>"
                )

            # Overlap signals against the queried vendor (if catalog has it)
            overlap_chips = []
            if queried and not is_self:
                q_industry = (queried.get("industry") or "").strip()
                r_industry = (h.get("industry") or "").strip()
                if q_industry and r_industry and q_industry.lower() == r_industry.lower():
                    overlap_chips.append(
                        f"🏷️ Same industry: <b>{r_industry}</b>"
                    )
                q_city = _city(queried.get("vendor_address", ""))
                r_city = _city(h.get("vendor_address", ""))
                if q_city and r_city and q_city.lower() == r_city.lower():
                    overlap_chips.append(f"📍 Same city: <b>{r_city}</b>")
                shared = _service_tokens(queried.get("services", "")) & _service_tokens(h.get("services", ""))
                if shared:
                    overlap_chips.append(
                        f"🛠️ Shared service keywords: <b>{', '.join(sorted(shared)[:5])}</b>"
                    )

            # Vendor metadata block (always shown)
            meta_bits = []
            if h.get("industry"):
                meta_bits.append(f"🏷️ {h['industry']}")
            if h.get("vendor_address"):
                meta_bits.append(f"📍 {h['vendor_address']}")
            services_html = (
                f"<div style='font-size:0.78em; color:#555; margin-top:4px;'>"
                f"🛠️ <i>{h['services']}</i></div>"
                if h.get("services") else ""
            )

            # Render the result card
            st.markdown(
                f"<div style='border:1px solid #e0e0e0; border-left:4px solid {badge_color}; "
                f"border-radius:6px; padding:12px 14px; margin:8px 0; background:#fafafa;'>"
                # Title row: rank, name, match-strength badge
                f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;'>"
                f"<div><b>{i}. {h.get('vendor_name', '?')}</b>{self_tag}</div>"
                f"<span style='background:{badge_color}; color:#fff; padding:3px 10px; "
                f"border-radius:12px; font-size:0.72em; font-weight:600;'>{badge_label}</span>"
                f"</div>"
                f"<div style='font-size:0.78em; color:#888; margin-bottom:6px;'>{strength_text}</div>"
                # Metadata row
                + (f"<div style='font-size:0.82em; color:#333; margin:4px 0;'>"
                   f"{' &nbsp;·&nbsp; '.join(meta_bits)}</div>" if meta_bits else "")
                + services_html
                # Overlap chips (if any)
                + (f"<div style='margin:8px 0 4px 0;'>"
                   + " ".join(
                       f"<span style='display:inline-block; background:{MONGO_GREEN}15; "
                       f"color:{MONGO_GREEN}; padding:3px 8px; border-radius:10px; "
                       f"font-size:0.75em; margin:2px 4px 2px 0;'>{chip}</span>"
                       for chip in overlap_chips
                   ) + "</div>" if overlap_chips else "")
                # Why-it-matched explanation
                + f"<div style='margin-top:8px; font-size:0.8em; color:#444;'>"
                f"<b>Why it ranked here:</b><ul style='margin:4px 0 0 0; padding-left:20px;'>"
                + "".join(why_lines) + "</ul></div>"
                # Tiny RRF debug caption for the technical audience
                + f"<div style='margin-top:6px; font-size:0.72em; color:#999;'>"
                f"RRF score <code>{rrf:.4f}</code> / max <code>{_RRF_MAX:.4f}</code> "
                f"(≈ {rrf_pct}% of theoretical max for hybrid · k={_RRF_K})"
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Footer caption explaining what the audience just saw
        st.markdown(
            f"<div style='font-size:0.78em; color:#666; margin-top:10px; "
            f"padding:8px 12px; background:#f5f5f5; border-radius:4px;'>"
            f"💡 <b>How this works:</b> Each candidate was independently ranked by "
            f"<b>Atlas Search</b> (Lucene fuzzy on <code>vendor_name</code>) and "
            f"<b>Atlas Vector Search</b> (cosine on Voyage embeddings of the full vendor "
            f"profile). The two rankings were fused with <b>Reciprocal Rank Fusion</b> "
            f"<code>Σ 1/(k+rank)</code> with k={_RRF_K}. RRF needs no score normalization "
            f"and works even when the two systems use incomparable score scales."
            f"</div>",
            unsafe_allow_html=True,
        )

    def _render_assistant_turn(msg: dict):
        # Typo-correction caption (always above the rewrite caption)
        tc = msg.get("typo_correction")
        if tc:
            st.caption(
                f"🔤 Atlas Search corrected typo: *“{tc['original']}”* → "
                f"**{tc['corrected']}** (fuzzy, edits≤2, score {tc['score']})"
            )
        rewritten = msg.get("rewritten_query")
        original = msg.get("original_question")
        if rewritten and original and rewritten.strip().lower() != original.strip().lower():
            st.caption(f"🔄 Rewrote search query using chat history → *“{rewritten}”*")
        # Vendor-search response (replaces the chunks/Claude block)
        vs = msg.get("vendor_search")
        if vs:
            _render_vendor_hits(vs)
            return
        chunks = msg.get("chunks") or []
        if chunks:
            with st.expander(f"📄 Retrieved {len(chunks)} relevant chunks", expanded=False):
                for i, r in enumerate(chunks, 1):
                    score = r.get("score", 0)
                    bar = "🟢" if score >= 0.8 else ("🟡" if score >= 0.5 else "🔴")
                    st.markdown(
                        f"**{i}. {r.get('file_name', 'unknown')}** — chunk "
                        f"{r.get('chunk_index', '?')+1} &nbsp; {bar} score: {score:.3f}"
                    )
                    st.code(r["chunk_text"], language="text")
        # Render the styled card as three blocks: opening HTML + header,
        # then the answer as real markdown (so **bold**, lists, code render),
        # then the closing HTML. Streamlit preserves the outer <div> wrapping
        # so the orange border-left still spans the full card height.
        st.markdown(
            f"<div style='border-left:4px solid {CLAUDE_ORANGE}; "
            f"background:{CLAUDE_ORANGE}08; border-radius:6px; padding:14px 18px; "
            f"margin:12px 0;'><div style='font-weight:700; font-size:0.9em; "
            f"color:{CLAUDE_ORANGE}; margin-bottom:8px;'>{CLAUDE_LOGO} "
            f"Claude's Answer</div><div class='claude-answer-body' "
            f"style='font-size:0.92em; line-height:1.6; color:#222;'>",
            unsafe_allow_html=True,
        )
        st.markdown(msg["content"])
        st.markdown("</div></div>", unsafe_allow_html=True)
        if chunks:
            st.markdown(
                f"<div style='font-size:0.78em; color:#888; margin:-6px 0 8px 0;'>"
                f"📊 <b>MongoDB Voyage AI</b> embedded the query → "
                f"<b>MongoDB Atlas Vector Search</b> returned {len(chunks)} chunks → "
                f"<b>Claude</b> answered with full conversation context</div>",
                unsafe_allow_html=True,
            )

    # Render full conversation history
    for msg in rag_messages:
        if msg["role"] == "user":
            _render_user_bubble(msg["content"])
        else:
            _render_assistant_turn(msg)

    # ── Example follow-up buttons + free-form input ──────────────────────────
    pending = None
    example_cols = st.columns(5)

    # "Find similar vendors" example — context-aware: prefer the vendor most
    # recently discussed in this chat, fall back to a real catalog name so
    # the button is always grounded in actual data.
    _focus_vendor = _vendor_in_focus(rag_messages)
    if _focus_vendor:
        _example_vendor = _focus_vendor
    else:
        try:
            _example_vendor = (db["vendors"].find_one({}, {"_id": 0, "vendor_name": 1}) or {}).get("vendor_name") or "Acme Corp"
        except Exception:
            _example_vendor = "Acme Corp"

    example_qs = [
        ("🏢 Vendor services", "What services were provided?"),
        ("💰 Pricing", "What were the amounts charged?"),
        ("📅 Due dates", "When are payments due?"),
        ("☁️ Cloud work", "Any cloud infrastructure or Kubernetes work?"),
        ("🔍 Similar vendors", f"Find vendors similar to {_example_vendor}"),
    ]
    for col, (label, eq) in zip(example_cols, example_qs):
        with col:
            if st.button(label, key=f"rag_btn_{eq}", use_container_width=True):
                pending = eq

    st.caption(
        "💡 Tip: ask *“Find vendors similar to <name>”* to run a hybrid "
        "MongoDB Atlas Search (fuzzy) + Vector Search ranked by RRF — "
        "or just ask normal questions, typos in vendor names get auto-corrected."
    )

    if rag_messages:
        if st.button("🗑️ Clear conversation", key="rag_clear"):
            _cm.clear(session_id)
            st.session_state.rag_session_id = _cm.new_session_id()
            st.rerun()

    typed = st.chat_input("Ask a question about your documents…")
    if typed and typed.strip():
        pending = typed.strip()

    # ── Process new question ─────────────────────────────────────────────────
    if pending:
        # Persist the new user turn in Atlas (will render on rerun)
        _cm.append_user(session_id, pending)

        # `rag_messages` was loaded BEFORE the new turn — that's exactly the
        # prior history we want for query-rewrite + multi-turn Claude.
        history = rag_messages

        # ── Branch: vendor-search intent ─────────────────────────────────
        # Detected by a regex (no LLM round-trip). Bypasses the document
        # RAG path entirely and runs a hybrid Atlas Search + Vector Search
        # over the vendors collection, ranked via Reciprocal Rank Fusion.
        if _is_vendor_search_intent(pending):
            target = _extract_vendor_query(pending)
            # Context resolution: if the user said "find similar vendors"
            # without naming one (or used a vague pronoun), fall back to the
            # vendor most recently discussed in this chat session.
            resolved_from_history = False
            if not target:
                ctx_vendor = _vendor_in_focus(history)
                if ctx_vendor:
                    target = ctx_vendor
                    resolved_from_history = True
            if not target:
                _cm.append_assistant(
                    session_id,
                    content=(
                        "I couldn't tell which vendor you meant. Try "
                        "*“Find vendors similar to <vendor name>”* — or ask "
                        "about a specific vendor first and I'll pick it up "
                        "from the conversation."
                    ),
                    original_question=pending,
                )
                st.rerun()

            vendor_results: list = []
            spinner_suffix = " (resolved from chat context)" if resolved_from_history else ""
            with st.spinner(
                f"⚡ Hybrid vendor search (Atlas Search fuzzy + Vector Search, "
                f"fused via RRF) for *'{target}'*{spinner_suffix}…"
            ):
                try:
                    from mongo_client import vendor_hybrid_search
                    vendor_results = vendor_hybrid_search(target, limit=5)
                except Exception as exc:
                    st.warning(f"Vendor search failed: {exc}")
            if vendor_results:
                top = vendor_results[0]
                ctx_note = (
                    " — picked up from your earlier conversation"
                    if resolved_from_history else ""
                )
                summary = (
                    f"Found **{len(vendor_results)} vendor candidates** for "
                    f"*“{target}”*{ctx_note}. Top hybrid match: "
                    f"**{top.get('vendor_name', '?')}** "
                    f"(RRF score {top.get('rrf_score', 0):.4f})."
                )
            else:
                summary = f"No vendors matched *“{target}”* in the catalog."
            _cm.append_assistant(
                session_id,
                content=summary,
                original_question=pending,
                vendor_search={
                    "query": target,
                    "results": vendor_results,
                    "resolved_from_history": resolved_from_history,
                },
            )
            st.rerun()

        try:
            import anthropic
            claude = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
            model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-20250514")
        except Exception as exc:
            st.error(f"Claude client init failed: {exc}")
            st.stop()

        # Step 1: Rewrite the query using chat history (history-aware retrieval)
        search_query = pending
        if history:
            with st.spinner("🧠 Resolving follow-up against chat history…"):
                try:
                    hist_lines = []
                    for turn in history[-6:]:
                        role = "User" if turn["role"] == "user" else "Assistant"
                        hist_lines.append(f"{role}: {turn['content'][:500]}")
                    hist_str = "\n".join(hist_lines)
                    rewrite_resp = claude.messages.create(
                        model=model,
                        max_tokens=120,
                        system=(
                            "Rewrite the user's follow-up question into a standalone "
                            "search query that incorporates relevant entities (vendor "
                            "names, document names, topics) from the prior conversation. "
                            "If the follow-up is already self-contained, return it "
                            "unchanged. Output ONLY the rewritten query — no preamble, "
                            "no quotes, no explanation."
                        ),
                        messages=[{
                            "role": "user",
                            "content": (
                                f"Conversation so far:\n{hist_str}\n\n"
                                f"Follow-up question: {pending}\n\n"
                                f"Standalone search query:"
                            ),
                        }],
                    )
                    rewritten = rewrite_resp.content[0].text.strip().strip('"').strip("'")
                    if rewritten:
                        search_query = rewritten
                except Exception:
                    pass  # fall back to the raw question

        # Step 1.5: Silent typo correction via Atlas Search fuzzy on vendors.
        # If the user's query mentions a misspelled vendor (and that name
        # isn't already in the query), augment the retrieval query with the
        # corrected name and surface a small caption in the rendered turn.
        typo_correction = _maybe_typo_correct(search_query)
        if typo_correction:
            search_query = f"{search_query} {typo_correction['corrected']}"

        # Step 2: Vector search using the (possibly rewritten + corrected) query.
        # Over-fetch then drop chunks below a similarity floor so off-topic
        # documents in a small corpus don't leak into the prompt. The same
        # 0.5 cutoff is what the UI badges as "🔴" — anything below that is
        # noise we don't want Claude reasoning over.
        RAG_MIN_SCORE = 0.5
        results = []
        search_error = None
        with st.spinner("🔍 Searching document chunks via MongoDB Vector Search…"):
            try:
                from chunk_and_embed import search_chunks
                raw_results = search_chunks(search_query, limit=10)
                results = [r for r in raw_results if float(r.get("score") or 0) >= RAG_MIN_SCORE][:5]
            except Exception as exc:
                search_error = str(exc)

        if search_error:
            _cm.append_assistant(
                session_id,
                content=f"⚠️ Vector search failed: {search_error}",
                chunks=[],
                rewritten_query=search_query,
                original_question=pending,
                typo_correction=typo_correction,
            )
            st.rerun()

        if not results:
            _cm.append_assistant(
                session_id,
                content=(
                    "No documents in your corpus closely match that question "
                    f"(similarity floor {RAG_MIN_SCORE:.2f}). Try rephrasing, or "
                    "upload the relevant document via the *See It Live* tab."
                ),
                chunks=[],
                rewritten_query=search_query,
                original_question=pending,
                typo_correction=typo_correction,
            )
            st.rerun()

        # Step 3: Build context from retrieved chunks
        context_parts = [
            f"[From: {r.get('file_name', 'unknown')} | Chunk {r.get('chunk_index', '?')+1}]\n{r['chunk_text']}"
            for r in results
        ]
        context = "\n\n---\n\n".join(context_parts)

        # Step 4: Pass full conversation history + new context to Claude
        messages_for_claude = [
            {"role": t["role"], "content": t["content"]} for t in history
        ]
        messages_for_claude.append({
            "role": "user",
            "content": (
                f"{pending}\n\n"
                f"---\nRetrieved document chunks for this question "
                f"(via Atlas Vector Search):\n\n{context}"
            ),
        })

        with st.spinner("🤖 Claude is composing an answer…"):
            try:
                rag_response = claude.messages.create(
                    model=model,
                    max_tokens=1024,
                    system=(
                        "You are a helpful assistant answering questions about business "
                        "documents in a multi-turn conversation. Use the retrieved "
                        "document chunks as your ONLY source of truth.\n\n"
                        "SCOPE RULES (strict):\n"
                        "1. If the user names a specific entity (vendor, company, "
                        "person, document), answer ONLY from chunks that actually "
                        "mention that entity. Ignore chunks about other entities — "
                        "do not mix them in, do not compare unless the user asked.\n"
                        "2. If none of the retrieved chunks are about the named "
                        "entity, reply exactly: \"I don't have documents about "
                        "<entity> in your corpus. The closest matches I found are "
                        "from: <list of file_names>.\" Do not invent details.\n"
                        "3. For follow-ups like 'what about pricing?', interpret "
                        "them relative to the vendor or topic discussed in the "
                        "previous turn — never silently switch to a different "
                        "vendor that happens to appear in the chunks.\n"
                        "4. Always cite which document each fact comes from "
                        "(file_name). Be concise and specific."
                    ),
                    messages=messages_for_claude,
                )
                answer = rag_response.content[0].text
                _cm.append_assistant(
                    session_id,
                    content=answer,
                    chunks=results,
                    rewritten_query=search_query,
                    original_question=pending,
                    typo_correction=typo_correction,
                )
                st.rerun()
            except Exception as exc:
                _cm.append_assistant(
                    session_id,
                    content=f"⚠️ Claude API error: {exc}",
                    chunks=results,
                    rewritten_query=search_query,
                    original_question=pending,
                    typo_correction=typo_correction,
                )
                st.rerun()
