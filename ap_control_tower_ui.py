"""
ap_control_tower_ui.py
──────────────────────
Streamlit renderer for the 🛡️ AP Control Tower tab.

Workflow:
  1. KPI strip (counts + $ at risk, computed live from `match_results`)
  2. Invoice picker → run the LangGraph DAG on demand
  3. Final verdict panel (Claude-authored summary + recommended actions)
  4. Specialist agent reports (one expandable card per agent)
  5. 3-Way visual (PO / Receipt / Invoice line items, side-by-side)
  6. Audit trail (recent fraud_audit entries)

State management:
  Run results are cached in st.session_state keyed by box_file_id so
  re-renders don't re-invoke the agents.
"""

from __future__ import annotations

import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import streamlit as st

from agents.graph import run_for_invoice
from box_extractor import (
    DOC_TYPE_INVOICE,
    DOC_TYPE_PO,
    DOC_TYPE_RECEIPT,
    extract_document,
    get_box_client,
    parse_line_items,
)
from mongo_client import (
    _fraud_audit,
    _match_results,
    list_seeded_invoices,
    save_invoice,
    upsert_purchase_order,
    upsert_receipt,
)
from scenario_briefings import get_briefing

# ── Brand / status colors (mirror dashboard.py constants) ────────────────────
BOX_BLUE = "#0061D5"
MONGO_GREEN = "#00684A"
CLAUDE_ORANGE = "#D97706"

VERDICT_COLORS = {
    "approve": "#16A34A",          # green
    "hold_for_review": "#D97706",  # amber
    "block": "#DC2626",            # red
}
VERDICT_ICONS = {
    "approve": "✅",
    "hold_for_review": "⚠️",
    "block": "⛔",
}
VERDICT_LABELS = {
    "approve": "APPROVE",
    "hold_for_review": "HOLD FOR REVIEW",
    "block": "BLOCK",
}

SEVERITY_COLORS = {
    "info": "#6B7280",
    "low": "#3B82F6",
    "medium": "#D97706",
    "high": "#EA580C",
    "critical": "#DC2626",
}

AGENT_LABELS = {
    "three_way_match": ("🔗", "3-Way Match"),
    "duplicate_detector": ("👯", "Duplicate Detector"),
    "vendor_reputation": ("🏢", "Vendor Reputation"),
    "price_anomaly": ("💸", "Price / Qty Anomaly"),
    "fraud_investigator": ("🕵️", "Fraud Investigator"),
    "vendor_onboarding": ("🪪", "Vendor Onboarding"),
    "supervisor": ("🛡️", "Risk Supervisor"),
}


# ── Small HTML helpers ───────────────────────────────────────────────────────

def _verdict_pill(verdict: str, size: str = "md") -> str:
    color = VERDICT_COLORS.get(verdict, "#6B7280")
    icon = VERDICT_ICONS.get(verdict, "•")
    label = VERDICT_LABELS.get(verdict, verdict.upper())
    pad, font = ("4px 10px", "0.85em") if size == "sm" else ("6px 14px", "1em")
    return (f"<span style='display:inline-block; background:{color}; color:white; "
            f"padding:{pad}; border-radius:999px; font-weight:700; "
            f"font-size:{font}; letter-spacing:0.02em;'>"
            f"{icon} {label}</span>")


def _severity_badge(severity: str) -> str:
    color = SEVERITY_COLORS.get(severity, "#6B7280")
    return (f"<span style='display:inline-block; background:{color}15; "
            f"color:{color}; padding:2px 8px; border-radius:4px; "
            f"font-weight:700; font-size:0.7em; letter-spacing:0.05em; "
            f"text-transform:uppercase;'>{severity}</span>")


def _risk_gauge(score: int) -> str:
    """Tiny linear risk gauge — 0..100, color-graded."""
    score = max(0, min(100, int(score or 0)))
    if score < 30:
        color = VERDICT_COLORS["approve"]
    elif score < 70:
        color = VERDICT_COLORS["hold_for_review"]
    else:
        color = VERDICT_COLORS["block"]
    return f"""<div style='margin-top:6px;'>
        <div style='display:flex; justify-content:space-between; font-size:0.75em;
                    color:#6B7280; margin-bottom:2px;'>
            <span>Risk score</span><span style='font-weight:700; color:{color};'>{score}/100</span>
        </div>
        <div style='background:#E5E7EB; border-radius:999px; height:8px; overflow:hidden;'>
            <div style='background:{color}; width:{score}%; height:100%;'></div>
        </div>
    </div>"""


def _flat_html(html: str) -> str:
    """Collapse a multi-line, indented HTML literal to a single physical line.

    Streamlit renders ``st.markdown(..., unsafe_allow_html=True)`` through a
    markdown parser. A blank line inside the block, or an interpolated f-string
    slot that evaluates to empty, hands markdown back control and any
    subsequent 4-space-indented line gets re-parsed as a code block \u2014 which
    is how literal ``</div>`` ends up showing in the audit trail. Flattening
    removes both triggers without forcing every call site to hand-format its
    HTML on one ugly line.
    """
    return " ".join(line.strip() for line in html.splitlines() if line.strip())


def _fmt_local_time(ts: Any, fmt: str = "%H:%M:%S %Z") -> str:
    """Format a MongoDB datetime in the viewer's local timezone.

    MongoDB stores `_created_at` / `_updated_at` as naive UTC datetimes
    (PyMongo's default). The UI ran `strftime` directly on those, which
    silently rendered UTC clock time \u2014 confusing for analysts who think in
    local time. Treat naive values as UTC, then convert to whatever the
    process's local timezone is (`astimezone()` with no arg).
    """
    if not isinstance(ts, datetime):
        return str(ts)[:19] if ts else ""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone().strftime(fmt)


def _scenario_label(inv: dict) -> str:
    scn = inv.get("scenario_id") or "?"
    inv_no = inv.get("invoice_number") or "?"
    vendor = (inv.get("vendor_name") or "?")[:30]
    total = inv.get("total_amount") or 0
    return f"{scn}  ·  {inv_no}  ·  {vendor}  ·  ${total:,.0f}"


# ── Cache for run results so re-renders don't re-invoke the graph ────────────

def _get_or_run(box_file_id: str, force: bool = False) -> dict:
    cache = st.session_state.setdefault("apct_runs", {})
    if not force and box_file_id in cache:
        return cache[box_file_id]
    with st.spinner("🤖 Running 4 specialists + 3 agents..."):
        started = time.time()
        final = run_for_invoice(box_file_id)
        final["_elapsed_s"] = round(time.time() - started, 2)
    cache[box_file_id] = final
    return final


# ── Public entry point ───────────────────────────────────────────────────────

def render_ap_control_tower(logos: dict[str, str]) -> None:
    """Render the full AP Control Tower tab. `logos` carries the rendered
    `<img>` HTML strings for BOX_LOGO, MONGO_LOGO, CLAUDE_LOGO, LANGCHAIN_LOGO."""
    st.subheader("🛡️ AP Control Tower")
    st.markdown(
        "Four specialists and three Claude-powered agents inspect every invoice "
        "for fraud and policy violations. **LangGraph** orchestrates the "
        "fan-out / fan-in; **Claude** is the final judge; **MongoDB Atlas** is "
        "both the data plane and the audit trail."
    )

    _render_pipeline_strip(logos)
    st.markdown("---")
    _render_workflow_diagram(logos)
    st.markdown("---")
    _render_kpi_strip()
    st.markdown("---")
    _render_live_fire_panel()
    st.markdown("---")
    _render_runner_panel()


def _render_pipeline_strip(logos: dict[str, str]) -> None:
    """Mini horizontal pipeline showing which partner powers which stage."""
    stages = [
        (logos.get("box", "📦"), "Box AI", "extracts PO / Receipt / Invoice", BOX_BLUE),
        ("🦜", "LangGraph", "fans out → 4 specialist agents", CLAUDE_ORANGE),
        (logos.get("claude", "🧠"), "Claude", "judges verdict + writes summary", CLAUDE_ORANGE),
        (logos.get("mongo", "🍃"), "MongoDB", "persists verdicts + audit trail", MONGO_GREEN),
    ]
    cols = st.columns(len(stages) * 2 - 1)
    for i, (logo, name, desc, color) in enumerate(stages):
        with cols[i * 2]:
            st.markdown(
                f"""<div style='border:2px solid {color}30; background:{color}08;
                                border-radius:8px; padding:10px 12px; text-align:center;
                                height:96px;'>
                    <div style='margin-bottom:4px;'>{logo}</div>
                    <div style='font-weight:700; color:{color}; font-size:0.85em;'>{name}</div>
                    <div style='font-size:0.72em; color:#666;'>{desc}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        if i < len(stages) - 1:
            with cols[i * 2 + 1]:
                st.markdown(
                    "<div style='display:flex; align-items:center; justify-content:center; "
                    "height:96px; font-size:1.5em; color:#9CA3AF;'>→</div>",
                    unsafe_allow_html=True,
                )


def _render_workflow_diagram(logos: dict[str, str]) -> None:
    """LangGraph DAG visualization — what runs when you hit ▶ Run.

    Hybrid conditional flow (top → bottom):
        Invoice + PO + Receipt  →  LangGraph fan-out
           ↓ ↓ ↓ ↓ (parallel)
        Tier 1 — 4 specialist agents (each cites its data source)
           ↓ ↓ ↓ ↓ (fan-in)
        Claude Risk Supervisor — preliminary verdict
           ↓                                  ↓
        approve                       hold_for_review / block
           ↓                                  ↓
           │              Tier 2 — 2 investigators (parallel, memory-augmented)
           │                                  ↓ ↓ (fan-in)
           └────────────►  Finalize node  ◄───┘
                                ↓
                MongoDB Atlas (match_results + fraud_audit)
    """
    box_logo = logos.get("box", "📦")
    claude_logo = logos.get("claude", "🧠")
    mongo_logo = logos.get("mongo", "🍃")

    specialists = [
        ("🔗", "3-Way Match", "invoice ↔ PO ↔ receipt",
         "totals, line items, quantities", "#2563EB"),
        ("👯", "Duplicate Detective", "scans recent invoices",
         "near-dup amount + vendor + period", "#7C3AED"),
        ("🏢", "Vendor Reputation", "Atlas Vector Search",
         "look-alike vendor names via embeddings", MONGO_GREEN),
        ("💸", "Price / Qty Anomaly", "historical norms",
         "unit price drift, qty mismatch vs receipt", "#DC2626"),
    ]
    investigators = [
        ("🕵️", "Fraud Investigator", "Claude · memory-augmented",
         "Correlates signals across all four specialists, names the likely "
         "fraud pattern (impersonation · duplicate · price creep · split "
         "billing), and recommends investigative next steps for AP.",
         "#B91C1C"),
        ("🪪", "Vendor Onboarding", "Claude · memory-augmented",
         "Due-diligence on new or fuzzy-matched vendors — produces a risk "
         "profile and an onboarding checklist (W-9 · bank verification · "
         "EIN) before the vendor's first payment is released.",
         "#0E7490"),
    ]

    st.markdown("### 🧬 How the agent team works")
    st.caption(
        "**LangGraph** runs four specialists in parallel and Claude issues a "
        "preliminary verdict. Clean invoices skip straight to persistence; "
        "**hold_for_review / block** verdicts fan out to two memory-augmented "
        "Claude investigators that pull priors from MongoDB before writing the "
        "case file."
    )

    # ── Row 1: input documents ────────────────────────────────────────────────
    in_cols = st.columns([1, 1, 1])
    for col, (icon, label, sub) in zip(in_cols, [
        (box_logo, "Invoice", "the document under review"),
        (box_logo, "Purchase Order", "what was authorized"),
        (box_logo, "Receipt", "what was actually delivered"),
    ]):
        col.markdown(
            f"""<div style='border:2px solid {BOX_BLUE}30; background:{BOX_BLUE}08;
                            border-radius:8px; padding:10px 12px; text-align:center; height:88px;'>
                <div style='margin-bottom:2px; font-size:1.1em;'>{icon}</div>
                <div style='font-weight:700; color:{BOX_BLUE}; font-size:1.0em;'>{label}</div>
                <div style='font-size:0.85em; color:#666;'>{sub}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    # ── Arrow + LangGraph orchestrator bar ────────────────────────────────────
    st.markdown(
        f"""<div style='text-align:center; color:#9CA3AF; font-size:1.3em;
                        margin:4px 0;'>↓</div>
        <div style='border:2px dashed {CLAUDE_ORANGE}66; background:{CLAUDE_ORANGE}10;
                    border-radius:8px; padding:10px 14px; text-align:center;
                    color:{CLAUDE_ORANGE}; font-weight:700; font-size:1.05em;
                    letter-spacing:0.02em;'>
            🦜 LangGraph orchestrator&nbsp;·&nbsp;fan-out to 4 specialists in parallel
        </div>
        <div style='text-align:center; color:#9CA3AF; font-size:1.3em;
                    margin:4px 0;'>↓ ↓ ↓ ↓</div>""",
        unsafe_allow_html=True,
    )

    # ── Row 2: four specialists in parallel ──────────────────────────────────
    spec_cols = st.columns(4)
    for col, (icon, name, src, desc, color) in zip(spec_cols, specialists):
        col.markdown(
            f"""<div style='border:2px solid {color}40; background:{color}08;
                            border-radius:8px; padding:12px 14px; height:152px;
                            display:flex; flex-direction:column; justify-content:space-between;'>
                <div>
                    <div style='font-size:1.25em;'>{icon}
                        <span style='font-weight:700; color:{color}; font-size:0.82em;
                                     letter-spacing:0.01em;'>{name}</span>
                    </div>
                    <div style='font-size:0.88em; color:#555; margin-top:6px;'>{desc}</div>
                </div>
                <div style='font-size:0.78em; color:{color}; font-weight:600;
                            text-transform:uppercase; letter-spacing:0.04em;
                            border-top:1px solid {color}25; padding-top:6px;'>
                    ↳ {src}
                </div>
            </div>""",
            unsafe_allow_html=True,
        )

    # ── Fan-in into the Claude Risk Supervisor (preliminary verdict) ─────────
    st.markdown(
        f"""<div style='text-align:center; color:#9CA3AF; font-size:1.3em;
                        margin:4px 0;'>↘ ↓ ↓ ↙</div>
        <div style='border:2px solid {CLAUDE_ORANGE}; background:{CLAUDE_ORANGE}12;
                    border-radius:8px; padding:12px 16px; text-align:center;'>
            <div style='font-size:1.15em; margin-bottom:4px;'>{claude_logo}
                <span style='font-weight:700; color:{CLAUDE_ORANGE};
                             font-size:0.95em;'>Claude Risk Supervisor</span>
                <span style='color:#6B7280; font-size:0.78em; font-weight:500;'>
                    &nbsp;· preliminary verdict
                </span>
            </div>
            <div style='font-size:0.9em; color:#555;'>
                reads all 4 specialist reports → picks Approve / Hold / Block →
                writes plain-English summary + recommended actions
            </div>
        </div>""",
        unsafe_allow_html=True,
    )

    # ── Conditional fan-out: approve ⇒ finalize, hold/block ⇒ investigators ──
    # Stacked layout (not side-by-side) so the arrows beneath hold/block
    # unambiguously originate from hold/block and fan to BOTH Tier 2 cards.
    approve_green = VERDICT_COLORS["approve"]
    st.markdown(
        f"""<div style='text-align:center; color:#9CA3AF; font-size:1.3em;
                        margin:4px 0;'>↓</div>
        <div style='border:2px dashed {CLAUDE_ORANGE}66; background:{CLAUDE_ORANGE}10;
                    border-radius:8px; padding:10px 14px; text-align:center;
                    color:{CLAUDE_ORANGE}; font-weight:700; font-size:1.05em;
                    letter-spacing:0.02em; margin-bottom:8px;'>
            🦜 LangGraph conditional edge&nbsp;·&nbsp;supervisor verdict picks one of two paths
        </div>
        <!-- Path A: approve — bypass Tier 2 entirely -->
        <div style='border:2px solid {approve_green}40;
                    background:{approve_green}10; border-radius:8px;
                    padding:10px 14px; margin-bottom:6px;'>
            <span style='color:{approve_green}; font-weight:700;
                         font-size:1.0em;'>
                ↙ approve &nbsp;·&nbsp; ⏭️ skip Tier 2
            </span>
            <span style='color:#555; font-size:0.9em; margin-left:8px;'>
                Clean invoice goes straight to <b>Finalize</b> below
                (no extra Claude calls).
            </span>
        </div>
        <!-- Path B: hold/block — full-width bar above Tier 2 so the
             fan-out arrows below clearly originate from this card. -->
        <div style='border:2px dashed {CLAUDE_ORANGE}66;
                    background:{CLAUDE_ORANGE}10; border-radius:8px;
                    padding:10px 14px;'>
            <span style='color:{CLAUDE_ORANGE}; font-weight:700;
                         font-size:1.0em;'>
                hold / block ↘ &nbsp;·&nbsp; fan out to <u>both</u> investigators in parallel
            </span>
            <span style='color:#555; font-size:0.9em; margin-left:8px;'>
                Each Tier 2 agent pulls priors from
                <code style='background:transparent; color:{CLAUDE_ORANGE};
                             font-size:1em;'>match_results</code>
                and writes its case file before Finalize.
            </span>
        </div>
        <!-- Arrows aligned with Tier 2 card centers (25% and 75% of full
             width) — both originate from the hold/block bar above. -->
        <div style='display:flex; margin:6px 0 2px 0;'>
            <div style='flex:1; text-align:center; color:{CLAUDE_ORANGE};
                        font-size:1.4em; font-weight:700;'>↓</div>
            <div style='flex:1; text-align:center; color:{CLAUDE_ORANGE};
                        font-size:1.4em; font-weight:700;'>↓</div>
        </div>""",
        unsafe_allow_html=True,
    )

    # ── Row 3: two memory-augmented investigators in parallel ────────────────
    inv_cols = st.columns(2)
    for col, (icon, name, src, desc, color) in zip(inv_cols, investigators):
        col.markdown(
            f"""<div style='border:2px solid {color}40; background:{color}08;
                            border-radius:8px; padding:12px 14px;'>
                <div style='font-size:1.3em;'>{icon}
                    <span style='font-weight:700; color:{color}; font-size:0.8em;
                                 letter-spacing:0.01em;'>{name}</span>
                </div>
                <div style='font-size:0.9em; color:#555; margin-top:6px;'>{desc}</div>
                <div style='font-size:0.78em; color:{color}; font-weight:600;
                            text-transform:uppercase; letter-spacing:0.04em;
                            border-top:1px solid {color}25; padding-top:6px;
                            margin-top:10px;'>
                    ↳ {src} · 🧠 priors from <code style='background:transparent;
                                                          color:{color}; font-size:1em;'>match_results</code>
                    · 📝 case note → <code style='background:transparent;
                                                  color:{color}; font-size:1em;'>fraud_audit</code> (via finalize)
                </div>
            </div>""",
            unsafe_allow_html=True,
        )

    # ── Fan-in into the finalize node (single persistence point) ─────────────
    st.markdown(
        f"""<div style='text-align:center; color:#9CA3AF; font-size:1.3em;
                        margin:6px 0;'>↘ ↙</div>
        <div style='border:2px solid {MONGO_GREEN}; background:{MONGO_GREEN}10;
                    border-radius:8px; padding:10px 14px; text-align:center;'>
            <span style='font-weight:700; color:{MONGO_GREEN}; font-size:1.05em;'>
                💾 Finalize node
            </span>
            <span style='color:#555; font-size:0.9em;'>
                &nbsp;· persists supervisor verdict + every agent report
                (Tier 1 + Tier 2 when fired)
            </span>
        </div>
        <div style='text-align:center; color:#9CA3AF; font-size:1.3em;
                    margin:4px 0;'>↓</div>""",
        unsafe_allow_html=True,
    )

    # ── Persistence row ──────────────────────────────────────────────────────
    persist_cols = st.columns(2)
    for col, (label, sub) in zip(persist_cols, [
        ("match_results", "verdict, risk score, every signal · agent memory source"),
        ("fraud_audit", "supervisor narrative — analyst-ready trail"),
    ]):
        col.markdown(
            f"""<div style='border:2px solid {MONGO_GREEN}40; background:{MONGO_GREEN}08;
                            border-radius:8px; padding:10px 14px; text-align:center; height:78px;'>
                <div style='font-weight:700; color:{MONGO_GREEN}; font-size:1.0em;'>
                    {mongo_logo} <code style='background:transparent; color:{MONGO_GREEN};
                                              font-size:1.0em;'>{label}</code>
                </div>
                <div style='font-size:0.85em; color:#666; margin-top:4px;'>{sub}</div>
            </div>""",
            unsafe_allow_html=True,
        )


def _invoice_identity_key(row: dict) -> str:
    """Logical identity for an invoice — collapses re-uploads of the same
    physical document (each gets a new Box file id) into a single row for
    KPI / feed purposes. Falls back to `invoice_box_file_id` when the
    invoice identifiers are missing."""
    vendor = (row.get("vendor_name") or "").strip().lower()
    number = (row.get("invoice_number") or "").strip().lower()
    if vendor and number:
        return f"{vendor}::{number}"
    return f"box::{row.get('invoice_box_file_id') or row.get('box_file_id') or row.get('_id')}"


def _dedupe_latest_per_invoice(rows: list[dict]) -> list[dict]:
    """Keep only the most recent row per logical invoice (re-runs collapse
    to their latest verdict). Assumes `rows` carries `_updated_at`."""
    by_key: dict[str, dict] = {}
    for r in rows:
        k = _invoice_identity_key(r)
        prev = by_key.get(k)
        if prev is None or (r.get("_updated_at") or 0) >= (prev.get("_updated_at") or 0):
            by_key[k] = r
    return list(by_key.values())


def _render_kpi_strip() -> None:
    """Roll-up metrics drawn live from `match_results`. Re-runs of the same
    invoice (same vendor + invoice number) collapse to their latest verdict
    so retrying a file doesn't inflate the counts or `$ at risk`."""
    results = list(_match_results().find(
        {},
        {
            "verdict": 1, "total_amount": 1, "risk_score": 1,
            "invoice_number": 1, "vendor_name": 1, "invoice_box_file_id": 1,
            "_updated_at": 1,
        },
    ))
    deduped = _dedupe_latest_per_invoice(results)
    raw_total = len(results)
    total = len(deduped)
    blocked = sum(1 for r in deduped if r.get("verdict") == "block")
    held = sum(1 for r in deduped if r.get("verdict") == "hold_for_review")
    approved = sum(1 for r in deduped if r.get("verdict") == "approve")
    at_risk = sum(float(r.get("total_amount") or 0)
                 for r in deduped if r.get("verdict") in ("block", "hold_for_review"))

    runs_label = "📊 Invoices"
    runs_help = (
        f"Unique invoices (vendor + invoice number). "
        f"{raw_total} total runs in `match_results`, "
        f"{raw_total - total} were re-runs of an existing invoice."
        if raw_total != total else "Unique invoices (vendor + invoice number)."
    )
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(runs_label, total, help=runs_help)
    k2.metric("⛔ Blocked", blocked)
    k3.metric("⚠️ On hold", held)
    k4.metric("✅ Approved", approved)
    k5.metric("💰 $ at risk", f"${at_risk:,.0f}")

    _render_recent_runs_feed()


def _render_recent_runs_feed(limit: int = 8) -> None:
    """Most recent `match_results` rows so a fresh live-fire run shows up
    immediately below the KPI counters instead of being hidden in aggregate.
    Live-fire entries (scenario_id == 'LIVE') are tagged with a badge.
    Re-runs of the same invoice collapse to their latest verdict."""
    # Pull a wider window than `limit` then dedupe so we still have `limit`
    # distinct invoices to show even if the tail is mostly re-runs.
    rows = list(
        _match_results()
        .find(
            {},
            {
                "invoice_number": 1, "vendor_name": 1, "verdict": 1,
                "total_amount": 1, "risk_score": 1, "scenario_id": 1,
                "invoice_box_file_id": 1, "_updated_at": 1,
            },
        )
        .sort("_updated_at", -1)
        .limit(limit * 4)
    )
    if not rows:
        return

    deduped = sorted(
        _dedupe_latest_per_invoice(rows),
        key=lambda r: r.get("_updated_at") or 0,
        reverse=True,
    )[:limit]

    live_count = sum(1 for r in deduped if r.get("scenario_id") == "LIVE")
    header = f"📜 Recent runs (live) — last {len(deduped)}"
    if live_count:
        header += f" · {live_count} 🔥 live-fire"
    with st.expander(header, expanded=False):
        _render_recent_runs_rows(deduped)


def _render_recent_runs_rows(rows: list[dict]) -> None:
    parts = ["<div style='display:flex; flex-direction:column; gap:4px;'>"]
    for r in rows:
        verdict = r.get("verdict") or "?"
        colour = VERDICT_COLORS.get(verdict, "#6B7280")
        icon = VERDICT_ICONS.get(verdict, "•")
        label = VERDICT_LABELS.get(verdict, verdict.upper())
        amt = float(r.get("total_amount") or 0)
        risk = int(r.get("risk_score") or 0)
        is_live = r.get("scenario_id") == "LIVE"
        badge = (
            "<span style='background:#DC2626; color:white; font-size:0.7em; "
            "padding:1px 6px; border-radius:8px; margin-left:6px; "
            "font-weight:700;'>LIVE</span>"
        ) if is_live else (
            f"<span style='background:#E5E7EB; color:#374151; font-size:0.7em; "
            f"padding:1px 6px; border-radius:8px; margin-left:6px;'>"
            f"{r.get('scenario_id', '')}</span>"
            if r.get("scenario_id") else ""
        )
        when_str = _fmt_local_time(r.get("_updated_at"))
        parts.append(
            f"<div style='display:flex; justify-content:space-between; "
            f"align-items:center; padding:6px 10px; "
            f"border-left:3px solid {colour}; background:#F9FAFB; "
            f"border-radius:4px; font-size:0.88em;'>"
            f"<span><b>{icon} {label}</b>"
            f"<span style='color:#6B7280; margin-left:8px;'>"
            f"{r.get('invoice_number', '?')} · {r.get('vendor_name', '?')}"
            f"</span>{badge}</span>"
            f"<span style='color:#374151;'>${amt:,.0f}"
            f"<span style='color:#9CA3AF; margin-left:10px;'>risk {risk}</span>"
            f"<span style='color:#9CA3AF; margin-left:10px;'>{when_str}</span>"
            f"</span></div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _render_runner_panel() -> None:
    """Invoice picker + Run button + verdict / reports / visual / audit."""
    all_invoices = list_seeded_invoices(
        projection={"_id": 0, "box_file_id": 1, "scenario_id": 1,
                    "invoice_number": 1, "vendor_name": 1, "total_amount": 1},
        sort=[("scenario_id", 1), ("invoice_number", 1)],
    )

    # Some scenarios (e.g. S3 duplicate-pair) seed multiple invoices so the
    # detective has something to find on file. The picker should expose ONE
    # row per scenario — the "new arrival" the analyst is reviewing. Keep the
    # alphabetically-last invoice_number per scenario_id (e.g. INV-1003-B over
    # INV-1003), which is the suspect copy of any duplicate pair.
    by_scn: dict[str, dict] = {}
    for inv in all_invoices:
        scn = inv.get("scenario_id")
        if scn not in by_scn or (inv.get("invoice_number") or "") > (
            by_scn[scn].get("invoice_number") or ""
        ):
            by_scn[scn] = inv
    invoices = sorted(by_scn.values(), key=lambda d: d.get("scenario_id") or "")

    if not invoices:
        st.warning(
            "No scenario invoices found in MongoDB. Run "
            "`python seed_3way_scenarios.py` to load the demo data."
        )
        return

    st.markdown("### Run an invoice through the agent team")
    pick_col, run_col, all_col = st.columns([4, 1, 1], vertical_alignment="bottom")
    with pick_col:
        idx = st.selectbox(
            "Pick a scenario invoice",
            range(len(invoices)),
            format_func=lambda i: _scenario_label(invoices[i]),
            key="apct_pick",
        )
    with run_col:
        run_one = st.button("▶ Run", use_container_width=True, type="primary",
                            key="apct_run_one")
    with all_col:
        run_all = st.button("▶▶ Run all", use_container_width=True,
                            key="apct_run_all",
                            help="Run every seeded scenario invoice and show a verdict matrix")

    picked = invoices[idx]
    if run_all:
        # Run the whole bundle, then rerun so the top KPI strip picks up
        # the fresh `match_results` rows the agents just wrote. The batch
        # view itself is replayed below from `apct_runs` (cache hit on
        # the second pass means no extra agent work).
        _render_batch(invoices)
        st.session_state["apct_scenario_batch"] = {
            "box_file_ids": [inv["box_file_id"] for inv in invoices],
        }
        st.rerun()

    # Replay the most recent "Run all" from cache after a rerun so the
    # batch view survives the auto-refresh. Skipped when the user fires
    # ▶ Run on a single scenario (we want to drill into that one instead).
    batch_meta = st.session_state.get("apct_scenario_batch")
    if batch_meta and not run_one:
        cached_ids = set(batch_meta.get("box_file_ids") or [])
        replay = [inv for inv in invoices if inv["box_file_id"] in cached_ids]
        if replay:
            _render_batch(replay)
            return

    # Always show the briefing for the picked scenario — even before the user
    # hits Run — so the audience knows what to listen for.
    briefing = get_briefing(picked.get("scenario_id"))
    if briefing:
        _render_scenario_briefing(picked, briefing)

    if run_one:
        # Drop any prior batch replay so the picker view takes over, then
        # populate the cache + rerun so the KPI strip refreshes.
        st.session_state.pop("apct_scenario_batch", None)
        _get_or_run(picked["box_file_id"], force=True)
        st.rerun()

    if picked["box_file_id"] in st.session_state.get("apct_runs", {}):
        final = _get_or_run(picked["box_file_id"], force=False)
        if final.get("error"):
            st.error(f"❌ {final['error']}")
            return
        _render_verdict_panel(final)
        if briefing:
            _render_briefing_vs_actual(briefing, final)
        st.markdown("---")
        _render_agent_reports(final)
        st.markdown("---")
        _render_three_way_visual(final)
        st.markdown("---")
        _render_audit_trail(picked["box_file_id"])
    else:
        st.info("👉 Pick an invoice above and hit **Run** to watch the 4 specialists and 3 agents fire.")


# ── Scenario briefings (story / red flags / expected verdict) ───────────────

def _render_scenario_briefing(picked: dict, briefing: dict) -> None:
    """Pre-run panel: tells the audience what to listen for on this scenario."""
    scn = picked.get("scenario_id", "?")
    verdict = briefing["expected_verdict"]
    v_color = VERDICT_COLORS.get(verdict, "#6B7280")
    docs = briefing["documents"]

    # Document availability chips
    def _doc_chip(label: str, present: bool) -> str:
        bg = f"{BOX_BLUE}15" if present else "#FEE2E2"
        fg = BOX_BLUE if present else "#B91C1C"
        mark = "✓" if present else "✗"
        return (f"<span style='display:inline-block; background:{bg}; color:{fg}; "
                f"padding:2px 8px; border-radius:4px; font-size:0.72em; "
                f"font-weight:700; margin-right:6px;'>{mark} {label}</span>")

    doc_html = (_doc_chip("Invoice", docs["invoice"]) +
                _doc_chip("PO", docs["po"]) +
                _doc_chip("Receipt", docs["receipt"]))

    flags_html = "".join(
        f"<li style='margin:4px 0; font-size:0.85em; color:#374151;'>"
        f"<b>{_agent_short_label(rf['agent'])}:</b> {rf['label']}</li>"
        for rf in briefing["red_flags"]
    ) or ("<li style='margin:4px 0; font-size:0.85em; color:#6B7280; "
          "font-style:italic;'>None — this is a clean control case. "
          "Agents should not raise any signals.</li>")

    st.markdown(
        f"""<div style='border:1px solid #E5E7EB; border-left:5px solid {v_color};
                        border-radius:6px; padding:14px 18px; margin:12px 0;
                        background:#FFFFFF;'>
            <div style='display:flex; justify-content:space-between;
                        align-items:center; margin-bottom:8px; flex-wrap:wrap; gap:8px;'>
                <div>
                    <span style='font-size:0.72em; color:#6B7280; font-weight:700;
                                 letter-spacing:0.08em;'>SCENARIO {scn}</span>
                    <div style='font-size:1.05em; font-weight:700; color:#111;
                                margin-top:2px;'>📖 {briefing['title']}</div>
                </div>
                <div style='display:flex; align-items:center; gap:8px;'>
                    <span style='font-size:0.72em; color:#6B7280; font-weight:600;
                                 text-transform:uppercase; letter-spacing:0.04em;'>
                        Expected
                    </span>
                    {_verdict_pill(verdict, size="sm")}
                </div>
            </div>
            <div style='font-size:0.85em; color:#1F2937; line-height:1.5;
                        margin-bottom:10px;'>
                <i>{briefing['tagline']}</i><br>{briefing['story']}
            </div>
            <div style='margin-bottom:8px;'>{doc_html}</div>
            <div style='font-size:0.72em; color:#6B7280; font-weight:700;
                        text-transform:uppercase; letter-spacing:0.06em;
                        margin-top:10px; margin-bottom:4px;'>
                🚩 Red flags planted
            </div>
            <ul style='margin:0 0 8px 18px; padding:0;'>{flags_html}</ul>
            <div style='font-size:0.78em; color:#6B7280; border-top:1px solid #F3F4F6;
                        padding-top:8px; margin-top:8px;'>
                <b style='color:#374151;'>Why this matters:</b> {briefing['why']}
            </div>
        </div>""",
        unsafe_allow_html=True,
    )


def _agent_short_label(agent_key: str) -> str:
    """Compact label for the briefing list (e.g. '3-Way Match')."""
    icon, name = AGENT_LABELS.get(agent_key, ("•", agent_key))
    return f"{icon} {name}"


def _render_briefing_vs_actual(briefing: dict, final: dict) -> None:
    """Post-run panel: did the agents catch what we planted?"""
    expected = briefing["expected_verdict"]
    actual = (final.get("final_verdict") or {}).get("verdict", "approve")
    verdict_match = expected == actual

    # Collect all signal codes + messages across all agent reports for matching
    all_signals: list[tuple[str, str, str]] = []  # (agent, code, message)
    for rep in (final.get("reports") or []):
        a = rep.get("agent", "")
        for sig in (rep.get("signals") or []):
            all_signals.append((a, str(sig.get("code", "")).lower(),
                                str(sig.get("message", "")).lower()))

    def _flag_caught(rf: dict) -> bool:
        needles = [n.lower() for n in rf["match"]]
        agent = rf["agent"]
        for a, code, msg in all_signals:
            if a != agent:
                continue
            hay = f"{code} {msg}"
            if any(n in hay for n in needles):
                return True
        return False

    rows = []
    for rf in briefing["red_flags"]:
        caught = _flag_caught(rf)
        icon = "✅" if caught else "❌"
        color = "#16A34A" if caught else "#DC2626"
        rows.append(
            f"<tr><td style='padding:6px 10px; font-size:0.82em; color:{color}; "
            f"font-weight:700; width:38px;'>{icon}</td>"
            f"<td style='padding:6px 10px; font-size:0.82em; color:#374151;'>"
            f"<b>{_agent_short_label(rf['agent'])}:</b> {rf['label']}</td></tr>"
        )

    if not briefing["red_flags"]:
        # Clean case: success = no false positives raised
        any_signal = bool(all_signals)
        icon = "✅" if not any_signal else "⚠️"
        color = "#16A34A" if not any_signal else "#D97706"
        msg = ("No signals raised — clean case correctly approved."
               if not any_signal else
               f"{len(all_signals)} signal(s) raised on a clean case — "
               "possible false positive.")
        rows.append(
            f"<tr><td style='padding:6px 10px; font-size:0.82em; color:{color}; "
            f"font-weight:700; width:38px;'>{icon}</td>"
            f"<td style='padding:6px 10px; font-size:0.82em; color:#374151;'>"
            f"{msg}</td></tr>"
        )

    v_icon = "✅" if verdict_match else "⚠️"
    v_color = "#16A34A" if verdict_match else "#D97706"
    v_text = ("Verdict matches expectation."
              if verdict_match else
              f"Expected <b>{VERDICT_LABELS.get(expected)}</b>, got "
              f"<b>{VERDICT_LABELS.get(actual)}</b>.")

    st.markdown(
        f"""<div style='border:1px solid #E5E7EB; border-radius:6px;
                        padding:12px 16px; margin:12px 0; background:#F9FAFB;'>
            <div style='font-size:0.72em; color:#6B7280; font-weight:700;
                        text-transform:uppercase; letter-spacing:0.06em;
                        margin-bottom:6px;'>
                🎯 Did the agents catch it?
            </div>
            <table style='width:100%; border-collapse:collapse;'>{''.join(rows)}
                <tr><td colspan='2' style='border-top:1px solid #E5E7EB;
                                            padding-top:8px; margin-top:6px;
                                            font-size:0.82em;'>
                    <span style='color:{v_color}; font-weight:700;'>{v_icon}</span>
                    &nbsp;{v_text}
                </td></tr>
            </table>
        </div>""",
        unsafe_allow_html=True,
    )


# ── Verdict panel ────────────────────────────────────────────────────────────

def _render_verdict_panel(final: dict) -> None:
    fv = final.get("final_verdict") or {}
    inv = final.get("invoice") or {}
    verdict = fv.get("verdict", "approve")
    color = VERDICT_COLORS.get(verdict, "#6B7280")
    decided_by = fv.get("decided_by", "?")
    elapsed = final.get("_elapsed_s", "?")

    left, right = st.columns([3, 2])
    with left:
        st.markdown(
            _flat_html(f"""<div style='border-left:6px solid {color}; background:{color}08;
                            padding:14px 18px; border-radius:6px;'>
                <div style='display:flex; align-items:center; gap:12px;
                            margin-bottom:8px;'>
                    {_verdict_pill(verdict)}
                    <span style='color:#6B7280; font-size:0.85em;'>
                      decided by <b style='color:#111;'>{decided_by}</b>
                      &middot; {elapsed}s end-to-end
                    </span>
                </div>
                <div style='font-size:0.95em; line-height:1.45; color:#1F2937;'>
                  {fv.get('summary', 'No summary.')}
                </div>
            </div>"""),
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.markdown("**Recommended actions**")
        for action in (fv.get("recommended_actions") or []):
            st.markdown(f"- {action}")

    with right:
        st.markdown(
            _flat_html(f"""<div style='border:1px solid #E5E7EB; border-radius:6px;
                            padding:12px 14px; height:100%;'>
                <div style='font-size:0.8em; color:#6B7280; text-transform:uppercase;
                            letter-spacing:0.05em; font-weight:600;'>Invoice</div>
                <div style='font-size:1.1em; font-weight:700; color:#111; margin-top:2px;'>
                  {inv.get('invoice_number', '?')}
                </div>
                <div style='font-size:0.85em; color:#374151; margin-top:6px;'>
                  <b>Vendor:</b> {inv.get('vendor_name', '?')}<br>
                  <b>PO:</b> {inv.get('po_reference') or '<i>(none)</i>'}<br>
                  <b>Total:</b> ${float(inv.get('total_amount') or 0):,.2f}
                </div>
                {_risk_gauge(fv.get('risk_score', 0))}
            </div>"""),
            unsafe_allow_html=True,
        )


# ── Specialist agent reports ─────────────────────────────────────────────────

def _render_agent_reports(final: dict) -> None:
    st.markdown("### Specialist agent reports")
    reports = final.get("reports") or []
    by_name = {r.get("agent"): r for r in reports}
    sup_verdict = (final.get("final_verdict") or {}).get("verdict")

    # Tier 1 — four specialists run in parallel on intake state.
    tier1 = ["three_way_match", "duplicate_detector",
             "vendor_reputation", "price_anomaly"]
    # Tier 2 — investigators only fire when the supervisor escalates.
    tier2 = ["fraud_investigator", "vendor_onboarding"]

    st.caption("Tier 1 · specialists")
    cols = st.columns(2)
    for i, name in enumerate(tier1):
        report = by_name.get(name)
        if not report:
            continue
        with cols[i % 2]:
            _render_agent_card(report)

    fired_tier2 = [n for n in tier2 if by_name.get(n)]
    if fired_tier2:
        st.caption("Tier 2 · investigators — fired because supervisor escalated")
        inv_cols = st.columns(2)
        for i, name in enumerate(tier2):
            report = by_name.get(name)
            if not report:
                continue
            with inv_cols[i % 2]:
                _render_agent_card(report)
    elif sup_verdict == "approve":
        # Show an explicit "Tier 2 skipped" affordance so the audience can see
        # the conditional edge in action even on a clean invoice.
        st.caption("Tier 2 · investigators")
        st.markdown(
            f"""<div style='border:1px dashed #D1D5DB; border-radius:6px;
                            padding:12px 16px; background:#F9FAFB;
                            color:#6B7280; font-size:0.95em;'>
                ⏭️ Supervisor verdict was <b>approve</b> — the conditional
                edge skipped the Fraud Investigator and Vendor Onboarding
                agents. Investigators only fire when the supervisor returns
                <code style='background:transparent;'>hold_for_review</code>
                or <code style='background:transparent;'>block</code>.
            </div>""",
            unsafe_allow_html=True,
        )


def _render_agent_card(report: dict) -> None:
    icon, label = AGENT_LABELS.get(report.get("agent", ""), ("•", report.get("agent", "?")))
    verdict = report.get("verdict", "approve")
    color = VERDICT_COLORS.get(verdict, "#6B7280")
    signals = report.get("signals") or []
    elapsed = report.get("elapsed_ms", 0)
    detail = report.get("detail") or {}

    st.markdown(
        f"""<div style='border:1px solid #E5E7EB; border-left:4px solid {color};
                        border-radius:6px; padding:14px 16px; margin-bottom:10px;
                        background:#FFFFFF;'>
            <div style='display:flex; justify-content:space-between;
                        align-items:center; margin-bottom:8px;'>
                <div style='font-weight:700; font-size:1.05em; color:#111;'>
                    {icon} {label}
                </div>
                {_verdict_pill(verdict, size="sm")}
            </div>
            <div style='font-size:0.95em; color:#4B5563; margin-bottom:8px;'>
                {report.get('summary', '')}
                <span style='color:#9CA3AF;'>&middot; {elapsed} ms</span>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )
    if signals:
        with st.expander(f"🔍 {len(signals)} signal(s) — why this verdict", expanded=True):
            for s in signals:
                st.markdown(
                    f"""<div style='border-left:3px solid
                                {SEVERITY_COLORS.get(s.get('severity'),'#6B7280')};
                                padding:8px 12px; margin:6px 0; background:#F9FAFB;
                                border-radius:4px;'>
                        <div style='display:flex; align-items:center; gap:8px;
                                    margin-bottom:4px;'>
                            {_severity_badge(s.get('severity','info'))}
                            <code style='font-size:0.88em; color:#374151;'>
                                {s.get('code','?')}
                            </code>
                        </div>
                        <div style='font-size:0.95em; color:#1F2937;'>
                            {s.get('message','')}
                        </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

    # Memory citations: surface what the investigator pulled from MongoDB.
    priors = detail.get("priors_consulted") or []
    history = detail.get("vendor_history") or []
    if priors or history:
        _render_memory_citations(priors=priors, history=history)


def _render_memory_citations(*, priors: list[dict] | None = None,
                              history: list[dict] | None = None) -> None:
    """Render the 'agent memory' panel — what the investigator pulled from
    MongoDB's `match_results` and actually used to inform the verdict.

    Only priors that contributed to a signal are surfaced here (filtered
    upstream by `_filter_relevant_priors` in the Fraud Investigator, and
    by strict vendor_name match in the Vendor Onboarding history lookup).
    Raw `find_similar_cases` hits that didn't feed any signal are dropped
    so the audit trail is honest about what informed the decision.
    """
    rows = priors or history or []
    if not rows:
        return
    label = ("relevant priors used in this decision" if priors
             else "prior interactions with this vendor")
    with st.expander(f"🧠 Agent memory · {len(rows)} {label}", expanded=False):
        st.caption(
            "Only the rows that actually informed a memory signal are shown — "
            "cross-vendor hits that didn't cluster into a pattern are omitted."
        )
        for row in rows[:10]:
            verdict = row.get("verdict") or "—"
            color = VERDICT_COLORS.get(verdict, "#6B7280")
            inv = row.get("invoice_number") or row.get("invoice_box_file_id") or "—"
            vendor = row.get("vendor_name") or "—"
            amount = row.get("total_amount")
            amount_str = f"${float(amount):,.2f}" if amount is not None else "—"
            codes = row.get("signal_codes") or []
            chips = "".join(
                f"<code style='background:#F3F4F6; color:#374151; font-size:0.7em; "
                f"padding:1px 6px; border-radius:3px; margin-right:4px;'>{c}</code>"
                for c in codes[:6]
            )
            relevance = row.get("_relevance")
            relevance_chip = (
                f"<span style='background:#EEF2FF; color:#3730A3; font-size:0.7em; "
                f"padding:1px 6px; border-radius:8px; font-weight:600;'>"
                f"{relevance}</span>"
                if relevance else ""
            )
            st.markdown(
                _flat_html(f"""<div style='border-left:3px solid {color}; padding:6px 10px;
                                margin:6px 0; background:#FFFFFF;
                                border-radius:4px;'>
                    <div style='display:flex; justify-content:space-between;
                                align-items:center; gap:8px;
                                font-size:0.82em; color:#111;'>
                        <span><b>{inv}</b> · {vendor} {relevance_chip}</span>
                        <span style='color:{color}; font-weight:700;'>{verdict}</span>
                    </div>
                    <div style='font-size:0.75em; color:#6B7280; margin-top:2px;'>
                        {amount_str}{' · ' + chips if chips else ''}
                    </div>
                </div>"""),
                unsafe_allow_html=True,
            )


# ── 3-Way visual ─────────────────────────────────────────────────────────────

def _render_three_way_visual(final: dict) -> None:
    invoice = final.get("invoice") or {}
    po = final.get("purchase_order")
    receipts = final.get("receipts") or []

    st.markdown("### 3-Way Match Visualizer")
    st.caption(
        "Side-by-side view of Purchase Order, Goods Receipt, and Invoice line "
        "items. Mismatches and orphan lines are surfaced visually."
    )

    inv_lines = list(invoice.get("line_items") or [])
    po_lines = list((po or {}).get("line_items") or [])
    rcpt_lines = [li for r in receipts for li in (r.get("line_items") or [])]

    # Align invoice → PO using the same helper the agents use
    from agents.base import align_invoice_lines, line_similarity
    alignments = align_invoice_lines(invoice, po) if po else []

    def _doc_header(emoji: str, title: str, doc: dict | None, color: str,
                    metric: str | None = None) -> str:
        if not doc:
            return (f"<div style='background:{color}10; border:1px dashed {color}60; "
                    f"border-radius:6px; padding:8px 12px; margin-bottom:8px;'>"
                    f"<div style='font-weight:700; color:{color};'>{emoji} {title}</div>"
                    f"<div style='font-size:0.78em; color:#6B7280;'>(not on file)</div></div>")
        doc_num = (doc.get('po_number') or doc.get('receipt_number')
                   or doc.get('invoice_number', '?'))
        sub = metric if metric is not None \
            else f"${float(doc.get('total_amount') or 0):,.2f}"
        return (f"<div style='background:{color}10; border:1px solid {color}40; "
                f"border-radius:6px; padding:8px 12px; margin-bottom:8px;'>"
                f"<div style='font-weight:700; color:{color};'>{emoji} {title}</div>"
                f"<div style='font-size:0.78em; color:#374151;'>"
                f"{doc_num} &middot; {sub}</div></div>")

    def _receipt_qty_summary(lines: list[dict]) -> str:
        # Goods receipts track quantity received, not money — sum across lines
        # and report a units/lines blurb so the card has parity with PO/invoice
        # without inventing a fake dollar total.
        total_qty = 0.0
        for line in lines:
            try:
                total_qty += float(line.get('quantity') or 0)
            except (TypeError, ValueError):
                continue
        qty_str = f"{total_qty:g}"
        unit_word = "unit" if total_qty == 1 else "units"
        line_word = "line" if len(lines) == 1 else "lines"
        return f"{qty_str} {unit_word} &middot; {len(lines)} {line_word}"

    c_po, c_rcpt, c_inv = st.columns(3)
    with c_po:
        st.markdown(_doc_header("📘", "Purchase Order", po, BOX_BLUE),
                   unsafe_allow_html=True)
        for line in po_lines:
            st.markdown(_line_card(line, BOX_BLUE), unsafe_allow_html=True)
        if not po_lines:
            st.markdown("<div style='color:#9CA3AF; font-size:0.85em;'>"
                        "No PO line items.</div>", unsafe_allow_html=True)

    with c_rcpt:
        rcpt_header_doc = receipts[0] if receipts else None
        rcpt_metric = _receipt_qty_summary(rcpt_lines) if rcpt_header_doc else None
        st.markdown(_doc_header("📗", "Goods Receipt", rcpt_header_doc, MONGO_GREEN,
                                metric=rcpt_metric),
                   unsafe_allow_html=True)
        for line in rcpt_lines:
            st.markdown(_line_card(line, MONGO_GREEN), unsafe_allow_html=True)
        if not rcpt_lines:
            st.markdown("<div style='color:#9CA3AF; font-size:0.85em;'>"
                        "No receipt line items.</div>", unsafe_allow_html=True)

    with c_inv:
        st.markdown(_doc_header("📙", "Invoice", invoice, CLAUDE_ORANGE),
                   unsafe_allow_html=True)
        for a in alignments or [{"inv": l, "po": None, "score": 0.0} for l in inv_lines]:
            phantom = a.get("po") is None
            st.markdown(_line_card(a["inv"], CLAUDE_ORANGE, phantom=phantom,
                                  match_score=a.get("score", 0.0)),
                        unsafe_allow_html=True)
        if not inv_lines:
            st.markdown("<div style='color:#9CA3AF; font-size:0.85em;'>"
                        "No invoice line items.</div>", unsafe_allow_html=True)


def _line_card(line: dict, color: str, phantom: bool = False,
              match_score: float | None = None) -> str:
    desc = line.get("description", "?")
    qty = line.get("quantity")
    price = line.get("unit_price")
    amount = line.get("amount")
    badge = ""
    border = f"1px solid {color}30"
    bg = "#FFFFFF"
    if phantom:
        border = f"2px solid {VERDICT_COLORS['block']}"
        bg = f"{VERDICT_COLORS['block']}08"
        badge = (f"<span style='background:{VERDICT_COLORS['block']}; color:white; "
                 f"padding:2px 6px; border-radius:4px; font-size:0.65em; "
                 f"font-weight:700; letter-spacing:0.05em;'>PHANTOM</span>")
    elif match_score is not None and match_score > 0:
        badge = (f"<span style='color:#16A34A; font-size:0.7em; "
                 f"font-weight:700;'>match {match_score:.2f}</span>")

    qty_str = "" if qty is None else f"{qty}"
    price_str = "" if price is None else f"@ ${float(price):,.2f}"
    amount_str = "" if amount is None else f"${float(amount):,.2f}"
    return (f"<div style='border:{border}; background:{bg}; border-radius:6px; "
            f"padding:8px 10px; margin-bottom:6px;'>"
            f"<div style='display:flex; justify-content:space-between; "
            f"align-items:flex-start; gap:8px;'>"
            f"<div style='font-weight:600; font-size:0.85em; color:#111;'>{desc}</div>"
            f"{badge}</div>"
            f"<div style='font-size:0.78em; color:#6B7280; margin-top:2px;'>"
            f"{qty_str} {price_str} &nbsp;·&nbsp; "
            f"<b style='color:#374151;'>{amount_str}</b></div></div>")


# ── Audit trail ──────────────────────────────────────────────────────────────

def _render_audit_trail(box_file_id: str) -> None:
    st.markdown("### Audit trail")
    st.caption("Append-only log of every agent verdict for this invoice "
               "(MongoDB collection: `fraud_audit`).")
    entries = list(_fraud_audit().find(
        {"invoice_box_file_id": box_file_id}, {"_id": 0}
    ).sort("_created_at", -1).limit(50))
    if not entries:
        st.info("No audit entries yet.")
        return
    for e in entries:
        ts_str = _fmt_local_time(e.get("_created_at"))
        agent = e.get("agent", "?")
        icon, label = AGENT_LABELS.get(agent, ("•", agent))
        verdict = e.get("verdict", "")
        color = VERDICT_COLORS.get(verdict, "#6B7280")
        summary = e.get("summary", "")
        sig_count = len(e.get("signals") or [])
        sig_chip = (f"<span style='color:#6B7280; font-size:0.75em;'>"
                    f"&middot; {sig_count} signal(s)</span>" if sig_count else "")
        # Render as one physical line: a blank/indented line inside the
        # block breaks Streamlit's markdown out of HTML mode and re-parses
        # the trailing `</div>` as a code block (the literal "</div>" bug).
        st.markdown(
            f"<div style=\"display:flex; align-items:center; gap:12px; "
            f"padding:6px 10px; border-left:3px solid {color}; "
            f"background:#F9FAFB; margin:4px 0; border-radius:4px;\">"
            f"<span style=\"font-size:0.75em; color:#6B7280; "
            f"font-family:monospace; min-width:88px;\">{ts_str}</span>"
            f"<span style=\"font-weight:600; font-size:0.85em; color:#111; "
            f"min-width:170px;\">{icon} {label}</span>"
            f"{_verdict_pill(verdict, size='sm')}"
            f"<span style=\"font-size:0.82em; color:#374151; flex:1;\">{summary}</span>"
            f"{sig_chip}"
            f"</div>",
            unsafe_allow_html=True,
        )


# ── Batch view: run every scenario at once ───────────────────────────────────

def _render_batch(invoices: list[dict]) -> None:
    st.markdown("### Batch run — all scenario invoices")
    # When every invoice is already cached (replay path after the auto-rerun
    # that refreshes the top KPI strip), skip the progress bar entirely so
    # the user doesn't see a misleading 0 → 100% flash for work that won't
    # actually run.
    runs_cache = st.session_state.get("apct_runs", {})
    all_cached = all(inv["box_file_id"] in runs_cache for inv in invoices)
    progress = None if all_cached else st.progress(0.0, text="Starting...")
    rows: list[dict] = []
    for i, inv in enumerate(invoices, start=1):
        if progress is not None:
            progress.progress(i / len(invoices),
                              text=f"Running {inv.get('invoice_number','?')}...")
        final = _get_or_run(inv["box_file_id"], force=False)
        fv = final.get("final_verdict") or {}
        rows.append({
            "scenario": inv.get("scenario_id", "?"),
            "invoice": inv.get("invoice_number", "?"),
            "vendor": inv.get("vendor_name", "?"),
            "total": float(inv.get("total_amount") or 0),
            "verdict": fv.get("verdict", "?"),
            "risk": int(fv.get("risk_score", 0)),
            "summary": fv.get("summary", "")[:120] + ("..." if len(fv.get("summary", "")) > 120 else ""),
            "elapsed_s": final.get("_elapsed_s", 0),
        })
    if progress is not None:
        progress.empty()

    # KPI roll-up for the batch
    blocked = sum(1 for r in rows if r["verdict"] == "block")
    held = sum(1 for r in rows if r["verdict"] == "hold_for_review")
    approved = sum(1 for r in rows if r["verdict"] == "approve")
    at_risk = sum(r["total"] for r in rows if r["verdict"] in ("block", "hold_for_review"))
    bk = st.columns(4)
    bk[0].metric("⛔ Blocked", blocked)
    bk[1].metric("⚠️ On hold", held)
    bk[2].metric("✅ Approved", approved)
    bk[3].metric("💰 $ at risk", f"${at_risk:,.0f}")

    st.markdown("")
    for r in rows:
        color = VERDICT_COLORS.get(r["verdict"], "#6B7280")
        st.markdown(
            f"""<div style='display:flex; align-items:center; gap:14px;
                            padding:10px 14px; border-left:4px solid {color};
                            background:{color}06; margin:6px 0; border-radius:6px;'>
                <span style='font-weight:700; color:{color}; min-width:36px;
                            font-size:0.95em;'>{r['scenario']}</span>
                <span style='font-weight:600; color:#111; min-width:120px;
                            font-size:0.9em;'>{r['invoice']}</span>
                <span style='color:#4B5563; min-width:200px; font-size:0.85em;'>
                  {r['vendor']}
                </span>
                <span style='color:#374151; min-width:90px; font-size:0.85em;
                            font-weight:600;'>${r['total']:,.0f}</span>
                {_verdict_pill(r['verdict'], size='sm')}
                <span style='color:#6B7280; font-size:0.78em; min-width:70px;'>
                  risk {r['risk']}/100
                </span>
                <span style='color:#374151; font-size:0.82em; flex:1;'>
                  {r['summary']}
                </span>
                <span style='color:#9CA3AF; font-size:0.75em;'>{r['elapsed_s']}s</span>
            </div>""",
            unsafe_allow_html=True,
        )

    st.caption(f"Total batch time: {sum(r['elapsed_s'] for r in rows):.1f}s across "
               f"{len(rows)} invoice(s). Pick a scenario above to drill in.")



# ── Live-fire: upload a fresh PDF → Box AI → MongoDB → agents ────────────────

_APCT_LIVE_FOLDER = "AP_Control_Tower"


def _ensure_apct_folder(client) -> str:
    """Find or create the AP_Control_Tower sub-folder under BOX_FOLDER_ID."""
    from box_sdk_gen import CreateFolderParent
    parent_id = os.environ.get("BOX_FOLDER_ID", "0")
    items = client.folders.get_folder_items(parent_id, limit=1000)
    for entry in (items.entries or []):
        if entry.type == "folder" and entry.name == _APCT_LIVE_FOLDER:
            return entry.id
    folder = client.folders.create_folder(
        name=_APCT_LIVE_FOLDER, parent=CreateFolderParent(id=parent_id),
    )
    return folder.id


# Filename suffix hints emitted by generate_3way_scenarios.py — _PO / _RCP / _INV.
_DOC_TYPE_BY_SUFFIX = (
    ("_PO.", DOC_TYPE_PO),
    ("_RCP.", DOC_TYPE_RECEIPT),
    ("_INV.", DOC_TYPE_INVOICE),
)

_DOC_TYPE_LABEL = {
    DOC_TYPE_INVOICE: "invoice",
    DOC_TYPE_PO: "purchase order",
    DOC_TYPE_RECEIPT: "goods receipt",
}

_WRITER_BY_DOC_TYPE = {
    DOC_TYPE_INVOICE: save_invoice,
    DOC_TYPE_PO: upsert_purchase_order,
    DOC_TYPE_RECEIPT: upsert_receipt,
}


def _classify_upload_by_filename(name: str) -> str:
    """Best-effort doc-type classifier for live-fire uploads. Falls back
    to invoice so legacy single-PDF demos keep working."""
    upper = (name or "").upper()
    for suffix, doc_type in _DOC_TYPE_BY_SUFFIX:
        if suffix in upper:
            return doc_type
    if "RECEIPT" in upper:
        return DOC_TYPE_RECEIPT
    if "PURCHASE" in upper or upper.startswith("PO-") or upper.startswith("PO_"):
        return DOC_TYPE_PO
    return DOC_TYPE_INVOICE


def _upload_and_extract_document(file_bytes: bytes, filename: str,
                                 set_progress) -> dict:
    """Upload → classify → Box AI extract → persist. Returns
    {box_file_id, doc, doc_type, upload_name}."""
    from box_sdk_gen import UploadFileAttributes, UploadFileAttributesParentField
    from box_sdk_gen.box.errors import BoxAPIError

    doc_type = _classify_upload_by_filename(filename)
    label = _DOC_TYPE_LABEL[doc_type]

    set_progress(0.10, f"📦 Uploading {label} PDF to Box...")
    client = get_box_client()
    folder_id = _ensure_apct_folder(client)

    upload_name = filename
    try:
        files = client.uploads.upload_file(
            UploadFileAttributes(
                name=upload_name,
                parent=UploadFileAttributesParentField(id=folder_id),
            ),
            io.BytesIO(file_bytes),
        )
    except BoxAPIError:
        stem, dot, ext = filename.rpartition(".")
        ts = time.strftime("%Y%m%d_%H%M%S")
        upload_name = f"{stem}_{ts}.{ext}" if dot else f"{filename}_{ts}"
        files = client.uploads.upload_file(
            UploadFileAttributes(
                name=upload_name,
                parent=UploadFileAttributesParentField(id=folder_id),
            ),
            io.BytesIO(file_bytes),
        )
    box_file_id = files.entries[0].id

    set_progress(0.45, f"🧠 Box AI Enhanced Extract — pulling structured {label} fields...")
    extracted = extract_document(box_file_id, doc_type)
    extracted["source_filename"] = upload_name
    extracted["scenario_id"] = "LIVE"
    parse_line_items(extracted)

    set_progress(0.75, f"🍃 Persisting {label} to MongoDB Atlas...")
    _WRITER_BY_DOC_TYPE[doc_type](extracted)
    return {"box_file_id": box_file_id, "doc": extracted,
            "doc_type": doc_type, "upload_name": upload_name}


# Back-compat alias for any caller that still expects the invoice-only API.
_upload_and_extract_invoice = _upload_and_extract_document


# ── Live-fire LangChain chunking (runs in parallel with the agent DAG) ───────
def _start_live_fire_chunking(box_file_id: str, file_name: str,
                              strategy: str, chunk_size: int,
                              chunk_overlap: int) -> None:
    """Spawn a background thread that chunks + embeds the just-uploaded file.

    Mirrors the Upload-tab pattern in `dashboard.py`: stores progress in
    `st.session_state['apct_chunk_status']` keyed on box_file_id so the
    Streamlit re-render after the agent run can surface the result.
    """
    statuses = st.session_state.setdefault("apct_chunk_status", {})
    if statuses.get(box_file_id, {}).get("thread") is not None:
        return  # already running for this file
    state: dict[str, Any] = {
        "status": "running", "strategy": strategy, "chunks": 0,
        "thread": None, "error": None,
    }
    statuses[box_file_id] = state

    def _worker() -> None:
        try:
            from chunk_and_embed import chunk_and_store, get_box_file_text
            doc_text = get_box_file_text(box_file_id)
            if doc_text and doc_text.strip():
                state.update(chunk_and_store(
                    box_file_id, file_name, text=doc_text,
                    strategy=strategy, chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                ))
                state["status"] = "done"
            else:
                state["status"] = "empty"
        except Exception as exc:
            state["status"] = "error"
            state["error"] = str(exc)

    t = threading.Thread(target=_worker, daemon=True)
    state["thread"] = t
    t.start()


def _render_chunking_status(box_file_id: str) -> None:
    """Surface LangChain chunking outcome for the live-fire upload."""
    statuses = st.session_state.get("apct_chunk_status", {})
    state = statuses.get(box_file_id)
    if not state:
        return
    strategy = state.get("strategy", "?")
    if state.get("status") == "done":
        st.info(
            f"🦜 LangChain indexed this file into **{state.get('chunks', 0)} "
            f"chunks** (strategy: `{strategy}`) — now searchable from the "
            f"_Ask Your Documents_ tab."
        )
    elif state.get("status") == "running":
        st.caption(f"🦜 LangChain chunking in background (strategy: `{strategy}`)…")
    elif state.get("status") == "empty":
        st.warning("🦜 LangChain found no text to chunk for this file.")
    elif state.get("status") == "error":
        st.warning(f"🦜 LangChain chunking failed: {state.get('error', 'unknown')}")


def _render_live_fire_panel() -> None:
    """Live-fire upload: 1+ PDFs → Box → Box AI → MongoDB → agent team → Claude.

    Bundle mode: drop multiple invoices in one go (e.g. the S6–S15 deck)
    and the panel processes them sequentially, showing a per-file verdict
    row plus a roll-up summary at the end.
    """
    # Bumping this counter changes the file_uploader key, which is the
    # supported Streamlit pattern for clearing a multi-file uploader and
    # any cached run state so the user can drop a fresh bundle.
    seq = st.session_state.get("apct_live_upload_seq", 0)
    has_prior_run = bool(
        st.session_state.get("apct_live_file_id")
        or st.session_state.get("apct_live_fire_batch")
    )
    # A browser refresh wipes session_state but leaves match_results
    # rows behind, so "prior run" alone is too narrow a trigger for
    # showing the reset button. Also offer it whenever the file_uploader
    # itself has files staged this session.
    has_staged_files = bool(st.session_state.get(f"apct_live_upload_{seq}"))
    # Preset-scenario runs (▶ Run / ▶▶ Run all in the runner panel) also
    # cache into `apct_runs`. Surface the reset button for those too so
    # the user has one place to wipe state — including the batch-replay
    # flag set by `_render_runner_panel` after a "Run all".
    has_scenario_runs = bool(
        st.session_state.get("apct_runs")
        or st.session_state.get("apct_scenario_batch")
    )

    # Keep the expander open whenever there are results to show. Without
    # this, the auto-rerun fired at the end of a bundle (so the KPI strip
    # picks up the new match_results rows) collapses the panel back to
    # closed and the user loses the replayed verdicts. Also expand when
    # preset scenarios were run so the user can find the Clear button.
    panel_title = (
        "🔥 Live-fire — results below · drop more docs to run again"
        if has_prior_run else
        "🔥 Live-fire — upload one or more invoices"
    )
    with st.expander(panel_title, expanded=has_prior_run or has_scenario_runs):
        st.caption(
            "Drop **one or more** invoice PDFs and watch each travel "
            "**Box → Box AI → MongoDB → 4 specialists → 3 agents → Claude verdict**. "
            "Bundle upload runs them sequentially and rolls up the verdicts."
        )

        # Always show the reset button when the panel is open. It's a no-op
        # when nothing is staged or cached (just bumps the uploader key),
        # and it covers the post-browser-refresh case where session_state
        # is empty but the user still wants a clean slate for the next
        # bundle. Disable it only when there's literally nothing to clear.
        nothing_to_clear = not (
            has_prior_run or has_staged_files or has_scenario_runs
        )
        if has_prior_run or has_scenario_runs:
            reset_label = "🧹 Clear all results & uploads"
        elif has_staged_files:
            reset_label = "🧹 Clear & upload new documents"
        else:
            reset_label = "🧹 Reset upload area"
        reset_col, _ = st.columns([2, 5])
        with reset_col:
            if st.button(
                reset_label,
                key=f"apct_live_reset_{seq}",
                use_container_width=True,
                disabled=nothing_to_clear,
                help=("Nothing to clear yet — drop files or run a scenario first."
                      if nothing_to_clear else
                      "Wipes staged files, cached scenario verdicts, and "
                      "live-fire run results so the next run goes through "
                      "MongoDB + Claude again."),
            ):
                _reset_live_fire_state()
                st.rerun()

        uploaded_files = st.file_uploader(
            "Drop one or more invoice PDFs",
            type=["pdf", "png", "jpg", "jpeg"],
            key=f"apct_live_upload_{seq}",
            label_visibility="collapsed",
            accept_multiple_files=True,
        ) or []

        # ── Chunking strategy selector ───────────────────────────────────────
        # Live-fire uses the same chunking pipeline as the Upload tab so the
        # document lands in `document_chunks` and is queryable from the
        # "Ask Your Documents" RAG chat tab immediately after the run.
        from chunk_and_embed import (
            DEFAULT_STRATEGY as _DEFAULT_CHUNK_STRATEGY,
            STRATEGIES as _CHUNK_STRATEGIES,
            CHUNK_SIZE as _DEFAULT_CHUNK_SIZE,
            CHUNK_OVERLAP as _DEFAULT_CHUNK_OVERLAP,
        )
        st.session_state.setdefault("chunk_strategy", _DEFAULT_CHUNK_STRATEGY)
        st.session_state.setdefault("chunk_size", _DEFAULT_CHUNK_SIZE)
        st.session_state.setdefault("chunk_overlap", _DEFAULT_CHUNK_OVERLAP)

        with st.expander(
            "⚙️ Chunking strategy "
            f"(currently: **{_CHUNK_STRATEGIES[st.session_state.chunk_strategy]['label']}**)",
            expanded=False,
        ):
            strat_keys = list(_CHUNK_STRATEGIES.keys())
            strat_labels = [_CHUNK_STRATEGIES[k]["label"] for k in strat_keys]
            cur_idx = strat_keys.index(st.session_state.chunk_strategy)
            sel_label = st.selectbox(
                "LangChain text splitter",
                strat_labels,
                index=cur_idx,
                key="apct_live_chunk_strategy_label",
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
                    key="apct_live_chunk_size_input",
                    disabled=not meta["supports_size"],
                    help=("Ignored — semantic chunker uses embedding similarity "
                          "to choose breakpoints.") if not meta["supports_size"] else None,
                )
            with co_col:
                st.session_state.chunk_overlap = st.number_input(
                    f"Chunk overlap ({meta['size_unit']})",
                    min_value=0, max_value=1000,
                    value=int(st.session_state.chunk_overlap), step=10,
                    key="apct_live_chunk_overlap_input",
                    disabled=not meta["supports_overlap"],
                    help=("Ignored — semantic chunker breakpoints don't overlap.")
                          if not meta["supports_overlap"] else None,
                )

        n_files = len(uploaded_files)
        run_label = (
            "📦 Upload → 🧠 Extract → 🛡️ Run Agents"
            if n_files <= 1 else
            f"📦 Run agents on all {n_files} PDFs sequentially"
        )

        col_btn, col_hint = st.columns([2, 5])
        with col_btn:
            run = st.button(
                run_label,
                use_container_width=True, type="primary",
                disabled=n_files == 0,
                key="apct_live_run",
            )
        with col_hint:
            if n_files == 0:
                st.markdown(
                    "<div style='color:#6B7280; font-size:0.85em; margin-top:8px;'>"
                    "👈 Drop one or more PDFs to enable the live-fire run.</div>",
                    unsafe_allow_html=True,
                )
            else:
                counts = {DOC_TYPE_PO: 0, DOC_TYPE_RECEIPT: 0, DOC_TYPE_INVOICE: 0}
                for u in uploaded_files:
                    counts[_classify_upload_by_filename(u.name)] += 1
                parts = []
                if counts[DOC_TYPE_PO]:
                    parts.append(f"{counts[DOC_TYPE_PO]} PO")
                if counts[DOC_TYPE_RECEIPT]:
                    parts.append(f"{counts[DOC_TYPE_RECEIPT]} receipt")
                if counts[DOC_TYPE_INVOICE]:
                    parts.append(f"{counts[DOC_TYPE_INVOICE]} invoice")
                breakdown = " · ".join(parts) if parts else "unknown types"
                st.markdown(
                    f"<div style='color:#6B7280; font-size:0.85em; margin-top:8px;'>"
                    f"📚 <b>{n_files}</b> file{'s' if n_files != 1 else ''} queued "
                    f"({breakdown}).</div>",
                    unsafe_allow_html=True,
                )

        if not run:
            # Replay path. We get here on every render that isn't a fresh
            # run — including the auto-rerun fired at the end of a bundle so
            # the top KPI strip can refresh. Prefer the batch cache (covers
            # both single- and multi-file runs); fall back to the legacy
            # single-file cache for older session_state.
            batch_cache = st.session_state.get("apct_live_fire_batch") or []
            runs_cache = st.session_state.get("apct_runs", {})
            if batch_cache:
                _replay_live_fire_batch(batch_cache, runs_cache)
            else:
                live_id = st.session_state.get("apct_live_file_id")
                cached = runs_cache.get(live_id) if live_id else None
                if cached:
                    st.success(f"Last live-fire run · Box file `{live_id}` · "
                               f"{cached.get('_elapsed_s', '?')}s end-to-end")
                    _render_live_results(live_id, cached)
            return

        # Order files so 3-way match dependencies land first: PO → Receipt → Invoice.
        # Within a bundle for a single scenario this guarantees the invoice's
        # agent run finds its supporting docs already in ap_documents.
        _UPLOAD_ORDER = {DOC_TYPE_PO: 0, DOC_TYPE_RECEIPT: 1, DOC_TYPE_INVOICE: 2}
        ordered_uploads = sorted(
            uploaded_files,
            key=lambda u: _UPLOAD_ORDER.get(
                _classify_upload_by_filename(u.name), 2,
            ),
        )

        # Phase 1 — parallel upload + Box AI extract + Mongo persist for the
        # whole bundle. These per-file I/O legs are independent (Box API +
        # Atlas inserts are thread-safe) so we fan them out under a single
        # batch progress bar. The agent DAG still runs sequentially per
        # invoice in Phase 2 to keep the per-file expander UX intact.
        batch_results: list[dict] = []  # list of {name, box_file_id, doc_type, final, elapsed}
        n_ordered = len(ordered_uploads)
        upload_started = time.time()
        upload_bar = st.progress(
            0.0,
            text=f"📦 Uploading & extracting {n_ordered} "
                 f"file{'s' if n_ordered != 1 else ''} in parallel...",
        )

        def _silent_progress(_p: float, _msg: str) -> None:  # workers must not touch streamlit
            return None

        max_workers = min(4, n_ordered) or 1
        prepared: list[dict | None] = [None] * n_ordered  # ordered slot per upload
        errors: dict[int, BaseException] = {}
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            fut_to_idx = {
                ex.submit(
                    _upload_and_extract_document,
                    uploaded.getvalue(), uploaded.name, _silent_progress,
                ): idx
                for idx, uploaded in enumerate(ordered_uploads)
            }
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                try:
                    prepared[idx] = fut.result()
                except Exception as exc:
                    errors[idx] = exc
                completed += 1
                upload_bar.progress(
                    completed / n_ordered,
                    text=f"📦 Uploaded & extracted {completed}/{n_ordered} "
                         f"(parallel × {max_workers})...",
                )
        upload_bar.empty()
        st.caption(
            f"⚡ Parallel upload+extract finished in "
            f"{time.time() - upload_started:.1f}s "
            f"({n_ordered} files · {max_workers} workers)"
        )

        # Phase 2 — render each file's result in the original PO→Receipt→Invoice
        # order and run the agent DAG for invoices. Agent runs stay sequential
        # so the per-invoice expander UX (and Claude/Anthropic rate budget)
        # remains predictable.
        for i, uploaded in enumerate(ordered_uploads, 1):
            file_header = (
                f"📄 {i} / {n_ordered} · {uploaded.name}"
                if n_ordered > 1 else f"📄 {uploaded.name}"
            )
            with st.expander(file_header, expanded=True):
                if i - 1 in errors:
                    st.error(
                        f"❌ Upload / extract failed for `{uploaded.name}`: "
                        f"{errors[i - 1]}"
                    )
                    continue

                result = prepared[i - 1]
                if not result:
                    st.error(f"❌ No result returned for `{uploaded.name}`")
                    continue

                box_file_id = result["box_file_id"]
                upload_name = result.get("upload_name") or uploaded.name
                doc_type = result.get("doc_type", DOC_TYPE_INVOICE)
                type_label = _DOC_TYPE_LABEL[doc_type]

                _start_live_fire_chunking(
                    box_file_id, upload_name,
                    strategy=st.session_state.chunk_strategy,
                    chunk_size=int(st.session_state.chunk_size),
                    chunk_overlap=int(st.session_state.chunk_overlap),
                )

                if doc_type != DOC_TYPE_INVOICE:
                    st.success(
                        f"✅ {type_label.title()} persisted · Box file `{box_file_id}` "
                        f"· ready for 3-way match"
                    )
                    _render_chunking_status(box_file_id)
                    continue

                bar = st.progress(
                    0.0,
                    text="🤖 Running 4 specialists in parallel → 3 Claude agents (supervisor + investigators)...",
                )
                try:
                    started = time.time()
                    final = run_for_invoice(box_file_id)
                    final["_elapsed_s"] = round(time.time() - started, 2)
                    st.session_state.setdefault("apct_runs", {})[box_file_id] = final
                except Exception as exc:
                    bar.empty()
                    st.error(f"❌ Agent run failed for `{uploaded.name}`: {exc}")
                    continue
                bar.empty()

                st.session_state["apct_live_file_id"] = box_file_id
                if final.get("error"):
                    st.error(f"❌ {final['error']}")
                    continue

                st.success(f"✅ Done · Box file `{box_file_id}` · "
                           f"{final.get('_elapsed_s', '?')}s end-to-end")
                _render_chunking_status(box_file_id)
                _render_live_results(box_file_id, final)
                batch_results.append({
                    "name": upload_name,
                    "box_file_id": box_file_id,
                    "doc_type": doc_type,
                    "final": final,
                    "elapsed": final.get("_elapsed_s", 0),
                })

        # Cache the batch so the next render (after the rerun below) can
        # re-display verdicts from `apct_runs` and the reset button can
        # detect prior state.
        if batch_results:
            st.session_state["apct_live_fire_batch"] = [
                {
                    "name": r["name"],
                    "box_file_id": r["box_file_id"],
                    "doc_type": r["doc_type"],
                    "elapsed": r.get("elapsed"),
                    "verdict": (r["final"].get("final_verdict") or {}).get("verdict"),
                } for r in batch_results
            ]
            # Force a rerun so the top KPI strip + Recent runs feed pick up
            # what these agents just wrote to `match_results`. The replay
            # branch above re-displays per-file verdicts from the cache so
            # the user doesn't lose anything they were looking at.
            st.rerun()


def _replay_live_fire_batch(batch: list[dict], runs_cache: dict) -> None:
    """Re-render a prior live-fire bundle from session_state cache. Called
    after `st.rerun()` so the KPI strip at the top of the tab refreshes
    while the user keeps full visibility into their last run."""
    n = len(batch)
    label = "invoice" if n == 1 else "files"
    st.success(
        f"✅ Last live-fire run · {n} {label} processed · "
        f"{sum(r.get('elapsed') or 0 for r in batch):.1f}s total"
    )
    for i, r in enumerate(batch, 1):
        box_file_id = r.get("box_file_id")
        final = runs_cache.get(box_file_id) or {}
        doc_type = r.get("doc_type")
        verdict = r.get("verdict")

        # Build a verdict-bearing label so a collapsed expander still tells
        # the user what's inside. Invoices show the supervisor verdict +
        # elapsed time; PO/receipts show their "persisted" status.
        if doc_type == DOC_TYPE_INVOICE:
            icon = VERDICT_ICONS.get(verdict, "•")
            label_text = VERDICT_LABELS.get(verdict, (verdict or "?").upper())
            elapsed = r.get("elapsed") or 0
            header = (
                f"📄 {i} / {n} · {r.get('name')} — "
                f"{icon} {label_text} · {elapsed}s"
            )
            expanded = (verdict in ("block", "hold_for_review"))
        else:
            persisted = "Purchase order persisted" if doc_type == DOC_TYPE_PO \
                else "Goods receipt persisted"
            header = f"📄 {i} / {n} · {r.get('name')} — ✅ {persisted}"
            expanded = False

        with st.expander(header, expanded=expanded):
            if not final:
                st.info(f"Result no longer cached for box file `{box_file_id}`.")
                continue
            if doc_type == DOC_TYPE_INVOICE:
                _render_live_results(box_file_id, final)
            else:
                st.success(f"✅ Box file `{box_file_id}` · ready for 3-way match")

    # Bundle roll-up — only when >1 file was processed.
    if n > 1:
        rolled = [{"name": r["name"], "box_file_id": r["box_file_id"],
                   "elapsed": r.get("elapsed"),
                   "final": runs_cache.get(r["box_file_id"]) or {}}
                  for r in batch]
        _render_live_fire_batch_summary(rolled)


def _reset_live_fire_state() -> None:
    """Clear the live-fire uploader plus *all* cached agent run results
    (live-fire and preset scenarios) so the user can start fresh without
    stale verdicts hanging around. Also drops the batch-replay flag set
    by `_render_runner_panel` after a "Run all"."""
    st.session_state["apct_runs"] = {}
    st.session_state.pop("apct_live_file_id", None)
    st.session_state.pop("apct_live_fire_batch", None)
    st.session_state.pop("apct_scenario_batch", None)
    st.session_state["apct_live_upload_seq"] = (
        st.session_state.get("apct_live_upload_seq", 0) + 1
    )


def _render_live_fire_batch_summary(rows: list[dict]) -> None:
    """Roll-up table shown after a bundle live-fire run completes."""
    approved = sum(1 for r in rows
                   if (r["final"].get("final_verdict") or {}).get("verdict") == "approve")
    held = sum(1 for r in rows
               if (r["final"].get("final_verdict") or {}).get("verdict") == "hold_for_review")
    blocked = sum(1 for r in rows
                  if (r["final"].get("final_verdict") or {}).get("verdict") == "block")
    total_time = sum(r.get("elapsed") or 0 for r in rows)

    st.markdown("### 📊 Bundle verdict roll-up")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Files", len(rows))
    k2.metric("✅ Approved", approved)
    k3.metric("⚠️ Held", held)
    k4.metric("⛔ Blocked", blocked)
    k5.metric("Total time", f"{total_time:.1f}s")

    for r in rows:
        verdict = (r["final"].get("final_verdict") or {}).get("verdict", "?")
        icon = VERDICT_ICONS.get(verdict, "•")
        color = VERDICT_COLORS.get(verdict, "#6B7280")
        label = VERDICT_LABELS.get(verdict, verdict)
        st.markdown(
            f"<div style='border-left:3px solid {color}; padding:6px 12px; "
            f"margin:4px 0; font-size:0.9em;'>"
            f"{icon} <b style='color:{color};'>{label}</b> · "
            f"<code>{r['name']}</code> · {r['elapsed']}s · "
            f"box <code>{r['box_file_id']}</code></div>",
            unsafe_allow_html=True,
        )


def _render_live_results(box_file_id: str, final: dict) -> None:
    _render_verdict_panel(final)
    st.markdown("---")
    _render_agent_reports(final)
    st.markdown("---")
    _render_three_way_visual(final)
    st.markdown("---")
    _render_audit_trail(box_file_id)
