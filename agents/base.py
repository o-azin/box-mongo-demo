"""
agents.base
───────────
Shared types and helpers for the AP Control Tower specialist agents.

Every agent returns an `AgentReport` containing one or more `RiskSignal`s.
The Risk Supervisor consumes the full list of reports and emits the final
verdict that lands in MongoDB's `match_results` and `fraud_audit` collections.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, TypedDict


class Verdict(str, Enum):
    APPROVE = "approve"
    HOLD = "hold_for_review"
    BLOCK = "block"


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# Ranking used to roll up the worst signal across agents into a fallback verdict.
SEVERITY_RANK = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


@dataclass
class RiskSignal:
    code: str                       # machine key, e.g. "PHANTOM_LINE_ITEM"
    severity: Severity
    message: str                    # human-readable, shown in the UI
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "detail": self.detail,
        }


@dataclass
class AgentReport:
    agent: str                      # e.g. "three_way_match"
    verdict: Verdict
    signals: list[RiskSignal] = field(default_factory=list)
    summary: str = ""
    elapsed_ms: int = 0

    def to_dict(self) -> dict:
        return {
            "agent": self.agent,
            "verdict": self.verdict.value,
            "signals": [s.to_dict() for s in self.signals],
            "summary": self.summary,
            "elapsed_ms": self.elapsed_ms,
        }

    @property
    def worst_severity(self) -> Severity:
        if not self.signals:
            return Severity.INFO
        return max(self.signals, key=lambda s: SEVERITY_RANK[s.severity]).severity


# ── LangGraph shared state ────────────────────────────────────────────────────

class APState(TypedDict, total=False):
    """State passed through the LangGraph DAG.

    `reports` uses the list-append reducer so the four specialist agents can
    run in parallel and each contribute one entry without overwriting the
    others.
    """
    invoice_box_file_id: str
    invoice: dict | None
    purchase_order: dict | None
    receipts: list[dict]
    vendor_match: dict | None
    reports: Annotated[list[dict], operator.add]
    final_verdict: dict | None
    error: str | None


# ── Line-item normalisation & matching ────────────────────────────────────────

_STOPWORDS = {"the", "and", "for", "with", "from", "per", "each", "of", "to"}


def normalize_description(text: str) -> set[str]:
    """Tokenise a line description into a comparable bag of significant tokens."""
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS}


def line_similarity(a: str, b: str) -> float:
    """Jaccard similarity over normalised tokens — 0.0 .. 1.0."""
    A, B = normalize_description(a), normalize_description(b)
    if not A or not B:
        return 0.0
    inter = len(A & B)
    union = len(A | B)
    return inter / union if union else 0.0


def align_invoice_lines(invoice: dict, po: dict | None,
                        threshold: float = 0.4) -> list[dict]:
    """
    Greedy best-match alignment between invoice and PO line items.

    Returns one entry per invoice line:
        {"inv_idx": int, "inv": dict,
         "po_idx": int | None, "po": dict | None,
         "score": float}
    Unmatched invoice lines have `po_idx is None` (the phantom-line case).
    """
    inv_lines: list[dict] = list(invoice.get("line_items") or [])
    po_lines: list[dict] = list((po or {}).get("line_items") or [])
    used: set[int] = set()
    alignments: list[dict] = []
    for i, inv in enumerate(inv_lines):
        best_idx, best_score = None, 0.0
        for j, po_line in enumerate(po_lines):
            if j in used:
                continue
            score = line_similarity(inv.get("description", ""),
                                    po_line.get("description", ""))
            if score > best_score:
                best_idx, best_score = j, score
        if best_idx is not None and best_score >= threshold:
            used.add(best_idx)
            alignments.append({"inv_idx": i, "inv": inv,
                               "po_idx": best_idx, "po": po_lines[best_idx],
                               "score": round(best_score, 3)})
        else:
            alignments.append({"inv_idx": i, "inv": inv,
                               "po_idx": None, "po": None,
                               "score": round(best_score, 3)})
    return alignments
