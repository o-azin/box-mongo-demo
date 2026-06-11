"""
tests.test_agents
─────────────────
Unit tests for the deterministic pieces of the AP Control Tower agents:

  • `agents.base.line_similarity` — Jaccard tokenisation
  • `agents.base.align_invoice_lines` — greedy best-match + phantom detection
  • `agents.supervisor._fallback_decision` — severity rollup used when
    Claude is unreachable (keeps the demo alive on flaky networks)

These tests exercise only pure functions; no network, no MongoDB, no Box.
Run with:
    pytest -q tests/test_agents.py
"""

from __future__ import annotations

import pytest

from agents.base import (
    Severity,
    Verdict,
    align_invoice_lines,
    line_similarity,
    normalize_description,
)
from agents.supervisor import _fallback_decision


# ── normalize_description / line_similarity ─────────────────────────────────

def test_normalize_drops_stopwords_and_short_tokens():
    tokens = normalize_description("The Box of widgets for the office")
    assert "the" not in tokens          # stopword
    assert "of" not in tokens           # stopword
    assert "box" in tokens
    assert "widgets" in tokens
    assert "office" in tokens


def test_line_similarity_identical_strings_is_one():
    assert line_similarity("Premium printer paper", "Premium printer paper") == 1.0


def test_line_similarity_empty_inputs_is_zero():
    assert line_similarity("", "anything") == 0.0
    assert line_similarity("anything", "") == 0.0


def test_line_similarity_handles_punctuation_and_case():
    a = "Stellar Logistics — Freight (LTL)"
    b = "stellar logistics freight ltl"
    assert line_similarity(a, b) == pytest.approx(1.0)


def test_line_similarity_partial_overlap_between_zero_and_one():
    score = line_similarity("Premium printer paper",
                            "Printer toner cartridge")
    assert 0.0 < score < 1.0


# ── align_invoice_lines ─────────────────────────────────────────────────────

def _inv(*descs):
    return {"line_items": [{"description": d} for d in descs]}


def test_align_perfect_match_pairs_every_line():
    invoice = _inv("Premium printer paper", "Toner cartridges")
    po = _inv("Premium printer paper", "Toner cartridges")
    alignments = align_invoice_lines(invoice, po)
    assert len(alignments) == 2
    assert all(a["po_idx"] is not None for a in alignments)
    assert all(a["score"] == 1.0 for a in alignments)


def test_align_detects_phantom_line_when_invoice_has_extra():
    invoice = _inv("Premium printer paper",
                   "Fuel surcharge consolidation fee")    # phantom
    po = _inv("Premium printer paper")
    alignments = align_invoice_lines(invoice, po)
    assert alignments[0]["po_idx"] == 0                   # matched
    assert alignments[1]["po_idx"] is None                # phantom
    assert alignments[1]["po"] is None


def test_align_with_no_po_marks_every_invoice_line_orphan():
    invoice = _inv("Anything goes here", "Another line")
    alignments = align_invoice_lines(invoice, po=None)
    assert len(alignments) == 2
    assert all(a["po_idx"] is None for a in alignments)


def test_align_respects_threshold_for_weak_matches():
    invoice = _inv("Printer paper ream")
    po = _inv("Toner cartridge replacement")
    weak = align_invoice_lines(invoice, po, threshold=0.4)
    assert weak[0]["po_idx"] is None      # below threshold → unmatched


def test_align_does_not_reuse_the_same_po_line_twice():
    # Both invoice lines look most like po[0]; second must fall through.
    invoice = _inv("Premium printer paper", "Premium printer paper")
    po = _inv("Premium printer paper", "Toner cartridges")
    alignments = align_invoice_lines(invoice, po)
    matched_po_idx = [a["po_idx"] for a in alignments]
    assert matched_po_idx.count(0) == 1   # used at most once


# ── supervisor._fallback_decision ───────────────────────────────────────────

def _report(agent, *signals):
    return {
        "agent": agent,
        "verdict": "approve",
        "signals": [{"code": code, "severity": sev.value, "message": ""}
                    for code, sev in signals],
        "summary": "",
    }


def test_fallback_approves_when_no_signals_present():
    decision = _fallback_decision([_report("three_way_match"), _report("vendor_reputation")])
    assert decision["verdict"] == Verdict.APPROVE.value
    assert decision["risk_score"] <= 10
    assert decision["decided_by"] == "fallback"


def test_fallback_blocks_on_any_critical_signal():
    reports = [_report("duplicate_detector", ("DUPLICATE_INVOICE", Severity.CRITICAL))]
    decision = _fallback_decision(reports)
    assert decision["verdict"] == Verdict.BLOCK.value
    assert decision["risk_score"] >= 80
    assert "DUPLICATE_INVOICE" in decision["summary"]


def test_fallback_holds_on_high_severity():
    reports = [_report("three_way_match", ("PHANTOM_LINE_ITEM", Severity.HIGH))]
    decision = _fallback_decision(reports)
    assert decision["verdict"] == Verdict.HOLD.value
    assert 50 <= decision["risk_score"] <= 75


def test_fallback_recommends_at_least_one_action_per_verdict():
    for sev, expected in [(Severity.CRITICAL, Verdict.BLOCK),
                          (Severity.HIGH, Verdict.HOLD),
                          (Severity.INFO, Verdict.APPROVE)]:
        decision = _fallback_decision([_report("x", ("CODE", sev))])
        assert decision["verdict"] == expected.value
        assert len(decision["recommended_actions"]) >= 1
