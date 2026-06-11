"""
agents.fraud_investigator
─────────────────────────
Second-line investigator. Fires only when the supervisor has issued a
preliminary HOLD or BLOCK verdict — then performs forensic correlation
across the invoice + every upstream report and asks Claude to write a
short investigator's note for the AP fraud queue.

Forensic heuristics it adds on top of the specialists:
  • ROUND_NUMBER_AMOUNT    — total ends in lots of zeros (social-engineering tell)
  • JUST_BELOW_THRESHOLD   — total just under a common approval ceiling
  • CONVERGENT_SIGNALS     — same invoice flagged by ≥2 specialists
  • BANK_ROUTING_CHANGE    — invoice bank/routing differs from vendor of record

Memory-augmented: before calling Claude, the investigator queries
`match_results` (via `mongo_client.find_similar_cases`) for prior cases
that share the vendor OR any of the live signal codes. Relevant priors
become:
  • VENDOR_PRIOR_BLOCKS    — same vendor has already been BLOCKed before
  • PATTERN_RECURRENCE     — the same signal pattern has fired on other
                             vendors recently
and are inlined into the Claude prompt so the note can cite precedent.
"""

from __future__ import annotations

import json
import logging
import os
import time

import anthropic

from mongo_client import find_similar_cases

from .base import (
    AgentReport,
    APState,
    RiskSignal,
    Severity,
    Verdict,
)

log = logging.getLogger(__name__)

AGENT_NAME = "fraud_investigator"

# Common approval ceilings AP teams use; an amount just under one is a
# classic split-billing / sub-approval tell.
APPROVAL_THRESHOLDS = (1_000, 5_000, 10_000, 25_000, 50_000, 100_000)
JUST_BELOW_BAND = 0.02  # within 2% under the threshold

ESCALATING_VERDICTS = {Verdict.HOLD.value, Verdict.BLOCK.value}

# Meta / wrap codes present on most fraud-investigated invoices. Overlap on
# these alone is spurious — never enough to justify citing a cross-vendor
# prior as a "shared pattern".
_NOISE_CODES = frozenset({
    "INVESTIGATOR_NOTE",
    "PATTERN_RECURRENCE",
    "CONVERGENT_SIGNALS",
    "VENDOR_PRIOR_BLOCKS",
})

SYSTEM_PROMPT = """You are a Senior Fraud Investigator at MongoDB's AP team.

Four specialist agents have already inspected an invoice and one or more
of them flagged a concern. Your job is NOT to second-guess their verdicts.
Your job is to write a short, plain-English investigator's note that:
  1. Names the most likely fraud pattern (e.g. impersonation, duplicate
     submission, price creep, split billing, phantom line item),
  2. Calls out any forensic correlation between signals (e.g. a new
     lookalike vendor PLUS a round-number amount PLUS no PO),
  3. Suggests 1-3 concrete investigative next steps the AP analyst should
     take before escalating to procurement / legal.

Keep the note under 4 sentences. Be concrete; cite the specialist by name.
"""

SUBMIT_NOTE_TOOL = {
    "name": "submit_investigation_note",
    "description": "Submit your fraud investigator's note for this invoice.",
    "input_schema": {
        "type": "object",
        "properties": {
            "headline": {"type": "string",
                         "description": "One-line summary of the suspected fraud pattern."},
            "narrative": {"type": "string",
                          "description": "≤4 sentence investigator's note."},
            "next_steps": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1, "maxItems": 3,
            },
        },
        "required": ["headline", "narrative", "next_steps"],
    },
}


def fraud_investigator_node(state: APState) -> dict:
    started = time.perf_counter()
    invoice = state.get("invoice") or {}
    reports = state.get("reports") or []
    signals: list[RiskSignal] = []

    # Supervisor-issued verdict (escalation indicator under the hybrid DAG).
    sup = state.get("final_verdict") or {}
    escalating = [r for r in reports if r.get("verdict") in ESCALATING_VERDICTS]
    if sup.get("verdict") not in ESCALATING_VERDICTS and not escalating:
        return _emit(started, Verdict.APPROVE, signals,
                     "No upstream escalation — nothing to investigate.")

    # ── Heuristic correlations ───────────────────────────────────────────────
    total = _num(invoice.get("total_amount"))
    if total is not None:
        if _is_round_number(total):
            signals.append(RiskSignal(
                code="ROUND_NUMBER_AMOUNT",
                severity=Severity.LOW,
                message=(f"Invoice total ${total:,.2f} is a clean round number — "
                         f"common in social-engineering and test fraud."),
                detail={"total_amount": total},
            ))
        below = _just_below_threshold(total)
        if below is not None:
            signals.append(RiskSignal(
                code="JUST_BELOW_THRESHOLD",
                severity=Severity.MEDIUM,
                message=(f"Invoice total ${total:,.2f} sits just under the "
                         f"${below:,.0f} approval ceiling — possible split-billing."),
                detail={"total_amount": total, "threshold": below},
            ))

    flagged_agents = sorted({r.get("agent") for r in escalating})
    if len(flagged_agents) >= 2:
        signals.append(RiskSignal(
            code="CONVERGENT_SIGNALS",
            severity=Severity.HIGH,
            message=(f"Multiple specialists escalated this invoice: "
                     f"{', '.join(flagged_agents)}. Convergent independent signals "
                     f"raise the probability of fraud."),
            detail={"flagged_agents": flagged_agents},
        ))

    routing_change = _bank_routing_change(invoice, state.get("vendor_match"))
    if routing_change:
        signals.append(RiskSignal(
            code="BANK_ROUTING_CHANGE",
            severity=Severity.CRITICAL,
            message=(f"Invoice instructs payment to a different bank account "
                     f"than the vendor of record. Treat as suspected BEC / "
                     f"payment-redirect fraud until verified by phone."),
            detail=routing_change,
        ))

    # ── Memory: priors from match_results ───────────────────────────────────
    priors = _consult_memory(invoice, reports, signals)
    memory_signals = _signals_from_priors(invoice.get("vendor_name"), priors)
    signals.extend(memory_signals)
    # Collect every signal code that fired on the CURRENT case (specialists
    # + investigator) so the relevance filter can drop cross-vendor priors
    # that share only noise / meta codes with this invoice.
    current_case_codes: set[str] = set()
    for r in reports:
        for s in r.get("signals") or []:
            c = s.get("code")
            if c:
                current_case_codes.add(c)
    for s in signals:
        current_case_codes.add(s.code)
    # Drop priors that didn't actually inform a signal so the UI / audit
    # trail only surfaces what the agent really used.
    relevant_priors = _filter_relevant_priors(
        invoice.get("vendor_name"), priors, memory_signals, current_case_codes,
    )

    # ── Verdict roll-up: investigator never weakens upstream verdicts ────────
    if any(s.severity == Severity.CRITICAL for s in signals):
        verdict = Verdict.BLOCK
    elif signals:
        verdict = Verdict.HOLD
    else:
        verdict = Verdict.HOLD  # supervisor escalated even with no extra correlation

    note = _ask_claude(invoice, reports, signals, relevant_priors)
    summary = note["headline"] if note else _heuristic_summary(signals, flagged_agents)
    detail_blob = dict(note) if note else {}
    if relevant_priors:
        detail_blob["priors_consulted"] = relevant_priors

    if note:
        signals.append(RiskSignal(
            code="INVESTIGATOR_NOTE",
            severity=Severity.INFO,
            message=note["narrative"],
            detail={"next_steps": note.get("next_steps") or [],
                    "decided_by": "claude"},
        ))

    return _emit(started, verdict, signals, summary, detail=detail_blob)


def _consult_memory(invoice: dict, reports: list[dict],
                    investigator_signals: list[RiskSignal]) -> list[dict]:
    """Pull a small set of similar prior cases from MongoDB."""
    codes: list[str] = []
    for r in reports:
        for s in r.get("signals") or []:
            code = s.get("code")
            if code and code not in codes:
                codes.append(code)
    for s in investigator_signals:
        if s.code not in codes:
            codes.append(s.code)
    try:
        return find_similar_cases(
            invoice.get("vendor_name"),
            signal_codes=codes,
            exclude_box_file_id=invoice.get("box_file_id"),
            limit=5,
        )
    except Exception as exc:
        log.warning("⚠️  Fraud Investigator memory lookup failed (%s)", exc)
        return []


def _signals_from_priors(vendor_name: str | None,
                         priors: list[dict]) -> list[RiskSignal]:
    """Turn raw priors into machine-readable risk signals."""
    out: list[RiskSignal] = []
    if not priors:
        return out
    name = (vendor_name or "").strip()
    vendor_blocks = [p for p in priors
                     if name and p.get("vendor_name") == name
                     and p.get("verdict") == "block"]
    if vendor_blocks:
        out.append(RiskSignal(
            code="VENDOR_PRIOR_BLOCKS",
            severity=Severity.HIGH,
            message=(f"This vendor has been BLOCKed {len(vendor_blocks)} time(s) "
                     f"in the audit history — treat new invoices with elevated "
                     f"scrutiny."),
            detail={"prior_block_count": len(vendor_blocks),
                    "examples": [p.get("invoice_number") for p in vendor_blocks[:3]]},
        ))
    other_vendor_priors = [p for p in priors
                           if not name or p.get("vendor_name") != name]
    if len(other_vendor_priors) >= 2:
        out.append(RiskSignal(
            code="PATTERN_RECURRENCE",
            severity=Severity.MEDIUM,
            message=(f"The same signal pattern has fired on "
                     f"{len(other_vendor_priors)} prior cases across other "
                     f"vendors — likely an active fraud campaign."),
            detail={"matched_cases": len(other_vendor_priors)},
        ))
    return out


def _filter_relevant_priors(vendor_name: str | None,
                            priors: list[dict],
                            memory_signals: list[RiskSignal],
                            current_case_codes: set[str]) -> list[dict]:
    """Keep only priors that actually informed a memory signal.

    `find_similar_cases` uses `$or` (same vendor OR shared signal code), so
    raw priors include cross-vendor hits that share a single code with the
    current case. Two layers of filtering apply:

      1. Same-vendor priors are always kept (they're what `VENDOR_PRIOR_BLOCKS`
         is built from).
      2. Cross-vendor priors are kept only when `PATTERN_RECURRENCE` fired
         AND they share at least one *substantive* signal code with the
         current case. Codes like `INVESTIGATOR_NOTE` are wrap-up meta and
         present on almost every investigated invoice — overlap on those
         alone is spurious and gets the prior dropped (e.g. an unrelated
         Stellar PHANTOM_LINE_ITEM prior would not be cited when the
         current case is an Acme lookalike fraud).

    Each retained prior is tagged with `_relevance` so the UI can show the
    investigator's reason for citing it, including the matched codes for
    cross-vendor cites.
    """
    if not priors:
        return []
    name = (vendor_name or "").strip()
    signal_codes = {s.code for s in memory_signals}
    pattern_fired = "PATTERN_RECURRENCE" in signal_codes
    case_substantive = {c for c in (current_case_codes or set())
                        if c not in _NOISE_CODES}

    kept: list[dict] = []
    for p in priors:
        same_vendor = bool(name) and p.get("vendor_name") == name
        if same_vendor:
            tagged = dict(p)
            tagged["_relevance"] = (
                "same vendor · prior BLOCK"
                if p.get("verdict") == "block" else
                "same vendor · prior interaction"
            )
            kept.append(tagged)
        elif pattern_fired:
            prior_substantive = {c for c in (p.get("signal_codes") or [])
                                 if c not in _NOISE_CODES}
            shared = sorted(prior_substantive & case_substantive)
            if not shared:
                # Cross-vendor prior whose only overlap is noise/meta codes
                # — not a real pattern recurrence. Drop from the audit trail.
                continue
            tagged = dict(p)
            head = shared[0]
            extra = f" +{len(shared) - 1}" if len(shared) > 1 else ""
            tagged["_relevance"] = f"shared pattern · {head}{extra}"
            kept.append(tagged)
    return kept


# ── Heuristics ───────────────────────────────────────────────────────────────

def _is_round_number(amount: float) -> bool:
    if amount < 1_000:
        return False
    rounded = round(amount)
    if abs(amount - rounded) > 0.005:
        return False
    # Trailing zeros beyond the hundreds place.
    return rounded % 1_000 == 0


def _just_below_threshold(amount: float) -> int | None:
    for thr in APPROVAL_THRESHOLDS:
        low = thr * (1 - JUST_BELOW_BAND)
        if low <= amount < thr:
            return thr
    return None


def _bank_routing_change(invoice: dict, vendor_match: dict | None) -> dict | None:
    """Return change detail when invoice payment instructions disagree with
    the vendor of record, or None when we can't tell (missing fields)."""
    if not vendor_match:
        return None
    inv_bank = _norm(invoice.get("bank_account") or invoice.get("payment_account"))
    inv_routing = _norm(invoice.get("routing_number"))
    vendor_bank = _norm(vendor_match.get("bank_account"))
    vendor_routing = _norm(vendor_match.get("routing_number"))
    if not (inv_bank or inv_routing) or not (vendor_bank or vendor_routing):
        return None
    if (inv_bank and vendor_bank and inv_bank != vendor_bank) or \
       (inv_routing and vendor_routing and inv_routing != vendor_routing):
        return {
            "invoice_bank_account": inv_bank,
            "invoice_routing_number": inv_routing,
            "vendor_bank_account": vendor_bank,
            "vendor_routing_number": vendor_routing,
        }
    return None


def _norm(value) -> str:
    return str(value).strip() if value not in (None, "") else ""


def _num(v) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _heuristic_summary(signals: list[RiskSignal], flagged_agents: list[str]) -> str:
    if not signals:
        return (f"Escalated by {', '.join(flagged_agents)} — no additional "
                f"forensic correlation found.")
    codes = [s.code.replace('_', ' ').lower() for s in signals if s.code != "INVESTIGATOR_NOTE"]
    return f"Forensic correlations: {', '.join(codes)}."


# ── Claude integration ──────────────────────────────────────────────────────

def _ask_claude(invoice: dict, reports: list[dict],
                investigator_signals: list[RiskSignal],
                priors: list[dict] | None = None) -> dict | None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    client = anthropic.Anthropic(api_key=api_key)
    model = os.environ.get("CLAUDE_MODEL", "claude-opus-4-5")

    priors_block = (
        "Prior similar cases retrieved from match_results (agent memory):\n"
        f"{json.dumps(priors, indent=2, default=str)}\n\n"
        if priors else
        "Prior similar cases retrieved from match_results: none.\n\n"
    )
    user_msg = (
        "Invoice:\n"
        f"{json.dumps(_invoice_brief(invoice), indent=2, default=str)}\n\n"
        "Specialist reports:\n"
        f"{json.dumps(reports, indent=2, default=str)}\n\n"
        "Forensic correlations you already surfaced:\n"
        f"{json.dumps([s.to_dict() for s in investigator_signals], indent=2, default=str)}\n\n"
        f"{priors_block}"
        "Call submit_investigation_note with your write-up. If a prior case "
        "is directly relevant, cite it by invoice_number."
    )
    try:
        resp = client.messages.create(
            model=model, max_tokens=800, temperature=0,
            system=SYSTEM_PROMPT,
            tools=[SUBMIT_NOTE_TOOL],
            tool_choice={"type": "tool", "name": "submit_investigation_note"},
            messages=[{"role": "user", "content": user_msg}],
        )
    except Exception as exc:
        log.warning("⚠️  Fraud Investigator Claude call failed (%s)", exc)
        return None
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "submit_investigation_note":
            return dict(block.input)
    return None


def _invoice_brief(invoice: dict) -> dict:
    keep = ("invoice_number", "vendor_name", "po_reference", "total_amount",
            "invoice_date", "due_date", "currency", "line_items",
            "bank_account", "routing_number", "payment_account", "scenario_id")
    return {k: invoice.get(k) for k in keep if k in invoice}


def _emit(started: float, verdict: Verdict, signals: list[RiskSignal],
          summary: str, detail: dict | None = None) -> dict:
    report = AgentReport(
        agent=AGENT_NAME,
        verdict=verdict,
        signals=signals,
        summary=summary,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
    )
    rep_dict = report.to_dict()
    if detail:
        rep_dict["detail"] = detail
    log.info("🕵️  Fraud Investigator: verdict=%s signals=%d  (%s)",
             verdict.value, len(signals), summary)
    return {"reports": [rep_dict]}
