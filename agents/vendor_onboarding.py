"""
agents.vendor_onboarding
────────────────────────
Onboarding due-diligence investigator. Fires (under the hybrid DAG) only
when the supervisor escalates to HOLD/BLOCK; runs lightweight heuristic
checks on the submitted vendor identity and asks Claude to produce a
vendor risk profile + an onboarding checklist the AP team should complete
before the vendor's first payment is released.

Memory-augmented: before calling Claude, queries `match_results` (via
`mongo_client.find_vendor_history`) for every prior interaction with this
exact vendor name. Two signals can be emitted from memory:
  • ONBOARDING_FIRST_INTERACTION — no prior `match_results` row exists
  • ONBOARDING_RECURRING_ISSUES — same vendor has prior HOLD/BLOCK rows
The history is passed into the Claude prompt so the checklist can be
tailored to the vendor's track record.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time

import anthropic

from mongo_client import find_vendor_history

from .base import (
    AgentReport,
    APState,
    RiskSignal,
    Severity,
    Verdict,
)

log = logging.getLogger(__name__)

AGENT_NAME = "vendor_onboarding"

# Suffix tokens that typically signal a real registered business entity.
BUSINESS_ENTITY_TOKENS = {
    "llc", "inc", "incorporated", "corp", "corporation", "ltd", "limited",
    "co", "company", "gmbh", "ag", "sa", "bv", "plc", "llp", "lp",
}

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

SYSTEM_PROMPT = """You are a Vendor Onboarding Analyst at MongoDB's AP team.

An invoice has arrived from a vendor that is either unknown or only a
soft (fuzzy / semantic) match against our vendor master. Your job is to
write a short risk profile and an onboarding checklist the AP team must
complete before this vendor's first payment is released.

Be concrete and procedural. Reference the specific signals provided.
Keep the profile to ≤3 sentences. The checklist should contain 3-5
concrete, verifiable steps (e.g. "Request W-9 form", "Verify bank account
ownership via micro-deposit", "Confirm business address against EIN
registry").
"""

SUBMIT_PROFILE_TOOL = {
    "name": "submit_onboarding_profile",
    "description": "Submit your vendor onboarding risk profile and checklist.",
    "input_schema": {
        "type": "object",
        "properties": {
            "risk_level": {"type": "string",
                           "enum": ["low", "medium", "high"]},
            "profile": {"type": "string",
                        "description": "≤3 sentence vendor risk profile."},
            "onboarding_checklist": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 3, "maxItems": 5,
            },
        },
        "required": ["risk_level", "profile", "onboarding_checklist"],
    },
}


def vendor_onboarding_node(state: APState) -> dict:
    started = time.perf_counter()
    invoice = state.get("invoice") or {}
    vendor_match = state.get("vendor_match")
    reports = state.get("reports") or []
    signals: list[RiskSignal] = []

    vendor_name = (invoice.get("vendor_name") or "").strip()
    strategy = (vendor_match or {}).get("match_strategy")

    # On-file vendors don't need onboarding due-diligence.
    if vendor_match and strategy == "exact":
        return _emit(started, Verdict.APPROVE, signals,
                     f"Vendor '{vendor_name}' is on file (exact match) — no onboarding needed.")

    # ── Identity completeness heuristics ─────────────────────────────────────
    has_entity = _has_business_entity_suffix(vendor_name)
    if vendor_name and not has_entity:
        signals.append(RiskSignal(
            code="MISSING_ENTITY_SUFFIX",
            severity=Severity.LOW,
            message=(f"Vendor name '{vendor_name}' is missing a registered "
                     f"business entity suffix (LLC, Inc, Corp, Ltd, …). "
                     f"Confirm legal entity before onboarding."),
            detail={"submitted_name": vendor_name},
        ))

    if not invoice.get("vendor_address") and not invoice.get("address"):
        signals.append(RiskSignal(
            code="MISSING_VENDOR_ADDRESS",
            severity=Severity.MEDIUM,
            message=("Invoice carries no vendor address — onboarding requires "
                     "a verifiable physical address."),
            detail={"submitted_name": vendor_name},
        ))

    if not invoice.get("bank_account") and not invoice.get("payment_account"):
        signals.append(RiskSignal(
            code="MISSING_PAYMENT_DETAILS",
            severity=Severity.MEDIUM,
            message=("Invoice carries no bank / payment details — onboarding "
                     "requires a verified bank account (micro-deposit or voided check)."),
            detail={"submitted_name": vendor_name},
        ))

    # ── Why are we onboarding (or re-confirming)? ───────────────────────────
    reason = _onboarding_reason(strategy, vendor_match, reports)
    signals.append(RiskSignal(
        code=reason["code"],
        severity=reason["severity"],
        message=reason["message"],
        detail=reason["detail"],
    ))

    # ── Memory: vendor history from match_results ───────────────────────────
    history = _consult_memory(vendor_name, invoice.get("box_file_id"))
    signals.extend(_signals_from_history(vendor_name, history))

    # ── Verdict roll-up — onboarding is always at least HOLD ────────────────
    if any(s.severity == Severity.HIGH for s in signals):
        verdict = Verdict.BLOCK
    else:
        verdict = Verdict.HOLD

    profile = _ask_claude(invoice, vendor_match, reports, signals, history)
    summary = (profile["profile"] if profile
               else f"Onboarding due-diligence required ({reason['code'].lower()}).")
    detail_blob = dict(profile) if profile else {}
    if history:
        detail_blob["vendor_history"] = history

    if profile:
        signals.append(RiskSignal(
            code="ONBOARDING_CHECKLIST",
            severity=Severity.INFO,
            message=profile["profile"],
            detail={
                "risk_level": profile.get("risk_level"),
                "checklist": profile.get("onboarding_checklist") or [],
                "decided_by": "claude",
            },
        ))

    return _emit(started, verdict, signals, summary, detail=detail_blob)


def _consult_memory(vendor_name: str,
                    box_file_id: str | None) -> list[dict]:
    """Pull every prior interaction with this vendor from match_results."""
    if not vendor_name:
        return []
    try:
        return find_vendor_history(
            vendor_name,
            exclude_box_file_id=box_file_id,
            limit=10,
        )
    except Exception as exc:
        log.warning("⚠️  Vendor Onboarding memory lookup failed (%s)", exc)
        return []


def _signals_from_history(vendor_name: str,
                          history: list[dict]) -> list[RiskSignal]:
    """Turn vendor history into onboarding signals."""
    out: list[RiskSignal] = []
    if not vendor_name:
        return out
    if not history:
        out.append(RiskSignal(
            code="ONBOARDING_FIRST_INTERACTION",
            severity=Severity.LOW,
            message=(f"No prior match_results row exists for '{vendor_name}' — "
                     f"this is the first audited interaction with this vendor."),
            detail={"vendor_name": vendor_name},
        ))
        return out
    bad = [h for h in history if h.get("verdict") in ("hold_for_review", "block")]
    if bad:
        out.append(RiskSignal(
            code="ONBOARDING_RECURRING_ISSUES",
            severity=Severity.HIGH,
            message=(f"'{vendor_name}' has {len(bad)} prior interaction(s) that "
                     f"ended in HOLD or BLOCK — onboarding cannot be approved "
                     f"until the underlying issues are resolved."),
            detail={"prior_problem_count": len(bad),
                    "total_prior_interactions": len(history)},
        ))
    return out


def _has_business_entity_suffix(name: str) -> bool:
    if not name:
        return False
    tokens = _NON_ALNUM.sub(" ", name.lower()).split()
    return any(t in BUSINESS_ENTITY_TOKENS for t in tokens)


def _onboarding_reason(strategy: str | None, vendor_match: dict | None,
                       reports: list[dict]) -> dict:
    closest = (vendor_match or {}).get("vendor_name")

    # If vendor_reputation already raised a lookalike, that's the strongest
    # reason — onboarding inherits that risk level.
    for rep in reports:
        if rep.get("agent") != "vendor_reputation":
            continue
        for sig in rep.get("signals") or []:
            code = sig.get("code", "")
            if code == "VENDOR_LOOKALIKE":
                return {
                    "code": "ONBOARDING_LOOKALIKE_RISK",
                    "severity": Severity.HIGH,
                    "message": ("Onboarding is required for a vendor that "
                                "lexically resembles an existing payee — "
                                "high impersonation risk."),
                    "detail": {"closest_known_vendor": closest},
                }
            if code == "VENDOR_FUZZY_ONLY":
                return {
                    "code": "ONBOARDING_SOFT_MATCH",
                    "severity": Severity.MEDIUM,
                    "message": (f"Vendor only fuzzy-matches '{closest}' — "
                                f"confirm it is a genuinely new entity, not "
                                f"a re-brand or alias."),
                    "detail": {"closest_known_vendor": closest,
                               "match_strategy": strategy},
                }

    if strategy == "atlas_fuzzy":
        return {
            "code": "ONBOARDING_SOFT_MATCH",
            "severity": Severity.MEDIUM,
            "message": (f"Vendor only fuzzy-matches '{closest}' — "
                        f"confirm identity before onboarding."),
            "detail": {"closest_known_vendor": closest,
                       "match_strategy": strategy},
        }

    return {
        "code": "ONBOARDING_NEW_VENDOR",
        "severity": Severity.MEDIUM,
        "message": ("Vendor has no match in our vendor master — full "
                    "onboarding due-diligence required."),
        "detail": {},
    }


def _ask_claude(invoice: dict, vendor_match: dict | None,
                reports: list[dict], onboarding_signals: list[RiskSignal],
                history: list[dict] | None = None) -> dict | None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    client = anthropic.Anthropic(api_key=api_key)
    model = os.environ.get("CLAUDE_MODEL", "claude-opus-4-5")

    history_block = (
        "Vendor history retrieved from match_results (agent memory):\n"
        f"{json.dumps(history, indent=2, default=str)}\n\n"
        if history else
        "Vendor history retrieved from match_results: none (first interaction).\n\n"
    )
    user_msg = (
        "Vendor under onboarding review:\n"
        f"{json.dumps(_vendor_brief(invoice, vendor_match), indent=2, default=str)}\n\n"
        "Reputation specialist's findings:\n"
        f"{json.dumps([r for r in reports if r.get('agent') == 'vendor_reputation'], indent=2, default=str)}\n\n"
        "Onboarding heuristic signals already raised:\n"
        f"{json.dumps([s.to_dict() for s in onboarding_signals], indent=2, default=str)}\n\n"
        f"{history_block}"
        "Call submit_onboarding_profile with your write-up. Tailor the "
        "checklist to the vendor's track record (first-time vs. recurring)."
    )
    try:
        resp = client.messages.create(
            model=model, max_tokens=800, temperature=0,
            system=SYSTEM_PROMPT,
            tools=[SUBMIT_PROFILE_TOOL],
            tool_choice={"type": "tool", "name": "submit_onboarding_profile"},
            messages=[{"role": "user", "content": user_msg}],
        )
    except Exception as exc:
        log.warning("⚠️  Vendor Onboarding Claude call failed (%s)", exc)
        return None
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "submit_onboarding_profile":
            return dict(block.input)
    return None


def _vendor_brief(invoice: dict, vendor_match: dict | None) -> dict:
    return {
        "submitted_vendor_name": invoice.get("vendor_name"),
        "submitted_vendor_address": invoice.get("vendor_address") or invoice.get("address"),
        "submitted_bank_account": invoice.get("bank_account") or invoice.get("payment_account"),
        "submitted_routing_number": invoice.get("routing_number"),
        "vendor_of_record": {
            "vendor_name": (vendor_match or {}).get("vendor_name"),
            "match_strategy": (vendor_match or {}).get("match_strategy"),
            "match_score": (vendor_match or {}).get("match_score"),
        } if vendor_match else None,
    }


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
    log.info("🪪  Vendor Onboarding: verdict=%s signals=%d  (%s)",
             verdict.value, len(signals), summary)
    return {"reports": [rep_dict]}
