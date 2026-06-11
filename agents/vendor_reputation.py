"""
agents.vendor_reputation
────────────────────────
Catches vendor impersonation / typo-squatting using MongoDB Atlas Search
fuzzy matching. Vector search is also consulted (via `vendor_hybrid_search`)
but only as a tie-breaker for hit ranking — semantic similarity alone is
not a reputation concern. Two distinct vendors in the same industry will
look semantically similar by design (e.g. "Northwind Office Equipment"
vs. "Acme Office Supplies" both score high in the embedding space) and
flagging that as a risk would generate constant false positives.

Trust ladder (reputation is exclusively about impersonation risk —
unknown vendors are not a reputation problem, they're an onboarding
problem and are reported informationally, not as a risk):
  • exact name match              → APPROVE (vendor on file)
  • fuzzy hit + tight char        → BLOCK   (typo-squat lookalike,
    similarity ≥ LOOKALIKE_MIN_SIMILARITY)   e.g. "Globex Consultng LLC"
                                             vs. "Globex Consulting LLC"
  • fuzzy hit, borderline char    → HOLD    (likely typo — confirm by hand,
    VENDOR_FUZZY_NAME_SIMILARITY_MIN         find_vendor's similarity floor
    ≤ similarity < LOOKALIKE_MIN_SIMILARITY) ensures we never land here on
                                             common-word noise alone)
  • no lexical neighbor at all    → APPROVE (genuinely unknown vendor —
                                             not an impersonation case;
                                             VENDOR_UNKNOWN emitted as LOW
                                             so the dashboard still shows
                                             "no prior history" but it
                                             doesn't escalate the verdict)
"""

from __future__ import annotations

import logging
import time

from mongo_client import (
    VENDOR_FUZZY_NAME_SIMILARITY_MIN,
    vendor_hybrid_search,
    vendor_name_similarity,
)

from .base import (
    AgentReport,
    APState,
    RiskSignal,
    Severity,
    Verdict,
)

log = logging.getLogger(__name__)

AGENT_NAME = "vendor_reputation"

# Hybrid RRF score above which we treat the top hit as worth examining at all.
HYBRID_MIN_RRF = 0.015

# Character-level similarity required to call a fuzzy hit an impersonation
# attempt. Damerau-Levenshtein normalized to [0,1] over max(len(a), len(b)).
# 0.80 means at most ~20% of characters differ — e.g. "Globex Consulting LLC"
# vs "Globex Consultng LLC" ≈ 0.95, while "Northwind Office Equipment" vs
# "Acme Office Supplies" ≈ 0.31 (correctly rejected).
LOOKALIKE_MIN_SIMILARITY = 0.80

# Back-compat alias: this used to be the agent's private helper. Callers
# (tests) keep importing it under the old name.
_name_similarity = vendor_name_similarity


def vendor_reputation_node(state: APState) -> dict:
    started = time.perf_counter()
    invoice = state.get("invoice") or {}
    direct_match = state.get("vendor_match")  # from intake: find_vendor() result
    signals: list[RiskSignal] = []

    vendor_name = (invoice.get("vendor_name") or "").strip()

    if not vendor_name:
        signals.append(RiskSignal(
            code="VENDOR_NAME_MISSING",
            severity=Severity.HIGH,
            message="Invoice carries no vendor name.",
        ))
        return _emit(started, Verdict.HOLD, signals, "Vendor name missing.")

    # Case 1: exact match on the vendor name — trusted.
    if direct_match and direct_match.get("match_strategy") == "exact":
        return _emit(
            started, Verdict.APPROVE, signals,
            f"Vendor '{vendor_name}' is on file (exact match).",
        )

    # Case 2: typo-squat (impersonation) — requires a LEXICAL fuzzy hit
    # *and* tight character-level similarity. Semantic-only neighborhood
    # never reaches this branch: two distinct vendors in the same industry
    # are expected to look semantically alike and are not a reputation
    # concern on their own (vendor_onboarding handles new-vendor diligence).
    hybrid_hits = vendor_hybrid_search(vendor_name, limit=3)
    top_hit = hybrid_hits[0] if hybrid_hits else None

    if top_hit and (top_hit.get("vendor_name") or "").lower() != vendor_name.lower() \
            and top_hit.get("rrf_score", 0) >= HYBRID_MIN_RRF \
            and top_hit.get("fuzzy_rank") is not None:
        hit_name = top_hit.get("vendor_name") or ""
        similarity = _name_similarity(vendor_name, hit_name)

        # Strong lookalike → block. Fuzzy lexical match (bounded by
        # VENDOR_FUZZY_MAX_EDITS in Atlas Search) plus a tight normalized
        # edit-distance similarity at the character level.
        if similarity >= LOOKALIKE_MIN_SIMILARITY:
            signals.append(RiskSignal(
                code="VENDOR_LOOKALIKE",
                severity=Severity.CRITICAL,
                message=(f"Vendor '{vendor_name}' closely resembles known vendor "
                         f"'{hit_name}' (similarity {similarity:.2f}, "
                         f"RRF score {top_hit.get('rrf_score'):.3f}). "
                         f"Possible impersonation / typo-squat."),
                detail={
                    "submitted_name": vendor_name,
                    "closest_known_vendor": hit_name,
                    "name_similarity": round(similarity, 3),
                    "rrf_score": top_hit.get("rrf_score"),
                    "fuzzy_rank": top_hit.get("fuzzy_rank"),
                    "vector_rank": top_hit.get("vector_rank"),
                    "match_method": "atlas_search_fuzzy",
                },
            ))
            return _emit(
                started, Verdict.BLOCK, signals,
                f"Lookalike of known vendor '{hit_name}' → block.",
            )

    # Case 3: no impersonation evidence — fall through to identity check.
    # Only `atlas_fuzzy` direct matches count as "we lexically matched a
    # known vendor"; `semantic_vector` matches don't imply identity overlap
    # and are treated as unknown for onboarding purposes.
    #
    # find_vendor already applies VENDOR_FUZZY_NAME_SIMILARITY_MIN before
    # tagging a hit as `atlas_fuzzy`, but we re-check here as defense-in-
    # depth in case the upstream policy is ever relaxed.  A genuine typo
    # ("Globex Consultng LLC" → "Globex Consulting LLC", char-sim ~0.95)
    # passes both gates; common-word noise ("Northwind Office Equipment"
    # vs "Acme Office Supplies", char-sim ~0.31) is rejected and falls
    # through to VENDOR_UNKNOWN, where the onboarding investigator can
    # run new-vendor due diligence with no false impersonation drama.
    if direct_match and direct_match.get("match_strategy") == "atlas_fuzzy":
        hit_name = direct_match.get("vendor_name") or ""
        char_sim = (direct_match.get("name_similarity")
                    or _name_similarity(vendor_name, hit_name))
        if char_sim >= VENDOR_FUZZY_NAME_SIMILARITY_MIN:
            signals.append(RiskSignal(
                code="VENDOR_FUZZY_ONLY",
                severity=Severity.MEDIUM,
                message=(f"Vendor '{vendor_name}' only matches '{hit_name}' "
                         f"via Atlas Search fuzzy matching "
                         f"(char similarity {char_sim:.2f}, below the "
                         f"{LOOKALIKE_MIN_SIMILARITY:.2f} lookalike threshold). "
                         f"Likely a typo of the known vendor — confirm before payment."),
                detail={"submitted_name": vendor_name,
                        "closest_known_vendor": hit_name,
                        "name_similarity": round(char_sim, 3),
                        "match_strategy": direct_match.get("match_strategy"),
                        "match_score": direct_match.get("match_score")},
            ))
            return _emit(
                started, Verdict.HOLD, signals,
                f"Fuzzy-only vendor match against '{hit_name}' → review.",
            )

    # Case 4: no impersonation evidence at all. Vendor is simply not on
    # file and shares no lexical neighborhood with any known payee. That
    # is an onboarding question, not a reputation question — reputation
    # approves and emits VENDOR_UNKNOWN as a LOW informational signal so
    # the UI can still surface "no prior history" without falsely flagging
    # legitimate new vendors as impersonation risks.
    signals.append(RiskSignal(
        code="VENDOR_UNKNOWN",
        severity=Severity.LOW,
        message=(f"Vendor '{vendor_name}' is not on file and has no "
                 f"lexical neighbor in our vendor database — no "
                 f"impersonation risk detected."),
        detail={"submitted_name": vendor_name},
    ))
    return _emit(
        started, Verdict.APPROVE, signals,
        f"No impersonation evidence for '{vendor_name}' (vendor not on file).",
    )


def _emit(started: float, verdict: Verdict, signals: list[RiskSignal], summary: str) -> dict:
    report = AgentReport(
        agent=AGENT_NAME,
        verdict=verdict,
        signals=signals,
        summary=summary,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
    )
    log.info("🏢  Vendor Reputation: verdict=%s signals=%d  (%s)",
             verdict.value, len(signals), summary)
    return {"reports": [report.to_dict()]}
