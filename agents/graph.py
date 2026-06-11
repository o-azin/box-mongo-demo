"""
agents.graph
────────────
LangGraph DAG wiring the AP Control Tower agent team.

    START ─► intake ─┬─► three_way_match     ─┐
                     ├─► duplicate_detector  ─┤
                     ├─► vendor_reputation   ─┼─► supervisor ─┬─► finalize ─► END   (approve)
                     └─► price_anomaly       ─┘               │
                                                              └─► fraud_investigator   ─┐
                                                                  vendor_onboarding    ─┴─► finalize ─► END
                                                                                            (hold / block)

Tier 1 — four specialists fan out from intake and run independently.
Supervisor — Claude consolidates the specialist reports into a preliminary
verdict. APPROVE short-circuits straight to finalize. HOLD/BLOCK fans out
to the Tier 2 investigators in parallel; each pulls priors from MongoDB
(`match_results`) as agent memory before writing its case file.
Finalize — single persistence point. The `match_results` row always
reflects the complete agent team's output (specialists + investigators).

`reports` uses an additive reducer so every node contributes one entry
without overwriting the others.
"""

from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph

from .base import APState, Verdict
from .duplicate_detector import duplicate_detector_node
from .finalize import finalize_node
from .fraud_investigator import fraud_investigator_node
from .intake import intake_node
from .price_anomaly import price_anomaly_node
from .supervisor import supervisor_node
from .three_way_match import three_way_match_node
from .vendor_onboarding import vendor_onboarding_node
from .vendor_reputation import vendor_reputation_node

log = logging.getLogger(__name__)

SPECIALISTS = ("three_way_match", "duplicate_detector",
               "vendor_reputation", "price_anomaly")
INVESTIGATORS = ("fraud_investigator", "vendor_onboarding")

ESCALATING_VERDICTS = {Verdict.HOLD.value, Verdict.BLOCK.value}


def _route_after_supervisor(state: APState) -> list[str]:
    """Hybrid conditional fan-out.

    APPROVE  → finalize (skip Tier 2 — keeps clean invoices fast & cheap).
    HOLD/BLOCK → both investigators in parallel; they write the case file
                 that the AP analyst will read in the Control Tower.
    """
    decision = state.get("final_verdict") or {}
    if decision.get("verdict") in ESCALATING_VERDICTS:
        return list(INVESTIGATORS)
    return ["finalize"]


def build_graph():
    """Compile and return the AP Control Tower LangGraph app."""
    g = StateGraph(APState)
    g.add_node("intake", intake_node)
    g.add_node("three_way_match", three_way_match_node)
    g.add_node("duplicate_detector", duplicate_detector_node)
    g.add_node("vendor_reputation", vendor_reputation_node)
    g.add_node("price_anomaly", price_anomaly_node)
    g.add_node("supervisor", supervisor_node)
    g.add_node("fraud_investigator", fraud_investigator_node)
    g.add_node("vendor_onboarding", vendor_onboarding_node)
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "intake")
    # Tier 1: intake → 4 specialists in parallel.
    for specialist in SPECIALISTS:
        g.add_edge("intake", specialist)
    # Tier 1 → supervisor: supervisor waits for every specialist to finish.
    for specialist in SPECIALISTS:
        g.add_edge(specialist, "supervisor")
    # Supervisor → (investigators | finalize) based on the preliminary verdict.
    g.add_conditional_edges(
        "supervisor",
        _route_after_supervisor,
        path_map={
            "fraud_investigator": "fraud_investigator",
            "vendor_onboarding": "vendor_onboarding",
            "finalize": "finalize",
        },
    )
    # Tier 2 → finalize.
    for investigator in INVESTIGATORS:
        g.add_edge(investigator, "finalize")
    g.add_edge("finalize", END)
    return g.compile()


def run_for_invoice(invoice_box_file_id: str) -> dict:
    """Run the full DAG for a single invoice (by Box file id) and return final state."""
    app = build_graph()
    initial: APState = {"invoice_box_file_id": invoice_box_file_id, "reports": []}
    final = app.invoke(initial)
    return final
