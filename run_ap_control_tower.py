"""
run_ap_control_tower.py
───────────────────────
CLI driver for the AP Control Tower agent team.

Examples:
  # Run against one invoice by Box file id:
  python run_ap_control_tower.py 2243339128173

  # Run against every seeded scenario invoice and show a verdict table:
  python run_ap_control_tower.py --all-scenarios
"""

from __future__ import annotations

import argparse
import logging
import sys

from dotenv import load_dotenv

from agents.graph import run_for_invoice
from mongo_client import list_seeded_invoices

load_dotenv(override=True)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

EXPECTED = {
    "S1": "approve",
    "S2": "hold_for_review",
    "S3": "block",
    "S4": "block",
    "S5": "block",
}


def _print_report(final: dict) -> None:
    inv = (final.get("invoice") or {})
    fv = final.get("final_verdict") or {}
    print(f"\n  Invoice: {inv.get('invoice_number')} | Vendor: {inv.get('vendor_name')}"
          f" | PO ref: {inv.get('po_reference') or '∅'}")
    print(f"  Verdict: {fv.get('verdict','?').upper()}  "
          f"Risk: {fv.get('risk_score','?')}/100  "
          f"(decided_by={fv.get('decided_by','?')})")
    print(f"  Summary: {fv.get('summary','')}")
    for r in final.get("reports") or []:
        sigs = r.get("signals") or []
        codes = ", ".join(s["code"] for s in sigs) or "—"
        print(f"    • {r['agent']:<22} {r['verdict']:<16} {len(sigs)} signal(s)  [{codes}]")
    for action in (fv.get("recommended_actions") or []):
        print(f"  → {action}")


def run_single(box_file_id: str) -> dict:
    final = run_for_invoice(box_file_id)
    _print_report(final)
    return final


def run_all_scenarios() -> int:
    seeded = list_seeded_invoices(
        projection={"_id": 0, "box_file_id": 1, "scenario_id": 1,
                    "invoice_number": 1},
        sort=[("scenario_id", 1), ("invoice_number", 1)],
    )
    if not seeded:
        log.error("No scenario invoices in MongoDB. Run seed_3way_scenarios.py first.")
        return 1

    print("=" * 80)
    print(f"Running AP Control Tower across {len(seeded)} scenario invoices")
    print("=" * 80)

    summary: list[tuple[str, str, str, str]] = []
    for s in seeded:
        scn = s.get("scenario_id", "?")
        print(f"\n── Scenario {scn} ──")
        final = run_single(s["box_file_id"])
        verdict = (final.get("final_verdict") or {}).get("verdict", "?")
        expected = EXPECTED.get(scn, "?")
        ok = "✅" if verdict == expected else "❌"
        summary.append((scn, s.get("invoice_number", "?"), verdict, f"{ok} expected {expected}"))

    print("\n" + "=" * 80)
    print(f"{'Scn':<6}{'Invoice':<14}{'Verdict':<18}{'Check'}")
    print("-" * 80)
    failures = 0
    for scn, inv, verdict, check in summary:
        if "❌" in check:
            failures += 1
        print(f"{scn:<6}{inv:<14}{verdict:<18}{check}")
    print("=" * 80)
    print(f"Result: {len(summary) - failures}/{len(summary)} scenarios match expected verdict.")
    return 0 if failures == 0 else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("box_file_id", nargs="?", help="Box file id of an invoice to evaluate")
    ap.add_argument("--all-scenarios", action="store_true",
                    help="Run all seeded scenarios end-to-end and show a verdict matrix")
    args = ap.parse_args()

    if args.all_scenarios:
        return run_all_scenarios()
    if args.box_file_id:
        run_single(args.box_file_id)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
