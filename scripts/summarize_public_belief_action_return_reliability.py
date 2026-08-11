"""Apply a frozen reliability gate to public-belief action-return reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize_reports(
    audit: dict,
    analysis: dict,
    *,
    minimum_difference: float = 0.25,
    minimum_rollouts_per_action: int = 256,
    maximum_mean_bootstrap_se: float = 0.10,
    minimum_reliable_decisive_rate: float = 0.50,
    minimum_split_pairs: int = 20,
    minimum_split_agreement: float = 0.75,
) -> dict:
    if analysis.get("format") != "public-belief-action-return-diagnostic-v2":
        raise ValueError("reliability gate requires the v2 paired diagnostic")
    paired = analysis["paired_bootstrap"]
    if float(paired["minimum_difference"]) != float(minimum_difference):
        raise ValueError("paired diagnostic used a different action threshold")
    rollout_counts = [int(value) for value in analysis["rollouts_per_action"]]
    split_reports = {}
    for axis in ("belief", "continuation"):
        matches = [
            report
            for report in analysis["split_half"][axis]
            if float(report["minimum_difference"]) == float(minimum_difference)
        ]
        if len(matches) != 1:
            raise ValueError(f"missing unique {axis} split diagnostic")
        split_reports[axis] = matches[0]

    gates = {
        "structural_audit": audit.get("status") == "accepted",
        "root_collection": float(audit["root_collection_rate"]) >= 0.85,
        "draw_rate": float(audit["draw_rate"]) < 0.30,
        "rollout_budget": (
            bool(rollout_counts)
            and min(rollout_counts) >= minimum_rollouts_per_action
        ),
        "bootstrap_se": (
            float(paired["mean_bootstrap_se"])
            <= maximum_mean_bootstrap_se
        ),
        "reliable_decisive_rate": (
            float(paired["reliable_decisive_rate"])
            >= minimum_reliable_decisive_rate
        ),
    }
    for axis, report in split_reports.items():
        gates[f"{axis}_split_pairs"] = (
            int(report["decisive_pairs_in_both_halves"])
            >= minimum_split_pairs
        )
        gates[f"{axis}_split_agreement"] = (
            float(report["pair_direction_agreement"])
            >= minimum_split_agreement
        )
    return {
        "format": "public-belief-action-return-reliability-gate-v1",
        "status": "accepted" if all(gates.values()) else "rejected",
        "gates": gates,
        "passed_gates": sum(bool(value) for value in gates.values()),
        "total_gates": len(gates),
        "metrics": {
            "rollouts_per_action": rollout_counts,
            "mean_bootstrap_se": float(paired["mean_bootstrap_se"]),
            "reliable_decisive_rate": float(
                paired["reliable_decisive_rate"]
            ),
            "reliable_decisive_pairs": int(
                paired["reliable_decisive_pairs"]
            ),
            "decisive_pairs": int(paired["decisive_pairs"]),
            "belief_split_pairs": int(
                split_reports["belief"]["decisive_pairs_in_both_halves"]
            ),
            "belief_split_agreement": float(
                split_reports["belief"]["pair_direction_agreement"]
            ),
            "continuation_split_pairs": int(
                split_reports["continuation"][
                    "decisive_pairs_in_both_halves"
                ]
            ),
            "continuation_split_agreement": float(
                split_reports["continuation"]["pair_direction_agreement"]
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Action-return reliability gate")
    parser.add_argument("--audit", required=True)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    audit_path = Path(args.audit)
    analysis_path = Path(args.analysis)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    report = summarize_reports(audit, analysis)
    report.update(
        {
            "audit": str(audit_path.resolve()),
            "analysis": str(analysis_path.resolve()),
        }
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
