"""Summarize one salvaged traversal-budget arm without claiming a pair result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, ".")

from scripts.summarize_reduced_traversal_budget_pair import _arm


def _read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_diagnostic_summary(
    report: dict,
    direct: dict,
    target: dict,
    stop_record: dict,
    *,
    experiment: str = "H-SCF-18-dev-t144-diagnostic",
    expected_traversals: int = 144,
) -> dict:
    if float(target["direct_fraction"]) != 0.7:
        raise ValueError("diagnostic arm uses an unexpected direct fraction")
    if stop_record.get("strength_metrics_inspected_before_decision") is not False:
        raise ValueError("compute downgrade must precede strength inspection")
    if "compute_budget_failure" not in str(stop_record.get("status", "")):
        raise ValueError("diagnostic summary requires a compute-budget stop record")
    arm = _arm(report, direct, target, expected_traversals)
    return {
        "format": "reduced-traversal-budget-single-diagnostic-v1",
        "experiment": experiment,
        "status": "diagnostic_only_no_formal_pair_result",
        "seed": int(report["seed"]),
        "formal_pair_pass": None,
        "formal_pair_failure_reason": "compute_budget",
        "diagnostic_gate_pass": bool(arm["pass"]),
        "interpretation": (
            "The arm may inform a future preregistered study but cannot classify "
            "H-SCF-18 or promote a model."
        ),
        "arm": arm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--direct", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--stop-record", required=True)
    parser.add_argument("--experiment", default="H-SCF-18-dev-t144-diagnostic")
    parser.add_argument("--expected-traversals", type=int, default=144)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    summary = build_diagnostic_summary(
        _read(args.report),
        _read(args.direct),
        _read(args.target),
        _read(args.stop_record),
        experiment=args.experiment,
        expected_traversals=args.expected_traversals,
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
