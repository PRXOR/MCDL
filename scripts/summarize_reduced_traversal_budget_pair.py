"""Summarize a paired reduced warm-start traversal-budget study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _arm(report: dict, direct: dict, target: dict, expected_traversals: int) -> dict:
    if report.get("advantage_warm_start") is not True:
        raise ValueError("traversal-budget arm is not warm-started")
    if int(report["traversals_per_player"]) != expected_traversals:
        raise ValueError("traversal-budget arm has an unexpected traversal count")
    if int(report["iterations"]) != 50 or int(report["eval_every"]) != 50:
        raise ValueError("traversal-budget arm has an unexpected training horizon")
    profiles = target["profiles"]
    direct_conflicts = int(
        direct["weight_schemes"]["strategy_visit"]["aliases"][
            "conflicting_groups"
        ]
    )
    target_conflicts = int(target["aliases"]["conflicting_groups"])
    gates = {
        "target_exploitability": {
            "actual": float(profiles["conservative"]["exploitability"]),
            "maximum": 0.0075,
            "pass": float(profiles["conservative"]["exploitability"]) <= 0.0075,
        },
        "average_draw": {
            "actual": float(profiles["average"]["outcomes"]["draw"]),
            "maximum_exclusive": 0.3,
            "pass": float(profiles["average"]["outcomes"]["draw"]) < 0.3,
        },
        "target_draw": {
            "actual": float(profiles["conservative"]["outcomes"]["draw"]),
            "maximum_exclusive": 0.3,
            "pass": float(profiles["conservative"]["outcomes"]["draw"]) < 0.3,
        },
        "canonical_conflicting_aliases": {
            "direct": direct_conflicts,
            "target": target_conflicts,
            "pass": direct_conflicts == 0 and target_conflicts == 0,
        },
    }
    history = report["cfr_history"][-1]
    return {
        "traversals_per_player": expected_traversals,
        "elapsed_seconds": float(report["elapsed_seconds"]),
        "average": profiles["average"],
        "direct": profiles["direct"],
        "target": profiles["conservative"],
        "fit": history["advantage_fit"],
        "coverage": {
            "advantage": history["advantage_coverage"],
            "strategy": history["strategy_coverage"],
        },
        "gates": gates,
        "pass": all(gate["pass"] for gate in gates.values()),
    }


def build_summary(
    low_report: dict,
    high_report: dict,
    low_direct: dict,
    high_direct: dict,
    low_target: dict,
    high_target: dict,
    *,
    low_traversals: int = 144,
    high_traversals: int = 192,
) -> dict:
    if int(low_report["seed"]) != int(high_report["seed"]):
        raise ValueError("paired traversal arms use different seeds")
    if float(low_target["direct_fraction"]) != 0.7 or float(
        high_target["direct_fraction"]
    ) != 0.7:
        raise ValueError("paired traversal arms use an unexpected direct fraction")
    low = _arm(low_report, low_direct, low_target, low_traversals)
    high = _arm(high_report, high_direct, high_target, high_traversals)
    selected = low_traversals if low["pass"] else high_traversals if high["pass"] else None
    return {
        "format": "reduced-traversal-budget-pair-summary-v1",
        "seed": int(low_report["seed"]),
        "contract": {
            "low_traversals": low_traversals,
            "high_traversals": high_traversals,
            "iterations": 50,
            "direct_fraction": 0.7,
            "max_target_exploitability": 0.0075,
            "max_draw": 0.3,
        },
        "low": low,
        "high": high,
        "selected_traversals": selected,
        "pass": selected is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "low-report",
        "high-report",
        "low-direct",
        "high-direct",
        "low-target",
        "high-target",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--low-traversals", type=int, default=144)
    parser.add_argument("--high-traversals", type=int, default=192)
    args = parser.parse_args()
    summary = build_summary(
        _read(args.low_report),
        _read(args.high_report),
        _read(args.low_direct),
        _read(args.high_direct),
        _read(args.low_target),
        _read(args.high_target),
        low_traversals=args.low_traversals,
        high_traversals=args.high_traversals,
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
