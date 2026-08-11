"""Summarize a paired cold-versus-warm reduced Neural CFR study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


FROZEN_REPORT_FIELDS = (
    "seed",
    "iterations",
    "traversals_per_player",
    "advantage_steps_per_player_iteration",
    "policy_steps",
    "batch_size",
    "advantage_learning_rate",
    "policy_learning_rate",
    "regret_scale",
    "regret_target_normalization",
    "nonpositive_fallback",
    "chance_sampling",
    "averaging_delay",
    "network_kwargs",
    "tree",
    "deterministic",
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_pair(
    cold_report: dict,
    warm_report: dict,
    cold_conservative: dict,
    warm_conservative: dict,
    *,
    expected_iterations: int,
    expected_advantage_steps: int,
    expected_direct_fraction: float,
) -> None:
    if cold_report.get("advantage_warm_start") is not False:
        raise ValueError("cold report is not a reinitialized control")
    if warm_report.get("advantage_warm_start") is not True:
        raise ValueError("warm report does not enable advantage warm-start")
    for field in FROZEN_REPORT_FIELDS:
        if cold_report.get(field) != warm_report.get(field):
            raise ValueError(f"paired report field differs: {field}")
    if int(cold_report["iterations"]) != expected_iterations:
        raise ValueError("paired reports have an unexpected iteration count")
    if (
        int(cold_report["advantage_steps_per_player_iteration"])
        != expected_advantage_steps
    ):
        raise ValueError("paired reports have an unexpected advantage-step budget")
    for audit in (cold_conservative, warm_conservative):
        if float(audit["direct_fraction"]) != expected_direct_fraction:
            raise ValueError("conservative audit has an unexpected direct fraction")


def _arm_metrics(report: dict, direct: dict, conservative: dict) -> dict:
    direct_profile = conservative["profiles"]["direct"]
    average_profile = conservative["profiles"]["average"]
    conservative_profile = conservative["profiles"]["conservative"]
    final_history = report["cfr_history"][-1]
    return {
        "elapsed_seconds": float(report["elapsed_seconds"]),
        "average": average_profile,
        "direct": direct_profile,
        "conservative": conservative_profile,
        "fit": final_history["advantage_fit"],
        "coverage": {
            "advantage": final_history["advantage_coverage"],
            "strategy": final_history["strategy_coverage"],
        },
        "aliases": {
            "direct_conflicting_groups": int(
                direct["weight_schemes"]["strategy_visit"]["aliases"][
                    "conflicting_groups"
                ]
            ),
            "conservative_conflicting_groups": int(
                conservative["aliases"]["conflicting_groups"]
            ),
        },
    }


def build_summary(
    cold_report: dict,
    warm_report: dict,
    cold_direct: dict,
    warm_direct: dict,
    cold_conservative: dict,
    warm_conservative: dict,
    *,
    expected_iterations: int = 50,
    expected_advantage_steps: int = 100,
    expected_direct_fraction: float = 0.7,
    min_conservative_relative_improvement: float = 0.2,
    max_warm_average_draw: float = 0.3,
    max_runtime_ratio: float = 1.1,
) -> dict:
    _validate_pair(
        cold_report,
        warm_report,
        cold_conservative,
        warm_conservative,
        expected_iterations=expected_iterations,
        expected_advantage_steps=expected_advantage_steps,
        expected_direct_fraction=expected_direct_fraction,
    )
    cold = _arm_metrics(cold_report, cold_direct, cold_conservative)
    warm = _arm_metrics(warm_report, warm_direct, warm_conservative)
    cold_conservative_value = float(cold["conservative"]["exploitability"])
    warm_conservative_value = float(warm["conservative"]["exploitability"])
    if cold_conservative_value <= 0.0:
        raise ValueError("cold conservative exploitability must be positive")
    relative_improvement = 1.0 - (
        warm_conservative_value / cold_conservative_value
    )
    runtime_ratio = warm["elapsed_seconds"] / cold["elapsed_seconds"]
    all_alias_counts = [
        cold["aliases"]["direct_conflicting_groups"],
        cold["aliases"]["conservative_conflicting_groups"],
        warm["aliases"]["direct_conflicting_groups"],
        warm["aliases"]["conservative_conflicting_groups"],
    ]
    gates = {
        "conservative_relative_improvement": {
            "actual": relative_improvement,
            "minimum": min_conservative_relative_improvement,
            "pass": relative_improvement
            >= min_conservative_relative_improvement,
        },
        "warm_direct_lower_than_cold": {
            "cold": float(cold["direct"]["exploitability"]),
            "warm": float(warm["direct"]["exploitability"]),
            "pass": float(warm["direct"]["exploitability"])
            < float(cold["direct"]["exploitability"]),
        },
        "warm_average_draw": {
            "actual": float(warm["average"]["outcomes"]["draw"]),
            "maximum_exclusive": max_warm_average_draw,
            "pass": float(warm["average"]["outcomes"]["draw"])
            < max_warm_average_draw,
        },
        "runtime_ratio": {
            "actual": runtime_ratio,
            "maximum": max_runtime_ratio,
            "pass": runtime_ratio <= max_runtime_ratio,
        },
        "canonical_conflicting_aliases": {
            "counts": all_alias_counts,
            "pass": all(value == 0 for value in all_alias_counts),
        },
    }
    return {
        "format": "reduced-warm-start-paired-summary-v1",
        "contract": {
            "iterations": expected_iterations,
            "advantage_steps_per_player_iteration": expected_advantage_steps,
            "direct_fraction": expected_direct_fraction,
            "min_conservative_relative_improvement": (
                min_conservative_relative_improvement
            ),
            "max_warm_average_draw": max_warm_average_draw,
            "max_runtime_ratio": max_runtime_ratio,
        },
        "cold": cold,
        "warm": warm,
        "gates": gates,
        "pass": all(gate["pass"] for gate in gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize a paired reduced Neural CFR warm-start study"
    )
    for name in (
        "cold-report",
        "warm-report",
        "cold-direct",
        "warm-direct",
        "cold-conservative",
        "warm-conservative",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-iterations", type=int, default=50)
    parser.add_argument("--expected-advantage-steps", type=int, default=100)
    parser.add_argument("--expected-direct-fraction", type=float, default=0.7)
    parser.add_argument(
        "--min-conservative-relative-improvement", type=float, default=0.2
    )
    parser.add_argument("--max-warm-average-draw", type=float, default=0.3)
    parser.add_argument("--max-runtime-ratio", type=float, default=1.1)
    args = parser.parse_args()
    summary = build_summary(
        _read_json(Path(args.cold_report)),
        _read_json(Path(args.warm_report)),
        _read_json(Path(args.cold_direct)),
        _read_json(Path(args.warm_direct)),
        _read_json(Path(args.cold_conservative)),
        _read_json(Path(args.warm_conservative)),
        expected_iterations=args.expected_iterations,
        expected_advantage_steps=args.expected_advantage_steps,
        expected_direct_fraction=args.expected_direct_fraction,
        min_conservative_relative_improvement=(
            args.min_conservative_relative_improvement
        ),
        max_warm_average_draw=args.max_warm_average_draw,
        max_runtime_ratio=args.max_runtime_ratio,
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
