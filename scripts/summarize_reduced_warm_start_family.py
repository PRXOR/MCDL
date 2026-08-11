"""Summarize fresh warm-started reduced Neural CFR target chains."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _three(values: list, name: str) -> list:
    if len(values) != 3:
        raise ValueError(f"{name} requires exactly three values")
    return values


def _seeds(raw: str) -> list[int]:
    return _three([int(value) for value in raw.split(",")], "seeds")


def build_summary(
    reports: list[dict],
    directs: list[dict],
    conservatives: list[dict],
    seeds: list[int],
    *,
    expected_iterations: int = 50,
    expected_traversals: int = 256,
    expected_advantage_steps: int = 100,
    expected_eval_every: int = 50,
    expected_direct_fraction: float = 0.7,
    max_target_exploitability: float = 0.0075,
    max_draw: float = 0.3,
) -> dict:
    _three(reports, "reports")
    _three(directs, "directs")
    _three(conservatives, "conservatives")
    _three(seeds, "seeds")
    if len(set(seeds)) != 3:
        raise ValueError("family seeds must be unique")
    chains = []
    for index, seed in enumerate(seeds):
        report = reports[index]
        direct = directs[index]
        conservative = conservatives[index]
        if int(report["seed"]) != seed:
            raise ValueError(f"chain {index} has an unexpected seed")
        if report.get("advantage_warm_start") is not True:
            raise ValueError(f"chain {index} is not warm-started")
        if int(report["iterations"]) != expected_iterations:
            raise ValueError(f"chain {index} has an unexpected iteration count")
        if int(report["traversals_per_player"]) != expected_traversals:
            raise ValueError(f"chain {index} has an unexpected traversal count")
        if (
            int(report["advantage_steps_per_player_iteration"])
            != expected_advantage_steps
        ):
            raise ValueError(f"chain {index} has an unexpected fit-step budget")
        if int(report["eval_every"]) != expected_eval_every:
            raise ValueError(f"chain {index} has an unexpected eval interval")
        if float(conservative["direct_fraction"]) != expected_direct_fraction:
            raise ValueError(f"chain {index} has an unexpected direct fraction")
        average = conservative["profiles"]["average"]
        direct_profile = conservative["profiles"]["direct"]
        target = conservative["profiles"]["conservative"]
        direct_conflicts = int(
            direct["weight_schemes"]["strategy_visit"]["aliases"][
                "conflicting_groups"
            ]
        )
        target_conflicts = int(conservative["aliases"]["conflicting_groups"])
        gates = {
            "target_exploitability": {
                "actual": float(target["exploitability"]),
                "maximum": max_target_exploitability,
                "pass": float(target["exploitability"])
                <= max_target_exploitability,
            },
            "average_draw": {
                "actual": float(average["outcomes"]["draw"]),
                "maximum_exclusive": max_draw,
                "pass": float(average["outcomes"]["draw"]) < max_draw,
            },
            "target_draw": {
                "actual": float(target["outcomes"]["draw"]),
                "maximum_exclusive": max_draw,
                "pass": float(target["outcomes"]["draw"]) < max_draw,
            },
            "canonical_conflicting_aliases": {
                "direct": direct_conflicts,
                "target": target_conflicts,
                "pass": direct_conflicts == 0 and target_conflicts == 0,
            },
        }
        final_history = report["cfr_history"][-1]
        chains.append(
            {
                "seed": seed,
                "elapsed_seconds": float(report["elapsed_seconds"]),
                "average": average,
                "direct": direct_profile,
                "target": target,
                "fit": final_history["advantage_fit"],
                "coverage": {
                    "advantage": final_history["advantage_coverage"],
                    "strategy": final_history["strategy_coverage"],
                },
                "gates": gates,
                "pass": all(gate["pass"] for gate in gates.values()),
            }
        )
    return {
        "format": "reduced-warm-start-family-summary-v1",
        "contract": {
            "seeds": seeds,
            "iterations": expected_iterations,
            "traversals_per_player": expected_traversals,
            "advantage_steps_per_player_iteration": expected_advantage_steps,
            "eval_every": expected_eval_every,
            "direct_fraction": expected_direct_fraction,
            "max_target_exploitability": max_target_exploitability,
            "max_draw": max_draw,
            "required_passes": 3,
        },
        "chains": chains,
        "passed_chains": sum(chain["pass"] for chain in chains),
        "family_pass": all(chain["pass"] for chain in chains),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize three fresh reduced warm-start target chains"
    )
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--directs", nargs="+", required=True)
    parser.add_argument("--conservatives", nargs="+", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-iterations", type=int, default=50)
    parser.add_argument("--expected-traversals", type=int, default=256)
    parser.add_argument("--expected-advantage-steps", type=int, default=100)
    parser.add_argument("--expected-eval-every", type=int, default=50)
    parser.add_argument("--expected-direct-fraction", type=float, default=0.7)
    parser.add_argument("--max-target-exploitability", type=float, default=0.0075)
    parser.add_argument("--max-draw", type=float, default=0.3)
    args = parser.parse_args()
    summary = build_summary(
        [_read_json(Path(value)) for value in args.reports],
        [_read_json(Path(value)) for value in args.directs],
        [_read_json(Path(value)) for value in args.conservatives],
        _seeds(args.seeds),
        expected_iterations=args.expected_iterations,
        expected_traversals=args.expected_traversals,
        expected_advantage_steps=args.expected_advantage_steps,
        expected_eval_every=args.expected_eval_every,
        expected_direct_fraction=args.expected_direct_fraction,
        max_target_exploitability=args.max_target_exploitability,
        max_draw=args.max_draw,
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
