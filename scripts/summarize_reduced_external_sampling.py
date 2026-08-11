"""Apply preregistered convergence gates to external-sampling audit reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


BUDGETS = (1_000, 10_000, 50_000)


def _checkpoint_map(report: dict) -> dict[tuple[int, int], dict]:
    checkpoints = {
        (int(item["player"]), int(item["samples"])): item
        for item in report["checkpoints"]
    }
    expected = {(player, budget) for player in (0, 1) for budget in BUDGETS}
    if set(checkpoints) != expected:
        raise ValueError("audit report does not contain the fixed H-ES-01 checkpoints")
    return checkpoints


def evaluate_report(report: dict, *, protocol: str = "hes01") -> dict:
    if protocol not in ("hes01", "hes02"):
        raise ValueError("unknown external-sampling audit protocol")
    checkpoints = _checkpoint_map(report)
    gates = {}
    metrics = {}
    for player in (0, 1):
        rows = [checkpoints[player, budget] for budget in BUDGETS]
        rmse = [float(row["regret"]["rmse"]) for row in rows]
        final = rows[-1]
        metrics[str(player)] = {
            "coverage": [float(row["coverage"]) for row in rows],
            "rmse": rmse,
            "rmse_10k_over_1k": rmse[1] / rmse[0],
            "rmse_50k_over_10k": rmse[2] / rmse[1],
            "final_max_abs_error": float(final["regret"]["max_abs_error"]),
            "final_max_abs_z": float(final["regret"]["max_abs_z"]),
            "profile_sigma": [
                float(row["profile_utility"]["absolute_error"])
                / float(row["profile_utility"]["standard_error"])
                for row in rows
            ],
        }
        if protocol == "hes01":
            gates[f"player{player}_coverage_10k_50k"] = all(
                float(row["coverage"]) == 1.0 for row in rows[1:]
            )
        else:
            gates[f"player{player}_coverage_10k"] = (
                float(rows[1]["coverage"]) >= 0.995
            )
            gates[f"player{player}_coverage_50k"] = (
                float(rows[2]["coverage"]) == 1.0
            )
        gates[f"player{player}_rmse_10k_decay"] = rmse[1] <= 0.5 * rmse[0]
        gates[f"player{player}_rmse_50k_decay"] = rmse[2] <= 0.65 * rmse[1]
        gates[f"player{player}_final_max_z"] = (
            float(final["regret"]["max_abs_z"]) <= 5.0
        )
        gates[f"player{player}_profile_utility"] = all(
            float(row["profile_utility"]["absolute_error"])
            <= 3.0 * float(row["profile_utility"]["standard_error"])
            for row in rows
        )
    gates["player0_final_error"] = (
        metrics["0"]["rmse"][-1] <= 0.00075
        and metrics["0"]["final_max_abs_error"] <= 0.006
    )
    gates["player1_final_error"] = (
        metrics["1"]["rmse"][-1] <= 0.00025
        and metrics["1"]["final_max_abs_error"] <= 0.002
    )
    return {
        "seed": int(report["seed"]),
        "pass": all(gates.values()),
        "gates": gates,
        "metrics": metrics,
        "source": report.get("output_path"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize H-ES-01 audit reports")
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--expected-seeds", default="6150,6160,6170")
    parser.add_argument("--protocol", choices=("hes01", "hes02"), default="hes01")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    expected_seeds = sorted(int(value) for value in args.expected_seeds.split(","))
    results = []
    for value in args.reports:
        path = Path(value)
        report = json.loads(path.read_text(encoding="utf-8"))
        result = evaluate_report(report, protocol=args.protocol)
        result["source"] = str(path.resolve())
        results.append(result)
    results.sort(key=lambda item: item["seed"])
    actual_seeds = [item["seed"] for item in results]
    if actual_seeds != expected_seeds:
        raise ValueError(
            f"sealed seed mismatch: expected {expected_seeds}, got {actual_seeds}"
        )
    summary = {
        "format": f"reduced-external-sampling-{args.protocol}-summary-v1",
        "protocol": args.protocol,
        "expected_seeds": expected_seeds,
        "family_pass": all(item["pass"] for item in results),
        "passed_seeds": sum(bool(item["pass"]) for item in results),
        "required_seeds": len(expected_seeds),
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
