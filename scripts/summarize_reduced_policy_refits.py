"""Validate and summarize a sealed family of reduced policy refits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate_refit_report(
    report: dict,
    *,
    expected_steps: int,
    expected_learning_rate: float,
    expected_channels: int,
    require_initialization: bool,
) -> dict:
    mismatches = {}
    expected = {
        "steps": expected_steps,
        "learning_rate": expected_learning_rate,
        "deterministic": True,
    }
    for key, value in expected.items():
        if report.get(key) != value:
            mismatches[key] = (report.get(key), value)
    channels = report.get("network_kwargs", {}).get("channels")
    if channels != expected_channels:
        mismatches["network_kwargs.channels"] = (channels, expected_channels)
    history = report.get("history", [])
    final_step = history[-1].get("step") if history else None
    if final_step != expected_steps:
        mismatches["final_step"] = (final_step, expected_steps)
    initialization = report.get("initialized_from")
    if require_initialization and not initialization:
        mismatches["initialized_from"] = (initialization, "required")
    elif initialization and not initialization.get("checkpoint_sha256"):
        mismatches["initialization_hash"] = (None, "required")
    if mismatches:
        raise ValueError(f"policy refit contract mismatch: {mismatches}")

    deployed = report["deployed_policy"]
    weighted_kl = float(history[-1]["weighted_policy_kl"])
    exploitability = float(deployed["exploitability"])
    draw = float(deployed["outcomes"]["draw"])
    delta = float(report["absolute_deployment_delta"])
    gates = {
        "weighted_policy_kl": weighted_kl <= 0.01,
        "deployed_exploitability": exploitability <= 0.01,
        "absolute_deployment_delta": delta <= 0.005,
        "deployed_draw": draw < 0.30,
    }
    return {
        "seed": int(report["seed"]),
        "pass": all(gates.values()),
        "gates": gates,
        "metrics": {
            "weighted_policy_kl": weighted_kl,
            "deployed_exploitability": exploitability,
            "absolute_deployment_delta": delta,
            "deployed_draw": draw,
            "target_exploitability": float(
                report["target_strategy"]["exploitability"]
            ),
            "elapsed_seconds": float(report["elapsed_seconds"]),
        },
        "checkpoint": report["checkpoint"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "initialized_from": initialization,
        "memory_targets_sha256": report["memory_targets_sha256"],
        "source_report_sha256": report["source_report_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize reduced policy refits")
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--expected-seeds", required=True)
    parser.add_argument("--expected-steps", type=int, required=True)
    parser.add_argument("--expected-learning-rate", type=float, required=True)
    parser.add_argument("--expected-channels", type=int, required=True)
    parser.add_argument("--require-initialization", action="store_true")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    expected_seeds = sorted(int(value) for value in args.expected_seeds.split(","))
    results = []
    for value in args.reports:
        path = Path(value)
        result = evaluate_refit_report(
            json.loads(path.read_text(encoding="utf-8")),
            expected_steps=args.expected_steps,
            expected_learning_rate=args.expected_learning_rate,
            expected_channels=args.expected_channels,
            require_initialization=args.require_initialization,
        )
        result["source"] = str(path.resolve())
        results.append(result)
    results.sort(key=lambda item: item["seed"])
    actual_seeds = [item["seed"] for item in results]
    if actual_seeds != expected_seeds:
        raise ValueError(
            f"sealed seed mismatch: expected {expected_seeds}, got {actual_seeds}"
        )
    target_hashes = {item["memory_targets_sha256"] for item in results}
    source_hashes = {item["source_report_sha256"] for item in results}
    if len(target_hashes) != 1 or len(source_hashes) != 1:
        raise ValueError("confirmation reports do not share one sealed target")

    summary = {
        "format": "reduced-policy-refit-summary-v1",
        "experiment": args.experiment.upper(),
        "expected_seeds": expected_seeds,
        "expected_steps": args.expected_steps,
        "expected_learning_rate": args.expected_learning_rate,
        "expected_channels": args.expected_channels,
        "require_initialization": args.require_initialization,
        "memory_targets_sha256": next(iter(target_hashes)),
        "source_report_sha256": next(iter(source_hashes)),
        "family_pass": all(item["pass"] for item in results),
        "passed_seeds": sum(bool(item["pass"]) for item in results),
        "required_seeds": len(expected_seeds),
        "results": results,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
