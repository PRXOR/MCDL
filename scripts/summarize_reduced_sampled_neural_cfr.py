"""Apply the preregistered H-SCF-01 gates to sampled Neural CFR reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


EXPECTED_CONTRACT = {
    "iterations": 100,
    "traversals_per_player": 256,
    "advantage_steps_per_player_iteration": 250,
    "policy_steps": 1500,
    "batch_size": 256,
    "averaging_delay": 25,
    "regret_target_normalization": "per_player_rms",
    "nonpositive_fallback": "argmax",
}
EXPECTED_NETWORK = {
    "channels": 32,
    "blocks_per_level": 1,
    "policy_embedding": 16,
}


def _validate_contract(
    report: dict,
    *,
    expected_tree: dict[str, int] | None = None,
    expected_chance_sampling: str | None = None,
    require_deterministic: bool = False,
    experiment: str = "H-SCF-01",
) -> None:
    mismatches = {
        key: (report.get(key), expected)
        for key, expected in EXPECTED_CONTRACT.items()
        if report.get(key) != expected
    }
    network = report.get("network_kwargs", {})
    mismatches.update(
        {
            f"network_kwargs.{key}": (network.get(key), expected)
            for key, expected in EXPECTED_NETWORK.items()
            if network.get(key) != expected
        }
    )
    history = report.get("cfr_history", [])
    if not history or history[-1].get("iteration") != 100:
        mismatches["final_cfr_iteration"] = (
            history[-1].get("iteration") if history else None,
            100,
        )
    policy_step = report.get("final", {}).get("policy_fit", {}).get("step")
    if policy_step != 1500:
        mismatches["final_policy_step"] = (policy_step, 1500)
    tree = report.get("tree", {})
    for key, expected in (expected_tree or {}).items():
        if tree.get(key) != expected:
            mismatches[f"tree.{key}"] = (tree.get(key), expected)
    if (
        expected_chance_sampling is not None
        and report.get("chance_sampling") != expected_chance_sampling
    ):
        mismatches["chance_sampling"] = (
            report.get("chance_sampling"),
            expected_chance_sampling,
        )
    if require_deterministic and report.get("deterministic") is not True:
        mismatches["deterministic"] = (report.get("deterministic"), True)
    if mismatches:
        raise ValueError(f"{experiment} contract mismatch: {mismatches}")


def evaluate_report(
    report: dict,
    *,
    expected_tree: dict[str, int] | None = None,
    expected_chance_sampling: str | None = None,
    require_deterministic: bool = False,
    experiment: str = "H-SCF-01",
) -> dict:
    _validate_contract(
        report,
        expected_tree=expected_tree,
        expected_chance_sampling=expected_chance_sampling,
        require_deterministic=require_deterministic,
        experiment=experiment,
    )
    final = report["final"]
    last_cfr = report["cfr_history"][-1]
    memory = float(final["memory_average"]["exploitability"])
    deployed = float(final["deployed_policy"]["exploitability"])
    current = float(final["network_current"]["exploitability"])
    draw = float(final["deployed_policy"]["outcomes"]["draw"])
    weighted_kl = float(final["policy_fit"]["weighted_policy_kl"])
    sampled_tabular = float(
        last_cfr["sampled_memory_regret_matching"]["exploitability"]
    )
    deployment_delta = abs(deployed - memory)
    gates = {
        "memory_exploitability": memory <= 0.01,
        "deployed_exploitability": deployed <= 0.01,
        "deployed_draw": draw < 0.30,
        "weighted_policy_kl": weighted_kl <= 0.01,
        "sampled_memory_regret_matching": sampled_tabular <= 0.005,
        "deployment_delta": deployment_delta <= 0.005,
    }
    return {
        "seed": int(report["seed"]),
        "pass": all(gates.values()),
        "gates": gates,
        "metrics": {
            "memory_exploitability": memory,
            "deployed_exploitability": deployed,
            "final_current_exploitability_diagnostic": current,
            "deployed_draw": draw,
            "weighted_policy_kl": weighted_kl,
            "sampled_memory_regret_matching_exploitability": sampled_tabular,
            "absolute_deployment_delta": deployment_delta,
            "elapsed_seconds": float(report["elapsed_seconds"]),
            "advantage_samples": int(report["memory"]["advantage_samples"]),
            "strategy_samples": int(report["memory"]["strategy_samples"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize H-SCF-01 reports")
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--expected-seeds", default="6240,6250,6260")
    parser.add_argument("--experiment", default="hscf01")
    parser.add_argument("--expected-chance-outcomes", type=int)
    parser.add_argument("--expected-infosets", type=int)
    parser.add_argument(
        "--expected-chance-sampling", choices=("random", "stratified")
    )
    parser.add_argument("--require-deterministic", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    expected_seeds = sorted(int(value) for value in args.expected_seeds.split(","))
    experiment = args.experiment.upper()
    expected_tree = {
        name: value
        for name, value in {
            "chance_outcomes": args.expected_chance_outcomes,
            "infosets": args.expected_infosets,
        }.items()
        if value is not None
    }
    results = []
    for value in args.reports:
        path = Path(value)
        result = evaluate_report(
            json.loads(path.read_text(encoding="utf-8")),
            expected_tree=expected_tree,
            expected_chance_sampling=args.expected_chance_sampling,
            require_deterministic=args.require_deterministic,
            experiment=experiment,
        )
        result["source"] = str(path.resolve())
        results.append(result)
    results.sort(key=lambda item: item["seed"])
    actual_seeds = [item["seed"] for item in results]
    if actual_seeds != expected_seeds:
        raise ValueError(
            f"sealed seed mismatch: expected {expected_seeds}, got {actual_seeds}"
        )
    summary = {
        "format": f"reduced-sampled-neural-cfr-{args.experiment.lower()}-summary-v1",
        "experiment": experiment,
        "expected_tree": expected_tree,
        "expected_chance_sampling": args.expected_chance_sampling,
        "require_deterministic": args.require_deterministic,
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
