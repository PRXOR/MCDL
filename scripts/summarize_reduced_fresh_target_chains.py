"""Validate fresh target-generation chains end to end."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, ".")

from scripts.summarize_reduced_policy_refits import evaluate_refit_report


GENERATOR_CONTRACT = {
    "traversals_per_player": 256,
    "chance_sampling": "stratified",
    "advantage_steps_per_player_iteration": 250,
    "policy_steps": 1500,
    "batch_size": 256,
    "averaging_delay": 25,
    "regret_target_normalization": "per_player_rms",
    "nonpositive_fallback": "argmax",
    "deterministic": True,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_generator(
    report: dict, expected_seed: int, expected_iterations: int = 100
) -> dict:
    mismatches = {
        key: (report.get(key), expected)
        for key, expected in GENERATOR_CONTRACT.items()
        if report.get(key) != expected
    }
    if report.get("seed") != expected_seed:
        mismatches["seed"] = (report.get("seed"), expected_seed)
    if report.get("iterations") != expected_iterations:
        mismatches["iterations"] = (report.get("iterations"), expected_iterations)
    tree = report.get("tree", {})
    for key, expected in (("chance_outcomes", 144), ("infosets", 59268)):
        if tree.get(key) != expected:
            mismatches[f"tree.{key}"] = (tree.get(key), expected)
    history = report.get("cfr_history", [])
    if not history or history[-1].get("iteration") != expected_iterations:
        mismatches["final_iteration"] = (
            history[-1].get("iteration") if history else None,
            expected_iterations,
        )
    if mismatches:
        raise ValueError(f"generator contract mismatch: {mismatches}")
    memory = report["final"]["memory_average"]
    gates = {
        "memory_average_exploitability": float(memory["exploitability"]) <= 0.01,
        "memory_average_draw": float(memory["outcomes"]["draw"]) < 0.30,
    }
    return {
        "seed": expected_seed,
        "gates": gates,
        "metrics": {
            "memory_average_exploitability": float(memory["exploitability"]),
            "memory_average_draw": float(memory["outcomes"]["draw"]),
        },
    }


def _validate_refit_source(
    report: dict,
    *,
    target_hash: str,
    source_hash: str,
    expected_seed: int,
    expected_steps: int,
    expected_learning_rate: float,
    require_initialization: bool,
) -> dict:
    result = evaluate_refit_report(
        report,
        expected_steps=expected_steps,
        expected_learning_rate=expected_learning_rate,
        expected_channels=128,
        require_initialization=require_initialization,
    )
    mismatches = {}
    if result["seed"] != expected_seed:
        mismatches["seed"] = (result["seed"], expected_seed)
    if result["memory_targets_sha256"] != target_hash:
        mismatches["memory_targets_sha256"] = (
            result["memory_targets_sha256"],
            target_hash,
        )
    if result["source_report_sha256"] != source_hash:
        mismatches["source_report_sha256"] = (
            result["source_report_sha256"],
            source_hash,
        )
    if mismatches:
        raise ValueError(f"policy refit source mismatch: {mismatches}")
    return result


def _effective_generator_gates(
    gates: dict[str, bool], *, require_memory_average: bool
) -> tuple[dict[str, bool], dict[str, bool]]:
    effective = dict(gates)
    diagnostics = {}
    if not require_memory_average:
        diagnostics["memory_average_exploitability"] = effective.pop(
            "memory_average_exploitability"
        )
    return effective, diagnostics


def _effective_direct_gates(
    gates: dict[str, bool], *, require_direct_exploitability: bool
) -> tuple[dict[str, bool], dict[str, bool]]:
    effective = dict(gates)
    diagnostics = {}
    if not require_direct_exploitability:
        diagnostics["direct_exploitability"] = effective.pop(
            "direct_exploitability"
        )
    return effective, diagnostics


def evaluate_chain(
    *,
    generator_path: Path,
    direct_path: Path,
    conservative_path: Path,
    stage1_path: Path,
    deployment_path: Path,
    generator_seed: int,
    stage1_seed: int,
    deployment_seed: int,
    require_memory_average: bool = True,
    require_direct_exploitability: bool = True,
    expected_generator_iterations: int = 100,
    expected_direct_fraction: float = 0.5,
    max_conservative_exploitability: float = 0.01,
    max_deployment_exploitability: float = 0.01,
) -> dict:
    generator = _load(generator_path)
    direct = _load(direct_path)
    conservative = _load(conservative_path)
    stage1 = _load(stage1_path)
    deployment = _load(deployment_path)
    generator_hash = _sha256(generator_path)
    direct_hash = _sha256(direct_path)
    conservative_hash = _sha256(conservative_path)

    generator_result = _validate_generator(
        generator,
        generator_seed,
        expected_iterations=expected_generator_iterations,
    )
    if direct.get("source_report_sha256") != generator_hash:
        raise ValueError("direct audit does not reference the chain generator report")
    direct_exploitability = float(direct["direct_strategy"]["exploitability"])
    direct_aliases = direct["weight_schemes"]["equal_mixture"]["aliases"]
    direct_gates = {
        "direct_exploitability": direct_exploitability <= 0.005,
        "conflicting_aliases": int(direct_aliases["conflicting_groups"]) == 0,
    }

    if conservative.get("average_report_sha256") != generator_hash:
        raise ValueError("conservative audit does not reference the generator report")
    if conservative.get("direct_report_sha256") != direct_hash:
        raise ValueError("conservative audit does not reference the direct audit")
    if conservative.get("direct_fraction") != expected_direct_fraction:
        raise ValueError("conservative direct fraction changed")
    conservative_profile = conservative["profiles"]["conservative"]
    conservative_gates = {
        "target_exploitability": (
            float(conservative_profile["exploitability"])
            <= max_conservative_exploitability
        ),
        "target_draw": float(conservative_profile["outcomes"]["draw"]) < 0.30,
        "conflicting_aliases": (
            int(conservative["aliases"]["conflicting_groups"]) == 0
        ),
    }
    target_hash = conservative["target_artifact_sha256"]
    stage1_result = _validate_refit_source(
        stage1,
        target_hash=target_hash,
        source_hash=conservative_hash,
        expected_seed=stage1_seed,
        expected_steps=3000,
        expected_learning_rate=3.0e-4,
        require_initialization=False,
    )
    if stage1_result["initialized_from"] is not None:
        raise ValueError("fresh stage-1 policy unexpectedly has an initialization")
    deployment_result = _validate_refit_source(
        deployment,
        target_hash=target_hash,
        source_hash=conservative_hash,
        expected_seed=deployment_seed,
        expected_steps=1500,
        expected_learning_rate=1.0e-4,
        require_initialization=True,
    )
    if (
        deployment_result["initialized_from"]["checkpoint_sha256"]
        != stage1_result["checkpoint_sha256"]
    ):
        raise ValueError("deployment does not initialize from its paired stage 1")

    deployment_result["gates"]["deployed_exploitability"] = (
        deployment_result["metrics"]["deployed_exploitability"]
        <= max_deployment_exploitability
    )

    generator_gates, generator_diagnostics = _effective_generator_gates(
        generator_result["gates"],
        require_memory_average=require_memory_average,
    )
    direct_gates, direct_diagnostics = _effective_direct_gates(
        direct_gates,
        require_direct_exploitability=require_direct_exploitability,
    )
    all_gates = {
        **{f"generator.{k}": v for k, v in generator_gates.items()},
        **{f"direct.{k}": v for k, v in direct_gates.items()},
        **{f"conservative.{k}": v for k, v in conservative_gates.items()},
        **{
            f"deployment.{k}": v
            for k, v in deployment_result["gates"].items()
        },
    }
    return {
        "generator_seed": generator_seed,
        "stage1_seed": stage1_seed,
        "deployment_seed": deployment_seed,
        "pass": all(all_gates.values()),
        "gates": all_gates,
        "diagnostics": {
            **{
                f"generator.{key}": value
                for key, value in generator_diagnostics.items()
            },
            **{
                f"direct.{key}": value
                for key, value in direct_diagnostics.items()
            },
        },
        "metrics": {
            **generator_result["metrics"],
            "direct_exploitability": direct_exploitability,
            "conservative_target_exploitability": float(
                conservative_profile["exploitability"]
            ),
            "conservative_target_draw": float(
                conservative_profile["outcomes"]["draw"]
            ),
            **{
                f"deployment_{key}": value
                for key, value in deployment_result["metrics"].items()
            },
        },
        "sources": {
            "generator": str(generator_path.resolve()),
            "direct": str(direct_path.resolve()),
            "conservative": str(conservative_path.resolve()),
            "stage1": str(stage1_path.resolve()),
            "deployment": str(deployment_path.resolve()),
        },
        "hashes": {
            "generator_report": generator_hash,
            "direct_report": direct_hash,
            "conservative_report": conservative_hash,
            "target_artifact": target_hash,
            "stage1_checkpoint": stage1_result["checkpoint_sha256"],
            "deployment_checkpoint": deployment_result["checkpoint_sha256"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize fresh-target chains")
    for name in ("generators", "directs", "conservatives", "stage1", "deployments"):
        parser.add_argument(f"--{name}", nargs="+", required=True)
    parser.add_argument("--generator-seeds", default="7920,7930,7940")
    parser.add_argument("--stage1-seeds", default="7921,7931,7941")
    parser.add_argument("--deployment-seeds", default="7922,7932,7942")
    parser.add_argument("--memory-average-diagnostic-only", action="store_true")
    parser.add_argument("--direct-exploitability-diagnostic-only", action="store_true")
    parser.add_argument("--expected-generator-iterations", type=int, default=100)
    parser.add_argument("--expected-direct-fraction", type=float, default=0.5)
    parser.add_argument("--max-conservative-exploitability", type=float, default=0.01)
    parser.add_argument("--max-deployment-exploitability", type=float, default=0.01)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    groups = [
        args.generators,
        args.directs,
        args.conservatives,
        args.stage1,
        args.deployments,
    ]
    if any(len(group) != 3 for group in groups):
        raise ValueError("fresh-target study requires exactly three complete chains")
    seed_groups = [
        [int(value) for value in raw.split(",")]
        for raw in (
            args.generator_seeds,
            args.stage1_seeds,
            args.deployment_seeds,
        )
    ]
    if any(len(values) != 3 for values in seed_groups):
        raise ValueError("fresh-target study requires three seeds per stage")

    results = []
    for index in range(3):
        results.append(
            evaluate_chain(
                generator_path=Path(args.generators[index]),
                direct_path=Path(args.directs[index]),
                conservative_path=Path(args.conservatives[index]),
                stage1_path=Path(args.stage1[index]),
                deployment_path=Path(args.deployments[index]),
                generator_seed=seed_groups[0][index],
                stage1_seed=seed_groups[1][index],
                deployment_seed=seed_groups[2][index],
                require_memory_average=not args.memory_average_diagnostic_only,
                require_direct_exploitability=(
                    not args.direct_exploitability_diagnostic_only
                ),
                expected_generator_iterations=args.expected_generator_iterations,
                expected_direct_fraction=args.expected_direct_fraction,
                max_conservative_exploitability=(
                    args.max_conservative_exploitability
                ),
                max_deployment_exploitability=args.max_deployment_exploitability,
            )
        )
    summary = {
        "format": "reduced-fresh-target-chain-summary-v1",
        "family_pass": all(result["pass"] for result in results),
        "passed_chains": sum(bool(result["pass"]) for result in results),
        "required_chains": 3,
        "memory_average_diagnostic_only": args.memory_average_diagnostic_only,
        "direct_exploitability_diagnostic_only": (
            args.direct_exploitability_diagnostic_only
        ),
        "expected_generator_iterations": args.expected_generator_iterations,
        "expected_direct_fraction": args.expected_direct_fraction,
        "max_conservative_exploitability": args.max_conservative_exploitability,
        "max_deployment_exploitability": args.max_deployment_exploitability,
        "results": results,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
