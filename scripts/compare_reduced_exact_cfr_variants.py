"""Compare exact CFR+, DCFR+, and predictive DCFR+ on a reduced game."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import REDUCED_ACTION_MODES, ReducedJunqiTree


DCFR_ALPHA = 2.0
PDCFR_ALPHA = 2.3
AVERAGE_GAMMA = 2.0
MIN_DCFR_RELATIVE_IMPROVEMENT = 0.10
MAX_DRAW_RATE = 0.30


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _profile(tree: ReducedJunqiTree, strategy) -> dict[str, Any]:
    return {
        **tree.exploitability(strategy).as_dict(),
        "outcomes": tree.outcome_probabilities(strategy),
    }


def evaluate_gates(variants: dict[str, dict[str, Any]]) -> dict[str, Any]:
    baseline = float(variants["cfr_plus"]["final"]["exploitability"])
    dcfr = float(variants["dcfr_plus"]["final"]["exploitability"])
    pdcfr = float(variants["pdcfr_plus"]["final"]["exploitability"])
    dcfr_draw = float(variants["dcfr_plus"]["final"]["outcomes"]["draw"])
    pdcfr_draw = float(variants["pdcfr_plus"]["final"]["outcomes"]["draw"])
    relative_improvement = (baseline - dcfr) / baseline if baseline > 0.0 else 0.0

    gates = {
        "dcfr_relative_improvement": {
            "actual": relative_improvement,
            "minimum": MIN_DCFR_RELATIVE_IMPROVEMENT,
            "pass": relative_improvement >= MIN_DCFR_RELATIVE_IMPROVEMENT,
        },
        "dcfr_draw_rate": {
            "actual": dcfr_draw,
            "maximum_exclusive": MAX_DRAW_RATE,
            "pass": dcfr_draw < MAX_DRAW_RATE,
        },
        "pdcfr_no_worse_than_dcfr": {
            "pdcfr": pdcfr,
            "dcfr": dcfr,
            "pass": pdcfr <= dcfr,
        },
        "pdcfr_draw_rate": {
            "actual": pdcfr_draw,
            "maximum_exclusive": MAX_DRAW_RATE,
            "pass": pdcfr_draw < MAX_DRAW_RATE,
        },
    }
    dcfr_accepted = bool(
        gates["dcfr_relative_improvement"]["pass"]
        and gates["dcfr_draw_rate"]["pass"]
    )
    pdcfr_selected = bool(
        dcfr_accepted
        and gates["pdcfr_no_worse_than_dcfr"]["pass"]
        and gates["pdcfr_draw_rate"]["pass"]
    )
    return {
        "gates": gates,
        "dcfr_accepted": dcfr_accepted,
        "pdcfr_selected": pdcfr_selected,
        "selected_variant": (
            "pdcfr_plus" if pdcfr_selected else "dcfr_plus" if dcfr_accepted else None
        ),
    }


def _run_variant(tree: ReducedJunqiTree, name: str, solve) -> dict[str, Any]:
    started = time.perf_counter()
    result = solve()
    elapsed = time.perf_counter() - started
    final = _profile(tree, result.strategy)
    print(
        json.dumps(
            {
                "phase": "variant_final",
                "variant": name,
                "solve_seconds": elapsed,
                **final,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return {
        "checkpoints": result.checkpoints,
        "final": final,
        "solve_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exact CFR+/DCFR+/PDCFR+ comparison for reduced Junqi"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--action-mode", choices=REDUCED_ACTION_MODES, default=None)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--report-every", type=int, default=10)
    args = parser.parse_args()
    if args.iterations <= 0 or args.report_every <= 0:
        raise ValueError("iteration settings must be positive")

    config_path = Path(args.config).resolve()
    output_path = Path(args.out).resolve()
    source_path = Path("junqi/game/reduced_benchmark.py").resolve()
    script_path = Path(__file__).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)
    cfg = game_config_from_dict(raw_config["game"])
    action_mode = args.action_mode or raw_config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )

    started = time.perf_counter()
    tree_started = time.perf_counter()
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    tree_seconds = time.perf_counter() - tree_started
    print(
        json.dumps(
            {"phase": "tree", "tree_seconds": tree_seconds, **tree.stats()},
            sort_keys=True,
        ),
        flush=True,
    )

    variants = {
        "cfr_plus": _run_variant(
            tree,
            "cfr_plus",
            lambda: tree.solve_cfr_plus(
                args.iterations, report_every=args.report_every
            ),
        ),
        "dcfr_plus": _run_variant(
            tree,
            "dcfr_plus",
            lambda: tree.solve_dcfr_plus(
                args.iterations,
                alpha=DCFR_ALPHA,
                gamma=AVERAGE_GAMMA,
                report_every=args.report_every,
            ),
        ),
        "pdcfr_plus": _run_variant(
            tree,
            "pdcfr_plus",
            lambda: tree.solve_dcfr_plus(
                args.iterations,
                alpha=PDCFR_ALPHA,
                gamma=AVERAGE_GAMMA,
                predictive=True,
                report_every=args.report_every,
            ),
        ),
    }
    variants["dcfr_plus"]["parameters"] = {
        "alpha": DCFR_ALPHA,
        "gamma": AVERAGE_GAMMA,
        "predictive": False,
    }
    variants["pdcfr_plus"]["parameters"] = {
        "alpha": PDCFR_ALPHA,
        "gamma": AVERAGE_GAMMA,
        "predictive": True,
        "prediction": "previous_instantaneous_counterfactual_regret",
    }
    decision = evaluate_gates(variants)
    report = {
        "format": "reduced-exact-advanced-cfr-comparison-v1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "source": str(source_path),
        "source_sha256": _sha256(source_path),
        "script": str(script_path),
        "script_sha256": _sha256(script_path),
        "action_mode": action_mode,
        "iterations": args.iterations,
        "report_every": args.report_every,
        "tree": tree.stats(),
        "tree_seconds": tree_seconds,
        "variants": variants,
        "contract": {
            "minimum_dcfr_relative_improvement": MIN_DCFR_RELATIVE_IMPROVEMENT,
            "maximum_draw_rate_exclusive": MAX_DRAW_RATE,
            "pdcfr_must_not_exceed_dcfr_exploitability": True,
        },
        **decision,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "phase": "decision",
                "dcfr_accepted": report["dcfr_accepted"],
                "pdcfr_selected": report["pdcfr_selected"],
                "selected_variant": report["selected_variant"],
                "output": str(output_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
