"""Classify a multi-seed frozen-policy attacker suite conservatively."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _resolved(value: str | Path) -> str:
    return str(Path(value).resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Qualify frozen-policy attackers")
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--attacker-run-dirs", nargs="+", required=True)
    parser.add_argument("--evaluation-files", nargs="+", required=True)
    parser.add_argument("--min-attackers", type=int, default=3)
    parser.add_argument("--min-successful-attackers", type=int, default=2)
    parser.add_argument("--min-attacker-score", type=float, default=0.55)
    parser.add_argument("--min-score-wilson95-low", type=float, default=0.50)
    parser.add_argument("--max-draw-rate", type=float, default=0.30)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.attacker_run_dirs) != len(args.evaluation_files):
        raise ValueError("attacker run and evaluation counts differ")
    if len(args.attacker_run_dirs) < args.min_attackers:
        raise ValueError("attacker suite has fewer than the required independent runs")
    if not 1 <= args.min_successful_attackers <= len(args.attacker_run_dirs):
        raise ValueError("successful attacker threshold is invalid")

    candidate = _resolved(args.candidate_checkpoint)
    records = []
    seeds = set()
    successful = 0
    for run_dir_value, evaluation_value in zip(
        args.attacker_run_dirs, args.evaluation_files, strict=True
    ):
        run_dir = Path(run_dir_value)
        run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        if run_config.get("format") != "rnad-v4-frozen-policy-attacker-ppo":
            raise ValueError(f"run is not a frozen-policy attacker: {run_dir}")
        if _resolved(run_config.get("opponent_checkpoint", "")) != candidate:
            raise ValueError(f"attacker targeted a different candidate: {run_dir}")
        seed = int(run_config["seed"])
        if seed in seeds:
            raise ValueError("attacker suite repeats a training seed")
        seeds.add(seed)
        metric_rows = [
            json.loads(line)
            for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        accepted_updates = sum(bool(row.get("accepted_update")) for row in metric_rows)
        finite_metrics = bool(metric_rows) and all(
            math.isfinite(float(value))
            for row in metric_rows
            for key, value in row.items()
            if key != "accepted_update" and isinstance(value, (int, float))
        )
        evaluation = json.loads(Path(evaluation_value).read_text(encoding="utf-8"))
        if evaluation.get("format") != "rnad-checkpoint-crossplay-v1":
            raise ValueError("attacker evaluation has the wrong format")
        if _resolved(evaluation.get("checkpoint_b", "")) != candidate:
            raise ValueError("attacker evaluation used a different candidate")
        expected_attacker = _resolved(run_dir / "latest.pt")
        if _resolved(evaluation.get("checkpoint_a", "")) != expected_attacker:
            raise ValueError("attacker evaluation did not use the run's latest checkpoint")
        if evaluation.get("mode_a") != run_config.get("policy_mode"):
            raise ValueError("attacker evaluation policy mode differs from training")
        if evaluation.get("mode_b") != run_config.get("opponent_policy_mode"):
            raise ValueError("candidate evaluation policy mode differs from training")
        aggregate = dict(evaluation["aggregate"])
        if int(aggregate.get("games", 0)) < 100:
            raise ValueError("each attacker evaluation requires at least 100 games")
        if int(aggregate.get("illegal_action_fallbacks", -1)) != 0:
            raise ValueError("attacker evaluation contains illegal-action fallbacks")
        score = float(aggregate["a_score"])
        draw_rate = float(aggregate["draw_rate"])
        lower = float(aggregate["score_wilson95_low"])
        is_successful = bool(
            accepted_updates > 0
            and finite_metrics
            and score >= args.min_attacker_score
            and lower >= args.min_score_wilson95_low
            and draw_rate < args.max_draw_rate
        )
        successful += int(is_successful)
        records.append(
            {
                "run_dir": str(run_dir.resolve()),
                "evaluation": _resolved(evaluation_value),
                "seed": seed,
                "accepted_updates": accepted_updates,
                "finite_training_metrics": finite_metrics,
                "score": score,
                "score_wilson95_low": lower,
                "draw_rate": draw_rate,
                "successful_exploit": is_successful,
            }
        )
    exploit_found = successful >= args.min_successful_attackers
    report = {
        "format": "frozen-policy-attacker-suite-v1",
        "status": "EXPLOIT_FOUND" if exploit_found else "ATTACKER_FAILED",
        "candidate_checkpoint": candidate,
        "attackers": records,
        "successful_attackers": successful,
        "required_successful_attackers": args.min_successful_attackers,
        "approximate_exploitability_lower_bound": max(
            [record["score_wilson95_low"] - 0.5 for record in records] + [0.0]
        ),
        "gates": {
            "min_attacker_score": args.min_attacker_score,
            "min_score_wilson95_low": args.min_score_wilson95_low,
            "max_draw_rate": args.max_draw_rate,
            "minimum_games_per_attacker": 100,
            "illegal_action_fallbacks": 0,
        },
        "interpretation": (
            "Repeated independently trained responses found a reproducible exploit."
            if exploit_found
            else "The attacker suite was inconclusive; this is not evidence of low exploitability."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
