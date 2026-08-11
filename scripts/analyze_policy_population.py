"""Build an empirical policy game from alternating checkpoint cross-play."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, ".")

from junqi.train.policy_population import (
    bootstrap_symmetric_zero_sum_population,
    solve_symmetric_zero_sum_population,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a frozen policy population")
    parser.add_argument("--crossplay-reports", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--support-threshold", type=float, default=0.01)
    args = parser.parse_args()

    reports = [
        json.loads(Path(path).read_text(encoding="utf-8"))
        for path in args.crossplay_reports
    ]
    if any(report.get("format") != "rnad-checkpoint-crossplay-v1" for report in reports):
        raise ValueError("all population inputs must be checkpoint cross-play reports")
    identities: dict[str, str] = {}
    for report in reports:
        for side in ("a", "b"):
            name = str(report[f"name_{side}"])
            checkpoint = str(Path(report[f"checkpoint_{side}"]).resolve())
            previous = identities.setdefault(name, checkpoint)
            if previous != checkpoint:
                raise ValueError(f"population name maps to multiple checkpoints: {name}")
    names = sorted(identities)
    index = {name: position for position, name in enumerate(names)}
    pair_outcomes: dict[tuple[int, int], np.ndarray] = {}
    for report in reports:
        left = index[str(report["name_a"])]
        right = index[str(report["name_b"])]
        if left == right:
            continue
        aggregate = report["aggregate"]
        games = int(aggregate["games"])
        if games < 100 or int(aggregate.get("illegal_action_fallbacks", -1)) != 0:
            raise ValueError("population reports require >=100 legal games")
        a_wins = int(aggregate["a_wins"])
        b_wins = int(aggregate["b_wins"])
        draws = int(aggregate["draws"])
        if a_wins + b_wins + draws != games:
            raise ValueError("population report outcome counts do not sum to games")
        key = (min(left, right), max(left, right))
        oriented = np.asarray(
            [a_wins, draws, b_wins]
            if left < right
            else [b_wins, draws, a_wins],
            dtype=np.int64,
        )
        pair_outcomes.setdefault(key, np.zeros(3, dtype=np.int64))[:] += oriented
    expected_pairs = len(names) * (len(names) - 1) // 2
    if len(pair_outcomes) != expected_pairs:
        raise ValueError("population cross-play matrix is incomplete")
    matrix = np.zeros((len(names), len(names)), dtype=np.float64)
    pair_games = np.zeros((len(names), len(names)), dtype=np.int64)
    outcome_counts = np.zeros((len(names), len(names), 3), dtype=np.int64)
    for (left, right), outcomes in pair_outcomes.items():
        games = int(outcomes.sum())
        payoff = float(outcomes[0] - outcomes[2]) / games
        matrix[left, right] = payoff
        matrix[right, left] = -payoff
        pair_games[left, right] = pair_games[right, left] = games
        outcome_counts[left, right] = outcomes
        outcome_counts[right, left] = outcomes[[2, 1, 0]]
    solved = solve_symmetric_zero_sum_population(matrix)
    mixture = np.asarray(solved["mixture"])
    responses = np.asarray(solved["row_best_response_values"])
    bootstrap = bootstrap_symmetric_zero_sum_population(
        outcome_counts,
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
        support_threshold=args.support_threshold,
    )
    weight_mean = np.asarray(bootstrap["mixture_weight_mean"])
    weight_median = np.asarray(bootstrap["mixture_weight_median"])
    weight_low = np.asarray(bootstrap["mixture_weight_ci95_low"])
    weight_high = np.asarray(bootstrap["mixture_weight_ci95_high"])
    support_probability = np.asarray(bootstrap["support_probability"])
    pure_worst_median = np.asarray(bootstrap["pure_policy_worst_payoff_median"])
    pure_worst_low = np.asarray(bootstrap["pure_policy_worst_payoff_ci95_low"])
    pure_worst_high = np.asarray(bootstrap["pure_policy_worst_payoff_ci95_high"])
    report = {
        "format": "empirical-zero-sum-policy-population-v1",
        "policies": [
            {
                "name": name,
                "checkpoint": identities[name],
                "mixture_weight": float(mixture[index[name]]),
                "response_value_against_mixture": float(responses[index[name]]),
            }
            for name in names
        ],
        "payoff_order": names,
        "payoff_matrix": matrix.tolist(),
        "pair_games": pair_games.tolist(),
        "mixture_value": float(solved["value"]),
        "in_population_nash_gap": float(solved["nash_gap"]),
        "maximum_response_gain": float(solved["maximum_response_gain"]),
        "uncertainty": {
            "method": "pairwise-multinomial-parametric-bootstrap",
            "samples": int(bootstrap["samples"]),
            "seed": int(bootstrap["seed"]),
            "support_threshold": float(bootstrap["support_threshold"]),
            "pair_payoff_ci95_low": np.asarray(
                bootstrap["pair_payoff_ci95_low"]
            ).tolist(),
            "pair_payoff_ci95_high": np.asarray(
                bootstrap["pair_payoff_ci95_high"]
            ).tolist(),
            "point_mixture_worst_payoff": {
                "median": float(bootstrap["point_mixture_worst_payoff_median"]),
                "ci95_low": float(
                    bootstrap["point_mixture_worst_payoff_ci95_low"]
                ),
                "ci95_high": float(
                    bootstrap["point_mixture_worst_payoff_ci95_high"]
                ),
            },
            "policies": [
                {
                    "name": name,
                    "mixture_weight_mean": float(weight_mean[index[name]]),
                    "mixture_weight_median": float(weight_median[index[name]]),
                    "mixture_weight_ci95_low": float(weight_low[index[name]]),
                    "mixture_weight_ci95_high": float(weight_high[index[name]]),
                    "support_probability": float(
                        support_probability[index[name]]
                    ),
                    "pure_policy_worst_payoff_median": float(
                        pure_worst_median[index[name]]
                    ),
                    "pure_policy_worst_payoff_ci95_low": float(
                        pure_worst_low[index[name]]
                    ),
                    "pure_policy_worst_payoff_ci95_high": float(
                        pure_worst_high[index[name]]
                    ),
                }
                for name in names
            ],
            "caveat": (
                "Resamples finite games within each tested pair; it does not "
                "capture training-seed or unseen-opponent uncertainty."
            ),
        },
        "interpretation": (
            "This is exploitability inside the tested frozen population, not a human-level claim."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
