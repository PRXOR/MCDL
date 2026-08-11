"""Empirical zero-sum population analysis for frozen policy checkpoints."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def solve_symmetric_zero_sum_population(
    payoff: np.ndarray,
    *,
    antisymmetry_tolerance: float = 1.0e-8,
) -> dict[str, np.ndarray | float]:
    """Solve the maximin mixture and its in-population Nash gap."""
    matrix = np.asarray(payoff, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) == 0:
        raise ValueError("population payoff must be a non-empty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("population payoff contains non-finite values")
    if not np.allclose(matrix + matrix.T, 0.0, atol=antisymmetry_tolerance):
        raise ValueError("population payoff must be antisymmetric")
    if not np.allclose(np.diag(matrix), 0.0, atol=antisymmetry_tolerance):
        raise ValueError("population payoff diagonal must be zero")
    policies = len(matrix)
    objective = np.zeros(policies + 1, dtype=np.float64)
    objective[-1] = -1.0
    inequality = np.concatenate(
        [-matrix.T, np.ones((policies, 1), dtype=np.float64)], axis=1
    )
    result = linprog(
        objective,
        A_ub=inequality,
        b_ub=np.zeros(policies, dtype=np.float64),
        A_eq=np.concatenate(
            [np.ones((1, policies), dtype=np.float64), np.zeros((1, 1))],
            axis=1,
        ),
        b_eq=np.ones(1, dtype=np.float64),
        bounds=[(0.0, 1.0)] * policies + [(None, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"population maximin solve failed: {result.message}")
    mixture = np.maximum(result.x[:policies], 0.0)
    mixture /= mixture.sum()
    row_best_responses = matrix @ mixture
    column_best_responses = mixture @ matrix
    nash_gap = float(row_best_responses.max() - column_best_responses.min())
    return {
        "mixture": mixture,
        "value": float(mixture @ matrix @ mixture),
        "row_best_response_values": row_best_responses,
        "nash_gap": nash_gap,
        "maximum_response_gain": float(row_best_responses.max()),
    }


def bootstrap_symmetric_zero_sum_population(
    outcome_counts: np.ndarray,
    *,
    samples: int = 2_000,
    seed: int = 0,
    support_threshold: float = 0.01,
) -> dict[str, np.ndarray | float | int]:
    """Estimate finite-match uncertainty for a symmetric policy population.

    ``outcome_counts[i, j]`` stores row-policy wins, draws, and losses against
    column policy ``j``. Opposite cells must contain the reversed outcomes.
    Each bootstrap replicate independently resamples every unordered matchup.
    """
    raw_counts = np.asarray(outcome_counts)
    if raw_counts.ndim != 3 or raw_counts.shape[0] != raw_counts.shape[1]:
        raise ValueError("outcome counts must have shape [policies, policies, 3]")
    if raw_counts.shape[2] != 3 or raw_counts.shape[0] == 0:
        raise ValueError("outcome counts must have shape [policies, policies, 3]")
    if not np.all(np.isfinite(raw_counts)) or np.any(raw_counts < 0):
        raise ValueError("outcome counts must be finite and non-negative")
    if not np.all(raw_counts == np.floor(raw_counts)):
        raise ValueError("outcome counts must be integers")
    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    if not 0.0 <= support_threshold <= 1.0:
        raise ValueError("support threshold must be in [0, 1]")

    counts = raw_counts.astype(np.int64, copy=False)
    policies = counts.shape[0]
    if np.any(np.diagonal(counts, axis1=0, axis2=1)):
        raise ValueError("self-play outcome-count diagonal must be zero")
    for left in range(policies):
        for right in range(left + 1, policies):
            if int(counts[left, right].sum()) <= 0:
                raise ValueError("every unordered policy pair needs outcomes")
            if not np.array_equal(
                counts[right, left], counts[left, right][[2, 1, 0]]
            ):
                raise ValueError("opposite outcome counts must reverse wins and losses")

    point_matrix = np.zeros((policies, policies), dtype=np.float64)
    for left in range(policies):
        for right in range(left + 1, policies):
            wins, _draws, losses = counts[left, right]
            payoff = float(wins - losses) / float(wins + _draws + losses)
            point_matrix[left, right] = payoff
            point_matrix[right, left] = -payoff
    point_mixture = np.asarray(
        solve_symmetric_zero_sum_population(point_matrix)["mixture"],
        dtype=np.float64,
    )

    rng = np.random.default_rng(seed)
    mixtures = np.empty((samples, policies), dtype=np.float64)
    payoffs = np.zeros((samples, policies, policies), dtype=np.float64)
    point_mixture_worst = np.empty(samples, dtype=np.float64)
    pure_policy_worst = np.empty((samples, policies), dtype=np.float64)
    for sample_index in range(samples):
        matrix = payoffs[sample_index]
        for left in range(policies):
            for right in range(left + 1, policies):
                pair_counts = counts[left, right]
                total = int(pair_counts.sum())
                sampled = rng.multinomial(total, pair_counts / total)
                payoff = float(sampled[0] - sampled[2]) / total
                matrix[left, right] = payoff
                matrix[right, left] = -payoff
        mixtures[sample_index] = np.asarray(
            solve_symmetric_zero_sum_population(matrix)["mixture"],
            dtype=np.float64,
        )
        point_mixture_worst[sample_index] = float((point_mixture @ matrix).min())
        pure_policy_worst[sample_index] = matrix.min(axis=1)

    return {
        "samples": int(samples),
        "seed": int(seed),
        "support_threshold": float(support_threshold),
        "mixture_weight_mean": mixtures.mean(axis=0),
        "mixture_weight_median": np.quantile(mixtures, 0.5, axis=0),
        "mixture_weight_ci95_low": np.quantile(mixtures, 0.025, axis=0),
        "mixture_weight_ci95_high": np.quantile(mixtures, 0.975, axis=0),
        "support_probability": (mixtures >= support_threshold).mean(axis=0),
        "pair_payoff_ci95_low": np.quantile(payoffs, 0.025, axis=0),
        "pair_payoff_ci95_high": np.quantile(payoffs, 0.975, axis=0),
        "point_mixture_worst_payoff_median": float(
            np.quantile(point_mixture_worst, 0.5)
        ),
        "point_mixture_worst_payoff_ci95_low": float(
            np.quantile(point_mixture_worst, 0.025)
        ),
        "point_mixture_worst_payoff_ci95_high": float(
            np.quantile(point_mixture_worst, 0.975)
        ),
        "pure_policy_worst_payoff_median": np.quantile(
            pure_policy_worst, 0.5, axis=0
        ),
        "pure_policy_worst_payoff_ci95_low": np.quantile(
            pure_policy_worst, 0.025, axis=0
        ),
        "pure_policy_worst_payoff_ci95_high": np.quantile(
            pure_policy_worst, 0.975, axis=0
        ),
    }
