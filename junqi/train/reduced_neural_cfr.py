"""Auditable building blocks for exact reduced-game Neural CFR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..agents.rnad_network import RNaDNetworkOutput
from ..game import encoding
from ..game.reduced_benchmark import (
    CounterfactualRegretReport,
    ExternalSamplingReport,
    ReducedJunqiTree,
)


@dataclass(frozen=True)
class ReducedCanonicalDataset:
    observations: np.ndarray
    legal_masks: np.ndarray
    action_indices: np.ndarray
    action_valid: np.ndarray
    action_counts: np.ndarray


@dataclass(frozen=True)
class SampledCFRResult:
    average_strategy: dict[int, np.ndarray]
    current_strategy: dict[int, np.ndarray]
    checkpoints: list[dict[str, object]]
    memory: "SampledLinearCFRMemory"


def build_canonical_dataset(tree: ReducedJunqiTree) -> ReducedCanonicalDataset:
    """Canonicalize every exact information set and its local action support."""
    max_actions = max(len(info.actions) for info in tree.infosets)
    observations = []
    legal_masks = []
    action_indices = np.zeros(
        (len(tree.infosets), max_actions), dtype=np.int64
    )
    action_valid = np.zeros_like(action_indices, dtype=bool)
    action_counts = np.zeros(len(tree.infosets), dtype=np.int64)
    for infoset_id, info in enumerate(tree.infosets):
        observations.append(
            encoding.canonicalize_observation(
                info.observation.copy(), tree.cfg, info.player
            )
        )
        legal_masks.append(
            encoding.canonicalize_mask(info.legal_mask, tree.cfg, info.player)
        )
        actions = [
            encoding.canonicalize_action(action, tree.cfg, info.player)
            for action in info.actions
        ]
        action_counts[infoset_id] = len(actions)
        action_indices[infoset_id, : len(actions)] = actions
        action_valid[infoset_id, : len(actions)] = True
    return ReducedCanonicalDataset(
        observations=np.asarray(observations, dtype=np.float32),
        legal_masks=np.asarray(legal_masks, dtype=bool),
        action_indices=action_indices,
        action_valid=action_valid,
        action_counts=action_counts,
    )


def gather_action_scores(
    output: RNaDNetworkOutput,
    action_indices: torch.Tensor,
    action_valid: torch.Tensor,
) -> torch.Tensor:
    """Gather signed source-plus-destination scores for local game actions."""
    if action_indices.shape != action_valid.shape:
        raise ValueError("action index and validity shapes must match")
    joint_scores = (
        output.source_logits.unsqueeze(-1) + output.destination_logits
    ).flatten(1)
    if action_indices.ndim != 2 or action_indices.shape[0] != len(joint_scores):
        raise ValueError("action indices must have shape [batch, local_actions]")
    gathered = joint_scores.gather(1, action_indices.clamp_min(0))
    return gathered.masked_fill(~action_valid, 0.0)


def regret_matching_rows(
    advantages: np.ndarray,
    action_valid: np.ndarray,
    *,
    nonpositive_fallback: str = "uniform",
) -> np.ndarray:
    """Apply regret matching row-wise with an explicit nonpositive fallback."""
    values = np.asarray(advantages, dtype=np.float64)
    valid = np.asarray(action_valid, dtype=bool)
    if values.shape != valid.shape or values.ndim != 2:
        raise ValueError("advantages and action_valid must be equal 2-D shapes")
    counts = valid.sum(axis=1)
    if np.any(counts == 0):
        raise ValueError("every regret row must contain a legal action")
    if nonpositive_fallback not in ("uniform", "argmax"):
        raise ValueError("unknown nonpositive regret fallback")
    positive = np.maximum(values, 0.0) * valid
    totals = positive.sum(axis=1, keepdims=True)
    uniform = valid / counts[:, None]
    rows = np.divide(
        positive,
        totals,
        out=uniform.astype(np.float64),
        where=totals > 0.0,
    )
    if nonpositive_fallback == "argmax":
        inactive = totals[:, 0] <= 0.0
        masked = np.where(valid[inactive], values[inactive], -np.inf)
        best = np.argmax(masked, axis=1)
        rows[inactive] = 0.0
        rows[np.flatnonzero(inactive), best] = 1.0
    return rows


def rows_to_strategy(
    rows: np.ndarray,
    action_counts: np.ndarray,
) -> dict[int, np.ndarray]:
    probabilities = np.asarray(rows, dtype=np.float64)
    counts = np.asarray(action_counts, dtype=np.int64)
    if probabilities.ndim != 2 or counts.shape != (len(probabilities),):
        raise ValueError("invalid reduced strategy row shapes")
    strategy = {}
    for infoset_id, count in enumerate(counts):
        row = probabilities[infoset_id, : int(count)].copy()
        total = float(row.sum())
        if np.any(~np.isfinite(row)) or np.any(row < 0.0) or total <= 0.0:
            raise ValueError("invalid reduced strategy row")
        strategy[infoset_id] = row / total
    return strategy


def strategy_to_rows(
    strategy: dict[int, np.ndarray],
    action_counts: np.ndarray,
) -> np.ndarray:
    counts = np.asarray(action_counts, dtype=np.int64)
    rows = np.zeros((len(counts), int(counts.max())), dtype=np.float64)
    if set(strategy) != set(range(len(counts))):
        raise ValueError("strategy does not cover every information set")
    for infoset_id, count in enumerate(counts):
        row = np.asarray(strategy[infoset_id], dtype=np.float64)
        if row.shape != (int(count),):
            raise ValueError("strategy action count mismatch")
        rows[infoset_id, : int(count)] = row
    return rows


class LinearCFRMemory:
    """Exact sufficient statistics for linearly weighted Neural CFR replay."""

    def __init__(
        self, action_counts: np.ndarray, *, averaging_delay: int = 0
    ) -> None:
        self.action_counts = np.asarray(action_counts, dtype=np.int64).copy()
        if (
            self.action_counts.ndim != 1
            or len(self.action_counts) == 0
            or np.any(self.action_counts <= 0)
        ):
            raise ValueError("action_counts must be a non-empty positive vector")
        if averaging_delay < 0:
            raise ValueError("averaging_delay cannot be negative")
        self.averaging_delay = int(averaging_delay)
        shape = (len(self.action_counts), int(self.action_counts.max()))
        self.advantage_sums = np.zeros(shape, dtype=np.float64)
        self.advantage_weights = np.zeros(len(self.action_counts), dtype=np.float64)
        self.average_strategy_sums = np.zeros(shape, dtype=np.float64)
        self.average_strategy_weights = np.zeros(
            len(self.action_counts), dtype=np.float64
        )
        self.iterations = 0
        self.advantage_samples = 0
        self.strategy_samples = 0

    def add(
        self,
        iteration: int,
        current_strategy: dict[int, np.ndarray],
        counterfactual: CounterfactualRegretReport,
        *,
        regret_scale: float = 1.0,
    ) -> None:
        if iteration != self.iterations + 1 or regret_scale <= 0.0:
            raise ValueError("memory iterations must be consecutive and scale positive")
        if len(counterfactual.deltas) != len(self.action_counts):
            raise ValueError("counterfactual report size mismatch")
        current_rows = strategy_to_rows(current_strategy, self.action_counts)
        iteration_weight = float(iteration)
        for infoset_id, count_value in enumerate(self.action_counts):
            count = int(count_value)
            delta = np.asarray(counterfactual.deltas[infoset_id], dtype=np.float64)
            if delta.shape != (count,) or np.any(~np.isfinite(delta)):
                raise ValueError("invalid counterfactual regret row")
            self.advantage_sums[infoset_id, :count] += (
                iteration_weight * regret_scale * delta
            )
            self.advantage_weights[infoset_id] += iteration_weight
            own_reach = float(counterfactual.own_reaches[infoset_id])
            if not np.isfinite(own_reach) or own_reach < 0.0:
                raise ValueError("invalid own-reach weight")
            average_iteration_weight = float(
                max(iteration - self.averaging_delay, 0)
            )
            strategy_weight = average_iteration_weight * own_reach
            self.average_strategy_sums[infoset_id, :count] += (
                strategy_weight * current_rows[infoset_id, :count]
            )
            self.average_strategy_weights[infoset_id] += strategy_weight
        self.iterations = iteration
        self.advantage_samples += len(self.action_counts)
        if iteration > self.averaging_delay:
            self.strategy_samples += int(
                np.count_nonzero(counterfactual.own_reaches > 0.0)
            )

    def advantage_targets(self) -> np.ndarray:
        if self.iterations == 0:
            raise RuntimeError("advantage memory is empty")
        return np.divide(
            self.advantage_sums,
            self.advantage_weights[:, None],
            out=np.zeros_like(self.advantage_sums),
            where=self.advantage_weights[:, None] > 0.0,
        )

    def average_strategy(
        self, fallback: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]:
        fallback_rows = strategy_to_rows(fallback, self.action_counts)
        rows = fallback_rows.copy()
        visited = self.average_strategy_weights > 0.0
        rows[visited] = (
            self.average_strategy_sums[visited]
            / self.average_strategy_weights[visited, None]
        )
        return rows_to_strategy(rows, self.action_counts)


class SampledLinearCFRMemory:
    """Sufficient statistics for linearly weighted external-sampling replay.

    Squared-error regression on these per-information-set means is equivalent
    to regression on every stored sample when rows are weighted by
    ``advantage_weights``. Strategy visit multiplicity supplies the acting
    player's realization reach, as in Deep CFR's average-policy memory.
    """

    def __init__(
        self,
        action_counts: np.ndarray,
        infoset_players: np.ndarray,
        *,
        averaging_delay: int = 0,
    ) -> None:
        self.action_counts = np.asarray(action_counts, dtype=np.int64).copy()
        self.infoset_players = np.asarray(infoset_players, dtype=np.int8).copy()
        if (
            self.action_counts.ndim != 1
            or len(self.action_counts) == 0
            or np.any(self.action_counts <= 0)
        ):
            raise ValueError("action_counts must be a non-empty positive vector")
        if self.infoset_players.shape != self.action_counts.shape or np.any(
            (self.infoset_players != 0) & (self.infoset_players != 1)
        ):
            raise ValueError("infoset_players must identify player 0 or 1")
        if averaging_delay < 0:
            raise ValueError("averaging_delay cannot be negative")
        self.averaging_delay = int(averaging_delay)
        shape = (len(self.action_counts), int(self.action_counts.max()))
        self.advantage_sums = np.zeros(shape, dtype=np.float64)
        self.advantage_weights = np.zeros(len(self.action_counts), dtype=np.float64)
        self.advantage_sample_counts = np.zeros(
            len(self.action_counts), dtype=np.int64
        )
        self.average_strategy_sums = np.zeros(shape, dtype=np.float64)
        self.average_strategy_weights = np.zeros(
            len(self.action_counts), dtype=np.float64
        )
        self.strategy_sample_counts = np.zeros(
            len(self.action_counts), dtype=np.int64
        )
        self.iterations = 0
        self.traversals = np.zeros(2, dtype=np.int64)

    def add_iteration(
        self,
        iteration: int,
        current_strategy: dict[int, np.ndarray],
        reports: list[ExternalSamplingReport] | tuple[ExternalSamplingReport, ...],
        *,
        regret_scale: float = 1.0,
    ) -> None:
        if iteration != self.iterations + 1 or regret_scale <= 0.0:
            raise ValueError("memory iterations must be consecutive and scale positive")
        samples = tuple(reports)
        if not samples:
            raise ValueError("external-sampling iteration requires reports")
        current_rows = strategy_to_rows(current_strategy, self.action_counts)
        regret_weight = float(iteration)
        strategy_weight = float(max(iteration - self.averaging_delay, 0))

        for report in samples:
            if report.traverser not in (0, 1):
                raise ValueError("external-sampling report has invalid traverser")
            self.traversals[report.traverser] += 1
            for infoset_id, delta_value in report.deltas.items():
                if not 0 <= infoset_id < len(self.action_counts):
                    raise ValueError("sampled regret information set is out of range")
                if self.infoset_players[infoset_id] != report.traverser:
                    raise ValueError("sampled regret belongs to the wrong player")
                count = int(self.action_counts[infoset_id])
                delta = np.asarray(delta_value, dtype=np.float64)
                if delta.shape != (count,) or np.any(~np.isfinite(delta)):
                    raise ValueError("invalid sampled regret row")
                self.advantage_sums[infoset_id, :count] += (
                    regret_weight * regret_scale * delta
                )
                self.advantage_weights[infoset_id] += regret_weight
                self.advantage_sample_counts[infoset_id] += 1

            for infoset_id in report.opponent_infosets:
                if not 0 <= infoset_id < len(self.action_counts):
                    raise ValueError("strategy information set is out of range")
                if self.infoset_players[infoset_id] == report.traverser:
                    raise ValueError("strategy sample belongs to the traverser")
                if strategy_weight > 0.0:
                    count = int(self.action_counts[infoset_id])
                    self.average_strategy_sums[infoset_id, :count] += (
                        strategy_weight * current_rows[infoset_id, :count]
                    )
                    self.average_strategy_weights[infoset_id] += strategy_weight
                    self.strategy_sample_counts[infoset_id] += 1
        self.iterations = iteration

    @property
    def advantage_samples(self) -> int:
        return int(self.advantage_sample_counts.sum())

    @property
    def strategy_samples(self) -> int:
        return int(self.strategy_sample_counts.sum())

    def state_dict(self) -> dict[str, object]:
        return {
            "action_counts": self.action_counts.copy(),
            "infoset_players": self.infoset_players.copy(),
            "averaging_delay": self.averaging_delay,
            "advantage_sums": self.advantage_sums.copy(),
            "advantage_weights": self.advantage_weights.copy(),
            "advantage_sample_counts": self.advantage_sample_counts.copy(),
            "average_strategy_sums": self.average_strategy_sums.copy(),
            "average_strategy_weights": self.average_strategy_weights.copy(),
            "strategy_sample_counts": self.strategy_sample_counts.copy(),
            "iterations": self.iterations,
            "traversals": self.traversals.copy(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if not np.array_equal(state.get("action_counts"), self.action_counts):
            raise ValueError("sampled memory action-count contract mismatch")
        if not np.array_equal(
            state.get("infoset_players"), self.infoset_players
        ):
            raise ValueError("sampled memory player contract mismatch")
        if int(state.get("averaging_delay", -1)) != self.averaging_delay:
            raise ValueError("sampled memory averaging-delay mismatch")
        arrays = {
            "advantage_sums": (self.advantage_sums.shape, np.float64),
            "advantage_weights": (self.advantage_weights.shape, np.float64),
            "advantage_sample_counts": (
                self.advantage_sample_counts.shape,
                np.int64,
            ),
            "average_strategy_sums": (
                self.average_strategy_sums.shape,
                np.float64,
            ),
            "average_strategy_weights": (
                self.average_strategy_weights.shape,
                np.float64,
            ),
            "strategy_sample_counts": (
                self.strategy_sample_counts.shape,
                np.int64,
            ),
            "traversals": (self.traversals.shape, np.int64),
        }
        restored = {}
        for name, (shape, dtype) in arrays.items():
            value = np.asarray(state.get(name))
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f"sampled memory {name} shape/dtype mismatch")
            if np.issubdtype(dtype, np.floating) and np.any(~np.isfinite(value)):
                raise ValueError(f"sampled memory {name} contains non-finite values")
            if np.any(value < 0.0) and name not in {
                "advantage_sums",
                "average_strategy_sums",
            }:
                raise ValueError(f"sampled memory {name} contains negative values")
            restored[name] = value.copy()
        iterations = int(state.get("iterations", -1))
        if iterations < 0:
            raise ValueError("sampled memory iteration is invalid")
        self.advantage_sums = restored["advantage_sums"]
        self.advantage_weights = restored["advantage_weights"]
        self.advantage_sample_counts = restored["advantage_sample_counts"]
        self.average_strategy_sums = restored["average_strategy_sums"]
        self.average_strategy_weights = restored["average_strategy_weights"]
        self.strategy_sample_counts = restored["strategy_sample_counts"]
        self.traversals = restored["traversals"]
        self.iterations = iterations

    def advantage_targets(self) -> np.ndarray:
        if self.iterations == 0:
            raise RuntimeError("advantage memory is empty")
        return np.divide(
            self.advantage_sums,
            self.advantage_weights[:, None],
            out=np.zeros_like(self.advantage_sums),
            where=self.advantage_weights[:, None] > 0.0,
        )

    def average_strategy(
        self, fallback: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]:
        fallback_rows = strategy_to_rows(fallback, self.action_counts)
        rows = fallback_rows.copy()
        visited = self.average_strategy_weights > 0.0
        rows[visited] = (
            self.average_strategy_sums[visited]
            / self.average_strategy_weights[visited, None]
        )
        return rows_to_strategy(rows, self.action_counts)


def solve_sampled_linear_cfr(
    tree: ReducedJunqiTree,
    *,
    iterations: int,
    traversals_per_player: int,
    seed: int,
    averaging_delay: int = 0,
    report_every: int = 0,
    chance_sampling: str = "random",
) -> SampledCFRResult:
    """Run a tabular linear-CFR control using the external-sampling interface."""
    if iterations <= 0 or traversals_per_player <= 0:
        raise ValueError("sampled CFR dimensions must be positive")
    if report_every < 0:
        raise ValueError("report_every cannot be negative")
    if chance_sampling not in {"random", "stratified"}:
        raise ValueError("chance_sampling must be random or stratified")
    dataset = build_canonical_dataset(tree)
    players = np.asarray([info.player for info in tree.infosets], dtype=np.int8)
    memory = SampledLinearCFRMemory(
        dataset.action_counts,
        players,
        averaging_delay=averaging_delay,
    )
    rng = np.random.default_rng(seed)
    current = tree.uniform_strategy()
    checkpoints: list[dict[str, object]] = []

    for iteration in range(1, iterations + 1):
        reports = sample_external_regret_iteration(
            tree,
            current,
            traversals_per_player=traversals_per_player,
            rng=rng,
            chance_sampling=chance_sampling,
        )
        memory.add_iteration(iteration, current, reports)
        rows = regret_matching_rows(
            memory.advantage_targets(),
            dataset.action_valid,
            nonpositive_fallback="uniform",
        )
        current = rows_to_strategy(rows, dataset.action_counts)
        if (
            report_every > 0
            and (iteration % report_every == 0 or iteration == iterations)
        ):
            average = memory.average_strategy(current)
            checkpoints.append(
                {
                    "iteration": iteration,
                    "current": {
                        **tree.exploitability(current).as_dict(),
                        "outcomes": tree.outcome_probabilities(current),
                    },
                    "average": {
                        **tree.exploitability(average).as_dict(),
                        "outcomes": tree.outcome_probabilities(average),
                    },
                    "advantage_coverage": float(
                        np.mean(memory.advantage_weights > 0.0)
                    ),
                    "strategy_coverage": float(
                        np.mean(memory.average_strategy_weights > 0.0)
                    ),
                }
            )

    return SampledCFRResult(
        average_strategy=memory.average_strategy(current),
        current_strategy=current,
        checkpoints=checkpoints,
        memory=memory,
    )


def stratified_chance_root_indices(
    root_count: int,
    samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return randomized, near-equal chance-root counts for one stratum."""
    if root_count <= 0 or samples <= 0:
        raise ValueError("stratified chance dimensions must be positive")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("stratified chance sampling requires a numpy Generator")
    cycles, remainder = divmod(samples, root_count)
    chunks = [rng.permutation(root_count) for _ in range(cycles)]
    if remainder:
        chunks.append(rng.permutation(root_count)[:remainder])
    return np.concatenate(chunks).astype(np.int64, copy=False)


def sample_external_regret_iteration(
    tree: ReducedJunqiTree,
    strategy: dict[int, np.ndarray],
    *,
    traversals_per_player: int,
    rng: np.random.Generator,
    chance_sampling: str,
) -> list[ExternalSamplingReport]:
    """Collect one player-balanced external-sampling iteration."""
    if traversals_per_player <= 0:
        raise ValueError("external traversal count must be positive")
    if chance_sampling not in {"random", "stratified"}:
        raise ValueError("chance_sampling must be random or stratified")
    reports = []
    for player in (0, 1):
        roots: list[int | None]
        if chance_sampling == "stratified":
            roots = stratified_chance_root_indices(
                len(tree.root_nodes), traversals_per_player, rng
            ).tolist()
        else:
            roots = [None] * traversals_per_player
        reports.extend(
            tree.sample_external_regrets(
                strategy,
                player,
                rng,
                root_index=root,
            )
            for root in roots
        )
    return reports
