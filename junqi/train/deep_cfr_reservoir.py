"""Player-specific bounded memories for full-board Deep CFR training."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Generic, Iterable, TypeVar

import numpy as np


def _readonly_array(value, *, dtype, ndim: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=dtype).copy()
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if not np.all(np.isfinite(array)) and array.dtype != np.bool_:
        raise ValueError(f"{name} must be finite")
    array.setflags(write=False)
    return array


def _validate_common(
    *,
    player: int,
    player_role: int,
    traverser_role: int,
    iteration: int,
    local_iteration: int,
    observation,
    legal_mask,
    actions,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if player not in (0, 1) or player_role not in (0, 1):
        raise ValueError("Deep CFR player identities must be zero or one")
    if traverser_role not in (0, 1):
        raise ValueError("Deep CFR traverser role must be zero or one")
    if iteration < 1 or local_iteration < 1:
        raise ValueError("Deep CFR iterations must be positive")
    obs = _readonly_array(observation, dtype=np.float32, ndim=1, name="observation")
    mask = _readonly_array(legal_mask, dtype=bool, ndim=1, name="legal mask")
    action_array = _readonly_array(actions, dtype=np.int64, ndim=1, name="actions")
    if len(action_array) == 0 or len(np.unique(action_array)) != len(action_array):
        raise ValueError("Deep CFR actions must be non-empty and unique")
    if np.any(action_array < 0) or np.any(action_array >= len(mask)):
        raise ValueError("Deep CFR action is outside the legal mask")
    if not np.all(mask[action_array]):
        raise ValueError("Deep CFR action support contains an illegal action")
    return obs, mask, action_array


@dataclass(frozen=True)
class DeepCFRAdvantageSample:
    player: int
    player_role: int
    traverser_role: int
    iteration: int
    local_iteration: int
    observation: np.ndarray
    legal_mask: np.ndarray
    actions: np.ndarray
    regrets: np.ndarray
    behavior_strategy: np.ndarray
    information_set: bytes = b""
    chance_sampling_reach: float = 1.0
    opponent_sampling_reach: float = 1.0
    source_game_id: int = -1
    source_state_id: int = -1
    traversal_count: int = 1

    def __post_init__(self) -> None:
        obs, mask, actions = _validate_common(
            player=self.player,
            player_role=self.player_role,
            traverser_role=self.traverser_role,
            iteration=self.iteration,
            local_iteration=self.local_iteration,
            observation=self.observation,
            legal_mask=self.legal_mask,
            actions=self.actions,
        )
        regrets = _readonly_array(
            self.regrets, dtype=np.float32, ndim=1, name="regrets"
        )
        strategy = _readonly_array(
            self.behavior_strategy,
            dtype=np.float32,
            ndim=1,
            name="behavior strategy",
        )
        if regrets.shape != actions.shape or strategy.shape != actions.shape:
            raise ValueError("Deep CFR advantage vectors must match action support")
        if np.any(strategy < 0.0) or not np.isclose(strategy.sum(), 1.0):
            raise ValueError("Deep CFR behavior strategy must be a distribution")
        residual = abs(float(strategy @ regrets))
        tolerance = 1.0e-4 * (1.0 + float(np.max(np.abs(regrets))))
        if residual > tolerance:
            raise ValueError("Deep CFR instantaneous regrets have nonzero expectation")
        if not (
            np.isfinite(self.chance_sampling_reach)
            and self.chance_sampling_reach > 0.0
            and np.isfinite(self.opponent_sampling_reach)
            and self.opponent_sampling_reach > 0.0
        ):
            raise ValueError("Deep CFR sampling reaches must be finite and positive")
        if self.source_game_id < -1 or self.source_state_id < -1:
            raise ValueError("Deep CFR provenance identifiers cannot be below -1")
        if self.traversal_count < 1:
            raise ValueError("Deep CFR traversal count must be positive")
        object.__setattr__(self, "observation", obs)
        object.__setattr__(self, "legal_mask", mask)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "regrets", regrets)
        object.__setattr__(self, "behavior_strategy", strategy)


@dataclass(frozen=True)
class DeepCFRStrategySample:
    player: int
    player_role: int
    traverser_role: int
    iteration: int
    local_iteration: int
    observation: np.ndarray
    legal_mask: np.ndarray
    actions: np.ndarray
    strategy: np.ndarray
    information_set: bytes = b""
    chance_sampling_reach: float = 1.0
    opponent_sampling_reach: float = 1.0
    source_game_id: int = -1
    source_state_id: int = -1
    traversal_count: int = 1

    def __post_init__(self) -> None:
        obs, mask, actions = _validate_common(
            player=self.player,
            player_role=self.player_role,
            traverser_role=self.traverser_role,
            iteration=self.iteration,
            local_iteration=self.local_iteration,
            observation=self.observation,
            legal_mask=self.legal_mask,
            actions=self.actions,
        )
        strategy = _readonly_array(
            self.strategy, dtype=np.float32, ndim=1, name="strategy"
        )
        if strategy.shape != actions.shape:
            raise ValueError("Deep CFR strategy must match action support")
        if np.any(strategy < 0.0) or not np.isclose(strategy.sum(), 1.0):
            raise ValueError("Deep CFR strategy target must be a distribution")
        if not (
            np.isfinite(self.chance_sampling_reach)
            and self.chance_sampling_reach > 0.0
            and np.isfinite(self.opponent_sampling_reach)
            and self.opponent_sampling_reach > 0.0
        ):
            raise ValueError("Deep CFR sampling reaches must be finite and positive")
        if self.source_game_id < -1 or self.source_state_id < -1:
            raise ValueError("Deep CFR provenance identifiers cannot be below -1")
        if self.traversal_count < 1:
            raise ValueError("Deep CFR traversal count must be positive")
        object.__setattr__(self, "observation", obs)
        object.__setattr__(self, "legal_mask", mask)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "strategy", strategy)


SampleT = TypeVar("SampleT")


class AlgorithmRReservoir(Generic[SampleT]):
    """Uniform bounded sample of an append-only stream."""

    def __init__(self, capacity: int, *, seed: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError("reservoir capacity must be positive")
        self.capacity = int(capacity)
        self.seen = 0
        self._samples: list[SampleT] = []
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._samples)

    def add(self, sample: SampleT) -> None:
        self.seen += 1
        if len(self._samples) < self.capacity:
            self._samples.append(sample)
            return
        replacement = int(self._rng.integers(0, self.seen))
        if replacement < self.capacity:
            self._samples[replacement] = sample

    def extend(self, samples: Iterable[SampleT]) -> None:
        for sample in samples:
            self.add(sample)

    def snapshot(self) -> tuple[SampleT, ...]:
        return tuple(self._samples)

    def sample(
        self, count: int, *, rng: np.random.Generator
    ) -> tuple[SampleT, ...]:
        if count <= 0 or count > len(self._samples):
            raise ValueError("sample count must be within the stored reservoir")
        indices = rng.choice(len(self._samples), size=count, replace=False)
        return tuple(self._samples[int(index)] for index in indices)

    def state_dict(self) -> dict[str, object]:
        return {
            "capacity": self.capacity,
            "seen": self.seen,
            "samples": tuple(self._samples),
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "AlgorithmRReservoir":
        capacity = int(state["capacity"])
        reservoir = cls(capacity)
        samples = list(state["samples"])
        seen = int(state["seen"])
        if len(samples) > capacity or seen < len(samples):
            raise ValueError("invalid Algorithm-R reservoir state")
        reservoir._samples = samples
        reservoir.seen = seen
        reservoir._rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        return reservoir


class DeepCFRReplay:
    """Separate advantage and average-strategy memories for both players."""

    def __init__(
        self,
        *,
        advantage_capacity: int,
        strategy_capacity: int,
        seed: int | None = None,
    ) -> None:
        seed_sequence = np.random.SeedSequence(seed)
        children = seed_sequence.spawn(4)
        self.advantage = {
            player: AlgorithmRReservoir[DeepCFRAdvantageSample](
                advantage_capacity, seed=int(children[player].generate_state(1)[0])
            )
            for player in (0, 1)
        }
        self.strategy = {
            player: AlgorithmRReservoir[DeepCFRStrategySample](
                strategy_capacity,
                seed=int(children[2 + player].generate_state(1)[0]),
            )
            for player in (0, 1)
        }

    def add_advantage(self, sample: DeepCFRAdvantageSample) -> None:
        self.advantage[sample.player].add(sample)

    def add_strategy(self, sample: DeepCFRStrategySample) -> None:
        self.strategy[sample.player].add(sample)

    def ingest_resolver(
        self,
        resolver,
        *,
        iteration: int,
        source_game_id: int = -1,
        source_state_id: int = -1,
        aggregate_root_repeats: bool = False,
    ) -> dict[str, int]:
        """Ingest one resolver call while preserving traversal multiplicity."""
        advantage_records = tuple(resolver.last_external_regret_samples)
        strategy_records = tuple(resolver.last_external_strategy_samples)
        advantage_samples = [
            advantage_sample_from_record(
                record,
                iteration=iteration,
                source_game_id=source_game_id,
                source_state_id=source_state_id,
            )
            for record in advantage_records
        ]
        if aggregate_root_repeats:
            grouped: dict[tuple[int, bytes, int], list[DeepCFRAdvantageSample]] = {}
            retained = []
            for sample, record in zip(
                advantage_samples, advantage_records, strict=True
            ):
                if record.information_state.is_root:
                    key = (sample.player, sample.information_set, sample.local_iteration)
                    grouped.setdefault(key, []).append(sample)
                else:
                    retained.append(sample)
            for group in grouped.values():
                reference = group[0]
                if any(
                    not np.array_equal(sample.actions, reference.actions)
                    or not np.allclose(
                        sample.behavior_strategy, reference.behavior_strategy
                    )
                    for sample in group[1:]
                ):
                    raise ValueError(
                        "root repeat aggregation requires one fixed action strategy"
                    )
                retained.append(
                    replace(
                        reference,
                        regrets=np.mean(
                            np.stack([sample.regrets for sample in group]), axis=0
                        ),
                        traversal_count=sum(
                            sample.traversal_count for sample in group
                        ),
                    )
                )
            advantage_samples = retained
        for sample in advantage_samples:
            self.add_advantage(sample)
        for record in strategy_records:
            self.add_strategy(
                strategy_sample_from_record(
                    record,
                    iteration=iteration,
                    source_game_id=source_game_id,
                    source_state_id=source_state_id,
                )
            )
        return {
            "advantage": len(advantage_samples),
            "advantage_traversals": len(advantage_records),
            "strategy": len(strategy_records),
        }

    def statistics(self) -> dict[str, dict[int, dict[str, int]]]:
        return {
            "advantage": {
                player: {"stored": len(memory), "seen": memory.seen}
                for player, memory in self.advantage.items()
            },
            "strategy": {
                player: {"stored": len(memory), "seen": memory.seen}
                for player, memory in self.strategy.items()
            },
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "format": "full-board-deep-cfr-replay-v1",
            "advantage": {
                player: memory.state_dict()
                for player, memory in self.advantage.items()
            },
            "strategy": {
                player: memory.state_dict()
                for player, memory in self.strategy.items()
            },
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "DeepCFRReplay":
        if state.get("format") != "full-board-deep-cfr-replay-v1":
            raise ValueError("unsupported full-board Deep CFR replay state")
        replay = cls(advantage_capacity=1, strategy_capacity=1)
        replay.advantage = {
            player: AlgorithmRReservoir.from_state_dict(state["advantage"][player])
            for player in (0, 1)
        }
        replay.strategy = {
            player: AlgorithmRReservoir.from_state_dict(state["strategy"][player])
            for player in (0, 1)
        }
        return replay


def iteration_loss_weights(
    samples: Iterable[DeepCFRAdvantageSample | DeepCFRStrategySample],
) -> np.ndarray:
    """Return mean-one linear CFR iteration weights for regression losses."""
    iterations = np.asarray(
        [sample.iteration for sample in samples], dtype=np.float32
    )
    if len(iterations) == 0:
        raise ValueError("iteration weights need at least one sample")
    return iterations / float(iterations.mean())


def deep_cfr_loss_weights(
    samples: Iterable[DeepCFRAdvantageSample | DeepCFRStrategySample],
    *,
    chance_enumerated: bool,
) -> np.ndarray:
    """Return mean-one linear weights for sampled or enumerated chance roots."""
    rows = tuple(samples)
    if not rows:
        raise ValueError("Deep CFR loss weights need at least one sample")
    weights = np.asarray(
        [
            sample.iteration
            * sample.traversal_count
            * (sample.chance_sampling_reach if chance_enumerated else 1.0)
            for sample in rows
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("Deep CFR loss weights must be finite and positive")
    return (weights / weights.mean()).astype(np.float32)


def advantage_sample_from_record(
    record,
    *,
    iteration: int,
    source_game_id: int = -1,
    source_state_id: int = -1,
) -> DeepCFRAdvantageSample:
    state = record.information_state
    return DeepCFRAdvantageSample(
        player=int(state.player),
        player_role=int(state.player_role),
        traverser_role=int(record.traverser),
        iteration=int(iteration),
        local_iteration=int(record.iteration),
        observation=state.observation,
        legal_mask=state.legal_mask,
        actions=np.asarray(state.actions, dtype=np.int64),
        regrets=record.regrets,
        behavior_strategy=record.strategy,
        information_set=state.information_set,
        chance_sampling_reach=float(record.chance_sampling_reach),
        opponent_sampling_reach=float(record.opponent_sampling_reach),
        source_game_id=int(source_game_id),
        source_state_id=int(source_state_id),
    )


def strategy_sample_from_record(
    record,
    *,
    iteration: int,
    source_game_id: int = -1,
    source_state_id: int = -1,
) -> DeepCFRStrategySample:
    state = record.information_state
    return DeepCFRStrategySample(
        player=int(state.player),
        player_role=int(record.player_role),
        traverser_role=int(record.traverser),
        iteration=int(iteration),
        local_iteration=int(record.iteration),
        observation=state.observation,
        legal_mask=state.legal_mask,
        actions=np.asarray(state.actions, dtype=np.int64),
        strategy=record.strategy,
        information_set=state.information_set,
        chance_sampling_reach=float(record.chance_sampling_reach),
        opponent_sampling_reach=float(record.opponent_sampling_reach),
        source_game_id=int(source_game_id),
        source_state_id=int(source_state_id),
    )
