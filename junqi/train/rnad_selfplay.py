"""Synchronous full-episode self-play collection for R-NaD."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..game import encoding
from ..agents.deployment_policy import repetition_filtered_mask
from ..game.env import JunqiEnv


@dataclass(frozen=True)
class RNADTrajectory:
    observations: np.ndarray
    legal_masks: np.ndarray
    actions: np.ndarray
    actors: np.ndarray
    behavior_action_prob: np.ndarray
    behavior_source_prob: np.ndarray
    behavior_destination_prob: np.ndarray
    rewards: np.ndarray
    combats: np.ndarray
    behavior_entropy: np.ndarray
    behavior_max_probability: np.ndarray
    deployment_supports: np.ndarray
    behavior_source_policy: np.ndarray | None = None
    behavior_destination_policy: np.ndarray | None = None
    learning_mask: np.ndarray | None = None
    candidate_player: int | None = None
    opponent_index: int | None = None
    snapshots: tuple[JunqiEnv, ...] | None = None

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])

    def validate(self) -> None:
        length = self.length
        if self.observations.shape[0] != length:
            raise ValueError("trajectory observation length mismatch")
        if self.legal_masks.shape[0] != length:
            raise ValueError("trajectory legal-mask length mismatch")
        if self.actors.shape != (length,):
            raise ValueError("trajectory actor length mismatch")
        if self.deployment_supports.shape != self.legal_masks.shape:
            raise ValueError("trajectory deployment-support shape mismatch")
        if np.any(self.deployment_supports & ~self.legal_masks):
            raise ValueError("trajectory deployment support contains illegal actions")
        if self.behavior_action_prob.shape != (length,):
            raise ValueError("trajectory probability length mismatch")
        if self.rewards.shape != (length, 2):
            raise ValueError("trajectory rewards must have shape [T, 2]")
        for name, value in (
            ("combats", self.combats),
            ("behavior_entropy", self.behavior_entropy),
            ("behavior_max_probability", self.behavior_max_probability),
            ("behavior_source_prob", self.behavior_source_prob),
            ("behavior_destination_prob", self.behavior_destination_prob),
        ):
            if value.shape != (length,):
                raise ValueError(f"trajectory {name} length mismatch")
        rows = np.arange(length)
        if not np.all(self.legal_masks[rows, self.actions]):
            raise ValueError("trajectory contains an illegal canonical action")
        if not np.all(self.deployment_supports[rows, self.actions]):
            raise ValueError("trajectory action is outside deployment support")
        if np.any(self.behavior_action_prob <= 0.0):
            raise ValueError("sampled behavior probabilities must be positive")
        if not np.allclose(
            self.behavior_action_prob,
            self.behavior_source_prob * self.behavior_destination_prob,
            rtol=1.0e-6,
            atol=1.0e-12,
        ):
            raise ValueError("joint behavior probability is not factorized consistently")
        if (self.behavior_source_policy is None) != (
            self.behavior_destination_policy is None
        ):
            raise ValueError("full factorized behavior policies must be stored together")
        if self.behavior_source_policy is not None:
            num_actions = self.legal_masks.shape[1]
            num_cells = int(round(np.sqrt(num_actions)))
            if num_cells * num_cells != num_actions:
                raise ValueError("trajectory action space is not a square factorization")
            expected_shape = (length, num_cells)
            if self.behavior_source_policy.shape != expected_shape:
                raise ValueError("trajectory source-policy shape mismatch")
            if self.behavior_destination_policy.shape != expected_shape:
                raise ValueError("trajectory destination-policy shape mismatch")
            for policy in (
                self.behavior_source_policy,
                self.behavior_destination_policy,
            ):
                if not np.all(np.isfinite(policy)) or np.any(policy < 0.0):
                    raise ValueError("full behavior policies must be finite and non-negative")
                if not np.allclose(policy.sum(axis=1), 1.0, atol=1.0e-8):
                    raise ValueError("full behavior policy rows must sum to one")
            source_actions = self.actions // num_cells
            destination_actions = self.actions % num_cells
            if not np.allclose(
                self.behavior_source_policy[rows, source_actions],
                self.behavior_source_prob,
                rtol=1.0e-6,
                atol=1.0e-12,
            ):
                raise ValueError("stored source policy disagrees with sampled probability")
            if not np.allclose(
                self.behavior_destination_policy[rows, destination_actions],
                self.behavior_destination_prob,
                rtol=1.0e-6,
                atol=1.0e-12,
            ):
                raise ValueError(
                    "stored destination policy disagrees with sampled probability"
                )
            support_matrix = self.deployment_supports.reshape(
                length, num_cells, num_cells
            )
            source_support = support_matrix.any(axis=-1)
            destination_support = support_matrix[rows, source_actions]
            if np.any(self.behavior_source_policy[~source_support] > 1.0e-12):
                raise ValueError("source behavior policy leaves deployment support")
            if np.any(
                self.behavior_destination_policy[~destination_support] > 1.0e-12
            ):
                raise ValueError("destination behavior policy leaves deployment support")
        if self.learning_mask is not None:
            if self.learning_mask.shape != (length,):
                raise ValueError("trajectory learning-mask length mismatch")
            if self.learning_mask.dtype != np.bool_:
                raise ValueError("trajectory learning mask must be boolean")
            if not np.any(self.learning_mask):
                raise ValueError("trajectory must contain at least one learning action")
        if self.candidate_player is not None:
            if self.candidate_player not in (0, 1):
                raise ValueError("candidate player must be 0 or 1")
            if self.learning_mask is None:
                raise ValueError("candidate trajectory requires a learning mask")
            if not np.array_equal(
                self.learning_mask, self.actors == self.candidate_player
            ):
                raise ValueError("learning mask does not match candidate turns")
        if self.opponent_index is not None and self.opponent_index < 0:
            raise ValueError("opponent index cannot be negative")
        if not np.allclose(self.rewards.sum(axis=1), 0.0, atol=1.0e-12):
            raise ValueError("trajectory rewards are not zero-sum")
        if self.snapshots is not None:
            if len(self.snapshots) != length:
                raise ValueError("trajectory snapshot length mismatch")
            if any(snapshot.done for snapshot in self.snapshots):
                raise ValueError("trajectory snapshots must be pre-action states")


def _canonical_provider_observation(
    observation: np.ndarray,
    cfg,
    player: int,
    probability_provider,
    eagerness: float,
) -> np.ndarray:
    observed = np.asarray(observation, dtype=np.float32).copy()
    transform = getattr(probability_provider, "transform_eagerness", None)
    if transform is not None and cfg.belief_version >= 4:
        no_combat_plane = encoding.no_combat_progress_plane(cfg)
        observed.reshape(encoding.obs_shape(cfg))[no_combat_plane] = float(
            transform(eagerness)
        )
    return encoding.canonicalize_observation(observed, cfg, player)


def _factorized_behavior_policy(
    probabilities: np.ndarray, num_cells: int, source: int, destination: int
) -> tuple[np.ndarray, np.ndarray, float, float]:
    matrix = probabilities.reshape(num_cells, num_cells)
    source_policy = matrix.sum(axis=-1)
    source_probability = float(source_policy[source])
    if source_probability <= 0.0:
        raise ValueError("sampled source must have positive behavior probability")
    destination_policy = matrix[source] / source_probability
    return (
        source_policy,
        destination_policy,
        source_probability,
        float(destination_policy[destination]),
    )


def _canonicalize_joint_distribution(
    probabilities: np.ndarray, cfg, player: int
) -> np.ndarray:
    if player == 0:
        return probabilities
    matrix = probabilities.reshape(cfg.num_cells, cfg.num_cells)
    return np.flip(matrix, axis=(0, 1)).copy().reshape(-1)


def collect_selfplay_episode(
    env: JunqiEnv,
    probability_provider,
    *,
    seed: int,
    reset: bool = True,
    capture_snapshots: bool = False,
    legal_mask_fn=None,
) -> RNADTrajectory:
    """Collect one full episode while keeping the joint policy frozen."""
    if env.cfg.shaping:
        raise ValueError("R-NaD self-play requires shaping=False")
    if env.cfg.draw_penalty != 0.0:
        raise ValueError("R-NaD self-play requires draw_penalty=0")
    if reset:
        env.reset(seed=seed)
    elif env.board is None or env.done:
        raise ValueError("initial environment must be reset and non-terminal")
    rng = np.random.default_rng(seed)
    observations: list[np.ndarray] = []
    legal_masks: list[np.ndarray] = []
    actions: list[int] = []
    actors: list[int] = []
    behavior_probabilities: list[float] = []
    behavior_source_probabilities: list[float] = []
    behavior_destination_probabilities: list[float] = []
    behavior_source_policies: list[np.ndarray] = []
    behavior_destination_policies: list[np.ndarray] = []
    combats: list[bool] = []
    behavior_entropy: list[float] = []
    behavior_max_probability: list[float] = []
    deployment_supports: list[np.ndarray] = []
    snapshots: list[JunqiEnv] | None = [] if capture_snapshots else None

    while not env.done:
        if snapshots is not None:
            snapshots.append(env.clone())
        player = env.current_player
        observation = env.observe(player)
        legal = (
            repetition_filtered_mask(env, player)
            if legal_mask_fn is None
            else np.asarray(legal_mask_fn(env, player), dtype=bool)
        )
        no_combat_limit = env.cfg.max_no_combat_moves or env.cfg.max_moves
        no_combat_ratio = float(env._no_combat_count) / float(max(no_combat_limit, 1))
        probabilities = np.asarray(
            probability_provider(
                observation,
                legal.copy(),
                player=player,
                eagerness=no_combat_ratio,
            ),
            dtype=np.float64,
        )
        probabilities = np.where(legal, np.maximum(probabilities, 0.0), 0.0)
        probabilities /= probabilities.sum()
        action = int(rng.choice(env.num_actions, p=probabilities))
        canonical_action = encoding.canonicalize_action(action, env.cfg, player)
        canonical_probabilities = _canonicalize_joint_distribution(
            probabilities, env.cfg, player
        )
        source = canonical_action // env.cfg.num_cells
        destination = canonical_action % env.cfg.num_cells
        (
            source_policy,
            destination_policy,
            source_probability,
            destination_probability,
        ) = _factorized_behavior_policy(
            canonical_probabilities,
            env.cfg.num_cells,
            source,
            destination,
        )

        observations.append(
            _canonical_provider_observation(
                observation,
                env.cfg,
                player,
                probability_provider,
                no_combat_ratio,
            )
        )
        canonical_legal = encoding.canonicalize_mask(legal, env.cfg, player)
        legal_masks.append(canonical_legal)
        actions.append(canonical_action)
        deployment_supports.append(
            encoding.canonicalize_mask(probabilities > 0.0, env.cfg, player)
        )
        actors.append(player)
        behavior_probabilities.append(float(probabilities[action]))
        behavior_source_probabilities.append(source_probability)
        behavior_destination_probabilities.append(destination_probability)
        behavior_source_policies.append(source_policy)
        behavior_destination_policies.append(destination_policy)
        env.step(action)
        combats.append(bool(env.last_move is not None and env.last_move.combat is not None))
        positive = probabilities[probabilities > 0.0]
        behavior_entropy.append(float(-(positive * np.log(positive)).sum()))
        behavior_max_probability.append(float(probabilities.max()))

    rewards = np.zeros((len(actions), 2), dtype=np.float64)
    if env.winner is not None:
        rewards[-1, env.winner] = 1.0
        rewards[-1, 1 - env.winner] = -1.0
    trajectory = RNADTrajectory(
        observations=np.asarray(observations, dtype=np.float32),
        legal_masks=np.asarray(legal_masks, dtype=bool),
        actions=np.asarray(actions, dtype=np.int64),
        actors=np.asarray(actors, dtype=np.int64),
        behavior_action_prob=np.asarray(behavior_probabilities, dtype=np.float64),
        behavior_source_prob=np.asarray(
            behavior_source_probabilities, dtype=np.float64
        ),
        behavior_destination_prob=np.asarray(
            behavior_destination_probabilities, dtype=np.float64
        ),
        rewards=rewards,
        combats=np.asarray(combats, dtype=bool),
        behavior_entropy=np.asarray(behavior_entropy, dtype=np.float64),
        behavior_max_probability=np.asarray(
            behavior_max_probability, dtype=np.float64
        ),
        deployment_supports=np.asarray(deployment_supports, dtype=bool),
        behavior_source_policy=np.asarray(
            behavior_source_policies, dtype=np.float64
        ),
        behavior_destination_policy=np.asarray(
            behavior_destination_policies, dtype=np.float64
        ),
        snapshots=None if snapshots is None else tuple(snapshots),
    )
    trajectory.validate()
    return trajectory


def collect_synchronous_batch(
    env: JunqiEnv,
    probability_provider,
    *,
    episodes: int,
    base_seed: int,
    initial_envs: list[JunqiEnv] | None = None,
    capture_snapshots: bool = False,
    legal_mask_fn=None,
) -> list[RNADTrajectory]:
    """Collect a batch under one frozen policy snapshot."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if initial_envs is not None:
        if len(initial_envs) != episodes:
            raise ValueError("initial_envs length must equal episodes")
        if any(initial.cfg != env.cfg for initial in initial_envs):
            raise ValueError("initial environments must use the collector config")
        if any(initial.board is None or initial.done for initial in initial_envs):
            raise ValueError("initial environments must be reset and non-terminal")
    batch_method = getattr(probability_provider, "batch", None)
    if batch_method is None:
        trajectories = []
        for index in range(episodes):
            game_env = (
                JunqiEnv(env.cfg)
                if initial_envs is None
                else initial_envs[index].clone()
            )
            trajectories.append(
                collect_selfplay_episode(
                    game_env,
                    probability_provider,
                    seed=base_seed + index,
                    reset=initial_envs is None,
                    capture_snapshots=capture_snapshots,
                    legal_mask_fn=legal_mask_fn,
                )
            )
        return trajectories

    envs = (
        [JunqiEnv(env.cfg) for _ in range(episodes)]
        if initial_envs is None
        else [initial.clone() for initial in initial_envs]
    )
    rngs = [np.random.default_rng(base_seed + index) for index in range(episodes)]
    records = [
        {
            "observations": [],
            "legal_masks": [],
            "actions": [],
            "actors": [],
            "behavior_action_prob": [],
            "behavior_source_prob": [],
            "behavior_destination_prob": [],
            "behavior_source_policy": [],
            "behavior_destination_policy": [],
            "combats": [],
            "behavior_entropy": [],
            "behavior_max_probability": [],
            "deployment_supports": [],
            "snapshots": [] if capture_snapshots else None,
        }
        for _ in range(episodes)
    ]
    if initial_envs is None:
        for index, game_env in enumerate(envs):
            game_env.reset(seed=base_seed + index)
    active = list(range(episodes))
    while active:
        observations = np.stack(
            [envs[index].observe(envs[index].current_player) for index in active]
        )
        masks = np.stack(
            [
                (
                    repetition_filtered_mask(
                        envs[index], envs[index].current_player
                    )
                    if legal_mask_fn is None
                    else np.asarray(
                        legal_mask_fn(
                            envs[index], envs[index].current_player
                        ),
                        dtype=bool,
                    )
                )
                for index in active
            ]
        )
        players = np.asarray(
            [envs[index].current_player for index in active], dtype=np.int64
        )
        eagerness = np.asarray(
            [
                envs[index]._no_combat_count
                / float(
                    max(
                        envs[index].cfg.max_no_combat_moves
                        or envs[index].cfg.max_moves,
                        1,
                    )
                )
                for index in active
            ],
            dtype=np.float32,
        )
        probability_batch = batch_method(
            observations,
            masks,
            players=players,
            eagerness=eagerness,
        )
        finished: list[int] = []
        for row, index in enumerate(active):
            game_env = envs[index]
            player = int(players[row])
            legal = masks[row]
            probabilities = np.where(
                legal, np.maximum(probability_batch[row], 0.0), 0.0
            ).astype(np.float64)
            probabilities /= probabilities.sum()
            action = int(rngs[index].choice(game_env.num_actions, p=probabilities))
            canonical_action = encoding.canonicalize_action(
                action, game_env.cfg, player
            )
            canonical_probabilities = _canonicalize_joint_distribution(
                probabilities, game_env.cfg, player
            )
            source = canonical_action // game_env.cfg.num_cells
            destination = canonical_action % game_env.cfg.num_cells
            (
                source_policy,
                destination_policy,
                source_probability,
                destination_probability,
            ) = _factorized_behavior_policy(
                canonical_probabilities,
                game_env.cfg.num_cells,
                source,
                destination,
            )
            record = records[index]
            if record["snapshots"] is not None:
                record["snapshots"].append(game_env.clone())
            record["observations"].append(
                _canonical_provider_observation(
                    observations[row],
                    game_env.cfg,
                    player,
                    probability_provider,
                    float(eagerness[row]),
                )
            )
            record["legal_masks"].append(
                encoding.canonicalize_mask(legal, game_env.cfg, player)
            )
            record["actions"].append(
                canonical_action
            )
            record["deployment_supports"].append(
                encoding.canonicalize_mask(
                    probabilities > 0.0, game_env.cfg, player
                )
            )
            record["actors"].append(player)
            record["behavior_action_prob"].append(float(probabilities[action]))
            record["behavior_source_prob"].append(source_probability)
            record["behavior_destination_prob"].append(destination_probability)
            record["behavior_source_policy"].append(source_policy)
            record["behavior_destination_policy"].append(destination_policy)
            positive = probabilities[probabilities > 0.0]
            record["behavior_entropy"].append(
                float(-(positive * np.log(positive)).sum())
            )
            record["behavior_max_probability"].append(
                float(probabilities.max())
            )
            game_env.step(action)
            record["combats"].append(
                bool(
                    game_env.last_move is not None
                    and game_env.last_move.combat is not None
                )
            )
            if game_env.done:
                finished.append(index)
        finished_set = set(finished)
        active = [index for index in active if index not in finished_set]

    trajectories: list[RNADTrajectory] = []
    for index, (game_env, record) in enumerate(zip(envs, records, strict=True)):
        length = len(record["actions"])
        rewards = np.zeros((length, 2), dtype=np.float64)
        if game_env.winner is not None:
            rewards[-1, game_env.winner] = 1.0
            rewards[-1, 1 - game_env.winner] = -1.0
        trajectory = RNADTrajectory(
            observations=np.asarray(record["observations"], dtype=np.float32),
            legal_masks=np.asarray(record["legal_masks"], dtype=bool),
            actions=np.asarray(record["actions"], dtype=np.int64),
            actors=np.asarray(record["actors"], dtype=np.int64),
            behavior_action_prob=np.asarray(
                record["behavior_action_prob"], dtype=np.float64
            ),
            behavior_source_prob=np.asarray(
                record["behavior_source_prob"], dtype=np.float64
            ),
            behavior_destination_prob=np.asarray(
                record["behavior_destination_prob"], dtype=np.float64
            ),
            rewards=rewards,
            combats=np.asarray(record["combats"], dtype=bool),
            behavior_entropy=np.asarray(
                record["behavior_entropy"], dtype=np.float64
            ),
            behavior_max_probability=np.asarray(
                record["behavior_max_probability"], dtype=np.float64
            ),
            deployment_supports=np.asarray(
                record["deployment_supports"], dtype=bool
            ),
            behavior_source_policy=np.asarray(
                record["behavior_source_policy"], dtype=np.float64
            ),
            behavior_destination_policy=np.asarray(
                record["behavior_destination_policy"], dtype=np.float64
            ),
            snapshots=(
                None
                if record["snapshots"] is None
                else tuple(record["snapshots"])
            ),
        )
        trajectory.validate()
        trajectories.append(trajectory)
    return trajectories


def _call_provider_batch(
    probability_provider,
    observations: np.ndarray,
    masks: np.ndarray,
    players: np.ndarray,
    eagerness: np.ndarray,
) -> np.ndarray:
    batch_method = getattr(probability_provider, "batch", None)
    if batch_method is not None:
        return np.asarray(
            batch_method(
                observations,
                masks,
                players=players,
                eagerness=eagerness,
            ),
            dtype=np.float64,
        )
    return np.stack(
        [
            np.asarray(
                probability_provider(
                    observation,
                    mask.copy(),
                    player=int(player),
                    eagerness=float(eager),
                ),
                dtype=np.float64,
            )
            for observation, mask, player, eager in zip(
                observations, masks, players, eagerness, strict=True
            )
        ]
    )


def collect_population_batch(
    env: JunqiEnv,
    candidate_provider,
    opponent_providers: list,
    *,
    opponent_indices: list[int],
    candidate_players: list[int],
    base_seed: int,
    initial_envs: list[JunqiEnv] | None = None,
    capture_snapshots: bool = False,
) -> list[RNADTrajectory]:
    """Collect complete games with one frozen opponent and learner seat per game."""
    episodes = len(opponent_indices)
    if episodes <= 0 or len(candidate_players) != episodes:
        raise ValueError("population assignments must contain the same positive count")
    if not opponent_providers:
        raise ValueError("population collector requires at least one opponent")
    if any(index < 0 or index >= len(opponent_providers) for index in opponent_indices):
        raise ValueError("population assignment contains an invalid opponent index")
    if any(player not in (0, 1) for player in candidate_players):
        raise ValueError("candidate players must be 0 or 1")
    if env.cfg.shaping or env.cfg.draw_penalty != 0.0:
        raise ValueError("population R-NaD requires unshaped zero-sum rewards")
    if initial_envs is not None:
        if len(initial_envs) != episodes:
            raise ValueError("initial_envs length must match population assignments")
        if any(initial.cfg != env.cfg for initial in initial_envs):
            raise ValueError("initial environments must use the collector config")
        if any(initial.board is None or initial.done for initial in initial_envs):
            raise ValueError("initial environments must be reset and non-terminal")

    envs = (
        [JunqiEnv(env.cfg) for _ in range(episodes)]
        if initial_envs is None
        else [initial.clone() for initial in initial_envs]
    )
    if initial_envs is None:
        for index, game_env in enumerate(envs):
            game_env.reset(seed=base_seed + index)
    rngs = [np.random.default_rng(base_seed + index) for index in range(episodes)]
    records = [
        {
            "observations": [],
            "legal_masks": [],
            "actions": [],
            "actors": [],
            "behavior_action_prob": [],
            "behavior_source_prob": [],
            "behavior_destination_prob": [],
            "behavior_source_policy": [],
            "behavior_destination_policy": [],
            "learning_mask": [],
            "combats": [],
            "behavior_entropy": [],
            "behavior_max_probability": [],
            "deployment_supports": [],
            "snapshots": [] if capture_snapshots else None,
        }
        for _ in range(episodes)
    ]

    active = list(range(episodes))
    while active:
        observations = np.stack(
            [envs[index].observe(envs[index].current_player) for index in active]
        )
        masks = np.stack(
            [
                repetition_filtered_mask(envs[index], envs[index].current_player)
                for index in active
            ]
        )
        players = np.asarray(
            [envs[index].current_player for index in active], dtype=np.int64
        )
        eagerness = np.asarray(
            [
                envs[index]._no_combat_count
                / float(
                    max(
                        envs[index].cfg.max_no_combat_moves
                        or envs[index].cfg.max_moves,
                        1,
                    )
                )
                for index in active
            ],
            dtype=np.float32,
        )
        provider_keys = [
            -1
            if int(players[row]) == candidate_players[index]
            else opponent_indices[index]
            for row, index in enumerate(active)
        ]
        probability_batch = np.empty(
            (len(active), env.num_actions), dtype=np.float64
        )
        grouped_rows: dict[int, list[int]] = {}
        for row, key in enumerate(provider_keys):
            grouped_rows.setdefault(key, []).append(row)
        for key, rows in grouped_rows.items():
            provider = candidate_provider if key == -1 else opponent_providers[key]
            selected = np.asarray(rows, dtype=np.int64)
            probability_batch[selected] = _call_provider_batch(
                provider,
                observations[selected],
                masks[selected],
                players[selected],
                eagerness[selected],
            )

        finished: list[int] = []
        for row, index in enumerate(active):
            game_env = envs[index]
            player = int(players[row])
            legal = masks[row]
            provider = (
                candidate_provider
                if provider_keys[row] == -1
                else opponent_providers[provider_keys[row]]
            )
            probabilities = np.where(
                legal, np.maximum(probability_batch[row], 0.0), 0.0
            ).astype(np.float64)
            total = float(probabilities.sum())
            if not np.isfinite(total) or total <= 0.0:
                raise ValueError("population provider returned no finite legal mass")
            probabilities /= total
            action = int(rngs[index].choice(game_env.num_actions, p=probabilities))
            canonical_action = encoding.canonicalize_action(
                action, game_env.cfg, player
            )
            canonical_probabilities = _canonicalize_joint_distribution(
                probabilities, game_env.cfg, player
            )
            source = canonical_action // game_env.cfg.num_cells
            destination = canonical_action % game_env.cfg.num_cells
            (
                source_policy,
                destination_policy,
                source_probability,
                destination_probability,
            ) = _factorized_behavior_policy(
                canonical_probabilities,
                game_env.cfg.num_cells,
                source,
                destination,
            )
            record = records[index]
            if record["snapshots"] is not None:
                record["snapshots"].append(game_env.clone())
            record["observations"].append(
                _canonical_provider_observation(
                    observations[row],
                    game_env.cfg,
                    player,
                    provider,
                    float(eagerness[row]),
                )
            )
            record["legal_masks"].append(
                encoding.canonicalize_mask(legal, game_env.cfg, player)
            )
            record["actions"].append(
                canonical_action
            )
            record["deployment_supports"].append(
                encoding.canonicalize_mask(
                    probabilities > 0.0, game_env.cfg, player
                )
            )
            record["actors"].append(player)
            record["learning_mask"].append(player == candidate_players[index])
            record["behavior_action_prob"].append(float(probabilities[action]))
            record["behavior_source_prob"].append(source_probability)
            record["behavior_destination_prob"].append(destination_probability)
            record["behavior_source_policy"].append(source_policy)
            record["behavior_destination_policy"].append(destination_policy)
            positive = probabilities[probabilities > 0.0]
            record["behavior_entropy"].append(
                float(-(positive * np.log(positive)).sum())
            )
            record["behavior_max_probability"].append(float(probabilities.max()))
            game_env.step(action)
            record["combats"].append(
                bool(
                    game_env.last_move is not None
                    and game_env.last_move.combat is not None
                )
            )
            if game_env.done:
                finished.append(index)
        finished_set = set(finished)
        active = [index for index in active if index not in finished_set]

    trajectories: list[RNADTrajectory] = []
    for index, (game_env, record) in enumerate(zip(envs, records, strict=True)):
        length = len(record["actions"])
        rewards = np.zeros((length, 2), dtype=np.float64)
        if game_env.winner is not None:
            rewards[-1, game_env.winner] = 1.0
            rewards[-1, 1 - game_env.winner] = -1.0
        trajectory = RNADTrajectory(
            observations=np.asarray(record["observations"], dtype=np.float32),
            legal_masks=np.asarray(record["legal_masks"], dtype=bool),
            actions=np.asarray(record["actions"], dtype=np.int64),
            actors=np.asarray(record["actors"], dtype=np.int64),
            behavior_action_prob=np.asarray(
                record["behavior_action_prob"], dtype=np.float64
            ),
            behavior_source_prob=np.asarray(
                record["behavior_source_prob"], dtype=np.float64
            ),
            behavior_destination_prob=np.asarray(
                record["behavior_destination_prob"], dtype=np.float64
            ),
            rewards=rewards,
            combats=np.asarray(record["combats"], dtype=bool),
            behavior_entropy=np.asarray(
                record["behavior_entropy"], dtype=np.float64
            ),
            behavior_max_probability=np.asarray(
                record["behavior_max_probability"], dtype=np.float64
            ),
            deployment_supports=np.asarray(
                record["deployment_supports"], dtype=bool
            ),
            behavior_source_policy=np.asarray(
                record["behavior_source_policy"], dtype=np.float64
            ),
            behavior_destination_policy=np.asarray(
                record["behavior_destination_policy"], dtype=np.float64
            ),
            learning_mask=np.asarray(record["learning_mask"], dtype=bool),
            candidate_player=int(candidate_players[index]),
            opponent_index=int(opponent_indices[index]),
            snapshots=(
                None
                if record["snapshots"] is None
                else tuple(record["snapshots"])
            ),
        )
        trajectory.validate()
        trajectories.append(trajectory)
    return trajectories


def select_decisive_suffix_starts(
    trajectories: list[RNADTrajectory],
    *,
    horizon: int,
    count: int,
    seed: int,
) -> list[JunqiEnv]:
    """Sample exact states up to ``horizon`` actions before decisive terminals."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if count < 0:
        raise ValueError("count cannot be negative")
    if count == 0:
        return []
    decisive = [
        trajectory
        for trajectory in trajectories
        if np.any(trajectory.rewards) and trajectory.snapshots is not None
    ]
    if not decisive:
        return []
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(decisive), size=count, replace=len(decisive) < count)
    starts: list[JunqiEnv] = []
    for trajectory_index in np.asarray(chosen).reshape(-1):
        trajectory = decisive[int(trajectory_index)]
        assert trajectory.snapshots is not None
        start_index = max(0, trajectory.length - horizon)
        starts.append(trajectory.snapshots[start_index].clone())
    return starts


def select_outcome_stratified_batch(
    trajectories: list[RNADTrajectory],
    *,
    batch_size: int,
    decisive_quota: int,
    seed: int,
) -> list[RNADTrajectory]:
    """Select a deterministic recent-policy curriculum with more terminal games."""
    if batch_size <= 0 or batch_size > len(trajectories):
        raise ValueError("batch_size must be in [1, len(trajectories)]")
    if not 0 <= decisive_quota <= batch_size:
        raise ValueError("decisive_quota must be in [0, batch_size]")
    decisive = [trajectory for trajectory in trajectories if np.any(trajectory.rewards)]
    draws = [trajectory for trajectory in trajectories if not np.any(trajectory.rewards)]
    rng = np.random.default_rng(seed)
    rng.shuffle(decisive)
    rng.shuffle(draws)

    selected = decisive[:decisive_quota]
    selected_ids = {id(trajectory) for trajectory in selected}
    remaining = [
        trajectory
        for trajectory in draws + decisive
        if id(trajectory) not in selected_ids
    ]
    selected.extend(remaining[: batch_size - len(selected)])
    if len(selected) != batch_size:
        raise RuntimeError("could not fill outcome-stratified batch")
    return selected


def select_population_balanced_batch(
    trajectories: list[RNADTrajectory],
    *,
    batch_size: int,
    opponent_count: int,
    seed: int,
) -> list[RNADTrajectory]:
    """Select equal counts for every frozen opponent and candidate seat."""
    if opponent_count <= 0:
        raise ValueError("opponent_count must be positive")
    strata = 2 * opponent_count
    if batch_size <= 0 or batch_size % strata != 0:
        raise ValueError("population batch size must be divisible by opponent-seat strata")
    quota = batch_size // strata
    grouped: dict[tuple[int, int], list[RNADTrajectory]] = {
        (opponent, player): []
        for opponent in range(opponent_count)
        for player in (0, 1)
    }
    for trajectory in trajectories:
        if trajectory.opponent_index is None or trajectory.candidate_player is None:
            raise ValueError("population selection requires trajectory assignments")
        key = (trajectory.opponent_index, trajectory.candidate_player)
        if key not in grouped:
            raise ValueError("trajectory assignment is outside the declared population")
        grouped[key].append(trajectory)
    rng = np.random.default_rng(seed)
    selected: list[RNADTrajectory] = []
    for key in sorted(grouped):
        group = grouped[key]
        if len(group) < quota:
            raise ValueError(f"population stratum {key} has fewer than {quota} games")
        order = rng.permutation(len(group))[:quota]
        selected.extend(group[int(index)] for index in order)
    rng.shuffle(selected)
    return selected
