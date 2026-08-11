"""Full-episode R-NaD trajectories sampled from a residual-gate policy."""

from __future__ import annotations

import numpy as np

from ..game import encoding
from ..game.env import JunqiEnv
from .rnad_selfplay import RNADTrajectory


def collect_residual_gate_episode(
    env: JunqiEnv,
    agent,
    *,
    seed: int,
) -> RNADTrajectory:
    """Collect one gate-policy game with exact selected behavior probabilities."""
    if env.cfg.shaping or env.cfg.draw_penalty != 0.0:
        raise ValueError("R-NaD gate rollouts require zero-sum terminal rewards")
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    observations: list[np.ndarray] = []
    legal_masks: list[np.ndarray] = []
    actions: list[int] = []
    actors: list[int] = []
    behavior_action_prob: list[float] = []
    behavior_source_prob: list[float] = []
    behavior_destination_prob: list[float] = []
    combats: list[bool] = []
    behavior_entropy: list[float] = []
    behavior_max_probability: list[float] = []
    deployment_supports: list[np.ndarray] = []

    while not env.done:
        player = env.current_player
        observation = env.observe(player)
        legal = env.legal_mask(player)
        info = agent.analyze(env, player)
        override = bool(
            info.decision is not None and info.decision.use_teacher
        )
        if override:
            if info.teacher_action is None:
                raise RuntimeError("gate override has no teacher action")
            probabilities = np.zeros(env.num_actions, dtype=np.float64)
            probabilities[int(info.teacher_action)] = 1.0
        else:
            probabilities = np.asarray(
                info.deployed_distribution, dtype=np.float64
            ).copy()
        probabilities = np.where(legal, np.maximum(probabilities, 0.0), 0.0)
        total = float(probabilities.sum())
        if total <= 0.0 or not np.isfinite(total):
            raise RuntimeError("gate emitted an invalid behavior distribution")
        probabilities /= total
        action = int(rng.choice(env.num_actions, p=probabilities))
        source = action // env.cfg.num_cells
        source_probability = float(
            probabilities.reshape(env.cfg.num_cells, env.cfg.num_cells)[source].sum()
        )
        destination_probability = float(
            probabilities[action] / source_probability
        )

        observations.append(
            encoding.canonicalize_observation(observation, env.cfg, player)
        )
        legal_masks.append(encoding.canonicalize_mask(legal, env.cfg, player))
        actions.append(encoding.canonicalize_action(action, env.cfg, player))
        deployment_supports.append(
            encoding.canonicalize_mask(probabilities > 0.0, env.cfg, player)
        )
        actors.append(player)
        behavior_action_prob.append(float(probabilities[action]))
        behavior_source_prob.append(source_probability)
        behavior_destination_prob.append(destination_probability)
        positive = probabilities[probabilities > 0.0]
        behavior_entropy.append(float(-(positive * np.log(positive)).sum()))
        behavior_max_probability.append(float(probabilities.max()))
        env.step(action)
        combats.append(
            bool(env.last_move is not None and env.last_move.combat is not None)
        )

    rewards = np.zeros((len(actions), 2), dtype=np.float64)
    if env.winner is not None:
        rewards[-1, env.winner] = 1.0
        rewards[-1, 1 - env.winner] = -1.0
    trajectory = RNADTrajectory(
        observations=np.asarray(observations, dtype=np.float32),
        legal_masks=np.asarray(legal_masks, dtype=bool),
        actions=np.asarray(actions, dtype=np.int64),
        actors=np.asarray(actors, dtype=np.int64),
        behavior_action_prob=np.asarray(behavior_action_prob, dtype=np.float64),
        behavior_source_prob=np.asarray(behavior_source_prob, dtype=np.float64),
        behavior_destination_prob=np.asarray(
            behavior_destination_prob, dtype=np.float64
        ),
        rewards=rewards,
        combats=np.asarray(combats, dtype=bool),
        behavior_entropy=np.asarray(behavior_entropy, dtype=np.float64),
        behavior_max_probability=np.asarray(
            behavior_max_probability, dtype=np.float64
        ),
        deployment_supports=np.asarray(deployment_supports, dtype=bool),
    )
    trajectory.validate()
    return trajectory
