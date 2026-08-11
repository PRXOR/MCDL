"""Causal state gate for selectively invoking recovered belief search."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from ..game import encoding
from ..game.config import GameConfig
from .base import Agent
from .deployment_policy import (
    eagerness_ratio,
    prepare_deployment_distribution,
    repetition_filtered_mask,
)
from .rnad_network import RNaDPolicyValueNet, RNaDProbabilityProvider


def causal_gate_features(
    frozen_features: np.ndarray,
    timesteps: np.ndarray,
    players: np.ndarray,
    *,
    timestep_scale: float,
) -> np.ndarray:
    """Pool frozen spatial features using the deployment artifact contract."""
    features = np.asarray(frozen_features, dtype=np.float32)
    timesteps = np.asarray(timesteps, dtype=np.float32)
    players = np.asarray(players, dtype=np.float32)
    if features.ndim != 4:
        raise ValueError("causal gate expects [batch, channels, height, width]")
    batch = len(features)
    if timesteps.shape != (batch,) or players.shape != (batch,):
        raise ValueError("causal gate timestep/player shape mismatch")
    if timestep_scale <= 0.0:
        raise ValueError("causal gate timestep scale must be positive")
    return np.concatenate(
        [
            features.mean(axis=(2, 3)),
            features.max(axis=(2, 3)),
            (timesteps / timestep_scale)[:, None],
            players[:, None],
        ],
        axis=1,
    ).astype(np.float32)


@dataclass(frozen=True)
class CausalGateDecision:
    use_teacher: bool
    mean_effect: float
    uncertainty: float
    positive_votes: int


class CausalGateEnsemble:
    def __init__(
        self,
        control_models: list,
        teacher_models: list,
        thresholds: list[float],
        *,
        minimum_votes: int,
        timestep_scale: float,
    ) -> None:
        if not control_models or len(control_models) != len(teacher_models):
            raise ValueError("causal gate requires paired nuisance models")
        if len(thresholds) != len(control_models):
            raise ValueError("causal gate threshold/member mismatch")
        if not 1 <= minimum_votes <= len(control_models):
            raise ValueError("causal gate minimum votes out of range")
        self.control_models = control_models
        self.teacher_models = teacher_models
        self.thresholds = np.asarray(thresholds, dtype=np.float64)
        self.minimum_votes = int(minimum_votes)
        self.timestep_scale = float(timestep_scale)

    def effects(self, features: np.ndarray) -> np.ndarray:
        values = []
        for control, teacher in zip(
            self.control_models, self.teacher_models, strict=True
        ):
            values.append(teacher.predict(features) - control.predict(features))
        return np.stack(values, axis=0)

    def decide(self, features: np.ndarray) -> list[CausalGateDecision]:
        effects = self.effects(features)
        votes = effects >= self.thresholds[:, None]
        decisions = []
        for column in range(effects.shape[1]):
            member_values = effects[:, column]
            positive_votes = int(votes[:, column].sum())
            decisions.append(
                CausalGateDecision(
                    use_teacher=positive_votes >= self.minimum_votes,
                    mean_effect=float(member_values.mean()),
                    uncertainty=float(member_values.std()),
                    positive_votes=positive_votes,
                )
            )
        return decisions


def load_causal_gate_artifact(
    path: str | Path,
) -> tuple[CausalGateEnsemble, dict]:
    artifact_dir = Path(path)
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "rnad-v4-causal-recovered-gate-v1":
        raise ValueError(f"unsupported causal gate artifact: {artifact_dir}")
    control_models = []
    teacher_models = []
    for member in manifest["members"]:
        control_models.append(joblib.load(artifact_dir / member["control_model"]))
        teacher_models.append(joblib.load(artifact_dir / member["teacher_model"]))
    ensemble = CausalGateEnsemble(
        control_models,
        teacher_models,
        [float(member["threshold"]) for member in manifest["members"]],
        minimum_votes=int(manifest["minimum_votes"]),
        timestep_scale=float(manifest["feature_contract"]["timestep_scale"]),
    )
    return ensemble, manifest


class CausalRecoveredGateAgent(Agent):
    """Use a randomized-treatment CATE model to gate recovered search."""

    def __init__(
        self,
        network: RNaDPolicyValueNet,
        cfg: GameConfig,
        teacher: Agent,
        gate: CausalGateEnsemble,
        *,
        threshold: float,
        bins: int,
        eagerness_alpha: float,
        seed: int,
    ) -> None:
        self.network = network.eval()
        self.cfg = cfg
        self.teacher = teacher
        self.gate = gate
        self.provider = RNaDProbabilityProvider(
            network, cfg, device=str(next(network.parameters()).device)
        )
        self.threshold = float(threshold)
        self.bins = int(bins)
        self.eagerness_alpha = float(eagerness_alpha)
        self._rng = np.random.default_rng(seed)
        self.gate_selected = 0
        self.teacher_overrides = 0
        self.support_rejections = 0
        self.fallbacks = 0

    @torch.no_grad()
    def _decision(self, env, player: int, eagerness: float) -> CausalGateDecision:
        observation = env.observe(player).copy()
        if self.cfg.belief_version >= 4:
            planes = observation.reshape(encoding.obs_shape(self.cfg))
            no_combat_plane = encoding.no_combat_progress_plane(self.cfg)
            planes[no_combat_plane, :, :] = eagerness
        canonical = encoding.canonicalize_observation(
            observation, self.cfg, player
        )
        device = next(self.network.parameters()).device
        spatial = self.network.encode(
            torch.as_tensor(canonical, device=device).unsqueeze(0)
        ).cpu().numpy()
        features = causal_gate_features(
            spatial,
            np.asarray([env.move_count // 2], dtype=np.float32),
            np.asarray([player], dtype=np.float32),
            timestep_scale=self.gate.timestep_scale,
        )
        return self.gate.decide(features)[0]

    def act(self, env, player: int) -> int:
        legal = repetition_filtered_mask(env, player)
        no_combat_limit = env.cfg.max_no_combat_moves or env.cfg.max_moves
        eagerness = eagerness_ratio(
            env._no_combat_count / float(max(no_combat_limit, 1)),
            self.eagerness_alpha,
        )
        raw = self.provider(
            env.observe(player), legal, player=player, eagerness=eagerness
        )
        deployed = prepare_deployment_distribution(
            raw, legal, threshold=self.threshold, bins=self.bins
        )
        decision = self._decision(env, player, eagerness)
        if decision.use_teacher:
            self.gate_selected += 1
            teacher_action = int(self.teacher.act(env, player))
            if deployed[teacher_action] > 0.0:
                self.teacher_overrides += 1
                return teacher_action
            self.support_rejections += 1
        self.fallbacks += 1
        return int(self._rng.choice(self.cfg.num_actions, p=deployed))
