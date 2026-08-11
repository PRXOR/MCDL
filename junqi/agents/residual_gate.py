"""Uncertainty-aware gate between a frozen R-NaD policy and search teacher."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..game import encoding
from ..game.config import GameConfig
from .base import Agent
from .deployment_policy import (
    eagerness_ratio,
    prepare_deployment_distribution,
    repetition_filtered_mask,
)
from .rnad_network import (
    RNaDPolicyValueNet,
    RNaDProbabilityProvider,
    factorized_policy_components,
)


class ResidualGateMember(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features).squeeze(-1)


@dataclass(frozen=True)
class ResidualGateDecision:
    use_teacher: bool
    mean_advantage: float
    uncertainty: float
    positive_fraction: float


@dataclass(frozen=True)
class ResidualGateActionInfo:
    deployed_distribution: np.ndarray
    student_action: int
    teacher_action: int | None
    decision: ResidualGateDecision | None


def residual_gate_feature_dim(network: RNaDPolicyValueNet) -> int:
    torso_channels = int(network.torso.stem[0].out_channels)
    return 5 * torso_channels + 14


@torch.no_grad()
def extract_residual_gate_features(
    network: RNaDPolicyValueNet,
    observations: torch.Tensor,
    legal_masks: torch.Tensor,
    teacher_actions: torch.Tensor,
    student_actions: torch.Tensor,
) -> torch.Tensor:
    """Extract ordered teacher/student action features in canonical orientation."""
    cfg = network.cfg
    features = network.encode(observations)
    output = network.heads_from_features(features)
    _source, _destination, joint = factorized_policy_components(
        output, legal_masks
    )
    spatial = features.flatten(2).transpose(1, 2)
    pooled = features.mean(dim=(2, 3))
    teacher_source = teacher_actions // cfg.num_cells
    teacher_destination = teacher_actions % cfg.num_cells
    student_source = student_actions // cfg.num_cells
    student_destination = student_actions % cfg.num_cells
    rows = torch.arange(len(observations), device=observations.device)

    teacher_probability = joint[rows, teacher_actions].clamp_min(1.0e-12)
    student_probability = joint[rows, student_actions].clamp_min(1.0e-12)
    coordinate_scale = torch.tensor(
        [
            max(cfg.height - 1, 1),
            max(cfg.width - 1, 1),
            max(cfg.height - 1, 1),
            max(cfg.width - 1, 1),
        ],
        dtype=features.dtype,
        device=features.device,
    )

    def coordinates(actions: torch.Tensor) -> torch.Tensor:
        source = actions // cfg.num_cells
        destination = actions % cfg.num_cells
        values = torch.stack(
            [
                source // cfg.width,
                source % cfg.width,
                destination // cfg.width,
                destination % cfg.width,
            ],
            dim=-1,
        ).to(features.dtype)
        return values / coordinate_scale

    scalars = torch.stack(
        [
            torch.log(teacher_probability),
            torch.log(student_probability),
            torch.log(teacher_probability) - torch.log(student_probability),
            output.value,
            output.destination_values[rows, teacher_source],
            output.destination_values[rows, student_source],
        ],
        dim=-1,
    )
    return torch.cat(
        [
            pooled,
            spatial[rows, teacher_source],
            spatial[rows, teacher_destination],
            spatial[rows, student_source],
            spatial[rows, student_destination],
            scalars,
            coordinates(teacher_actions),
            coordinates(student_actions),
        ],
        dim=-1,
    )


class ResidualGateEnsemble:
    def __init__(
        self,
        members: list[ResidualGateMember],
        *,
        feature_mean: torch.Tensor,
        feature_std: torch.Tensor,
        decision_margin: float,
        max_uncertainty: float,
        min_positive_fraction: float,
        device: str = "cpu",
    ) -> None:
        if not members:
            raise ValueError("residual gate ensemble requires members")
        self.device = torch.device(device)
        self.members = [member.to(self.device).eval() for member in members]
        self.feature_mean = feature_mean.to(self.device)
        self.feature_std = feature_std.to(self.device)
        self.decision_margin = float(decision_margin)
        self.max_uncertainty = float(max_uncertainty)
        self.min_positive_fraction = float(min_positive_fraction)

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = (
            features.to(self.device) - self.feature_mean
        ) / self.feature_std.clamp_min(1.0e-6)
        predictions = torch.stack(
            [member(normalized) for member in self.members], dim=0
        )
        return (
            predictions.mean(dim=0),
            predictions.std(dim=0, unbiased=False),
            (predictions > 0.0).float().mean(dim=0),
        )

    def decide(self, features: torch.Tensor) -> list[ResidualGateDecision]:
        means, uncertainties, positive_fractions = self.predict(features)
        decisions = []
        for mean, uncertainty, positive_fraction in zip(
            means, uncertainties, positive_fractions, strict=True
        ):
            use_teacher = bool(
                float(mean) >= self.decision_margin
                and float(uncertainty) <= self.max_uncertainty
                and float(positive_fraction) >= self.min_positive_fraction
            )
            decisions.append(
                ResidualGateDecision(
                    use_teacher=use_teacher,
                    mean_advantage=float(mean),
                    uncertainty=float(uncertainty),
                    positive_fraction=float(positive_fraction),
                )
            )
        return decisions


def load_residual_gate_checkpoint(
    path: str | Path, *, device: str = "cpu"
) -> tuple[ResidualGateEnsemble, dict]:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if checkpoint.get("format") != "rnad-v4-residual-gate-v1":
        raise ValueError(f"not an R-NaD residual gate checkpoint: {path}")
    feature_dim = int(checkpoint["feature_dim"])
    hidden_dim = int(checkpoint["hidden_dim"])
    members = []
    for state in checkpoint["members"]:
        member = ResidualGateMember(feature_dim, hidden_dim)
        member.load_state_dict(state)
        members.append(member)
    ensemble = ResidualGateEnsemble(
        members,
        feature_mean=checkpoint["feature_mean"],
        feature_std=checkpoint["feature_std"],
        decision_margin=float(checkpoint["decision_margin"]),
        max_uncertainty=float(checkpoint["max_uncertainty"]),
        min_positive_fraction=float(checkpoint["min_positive_fraction"]),
        device=device,
    )
    return ensemble, checkpoint


class ResidualGateAgent(Agent):
    """Search override that fails closed to the unchanged active deployment policy."""

    def __init__(
        self,
        network: RNaDPolicyValueNet,
        cfg: GameConfig,
        teacher: Agent,
        gate: ResidualGateEnsemble,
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
        self.provider = RNaDProbabilityProvider(network, cfg, device=str(next(network.parameters()).device))
        self.threshold = float(threshold)
        self.bins = int(bins)
        self.eagerness_alpha = float(eagerness_alpha)
        self._rng = np.random.default_rng(seed)
        self.teacher_overrides = 0
        self.fallbacks = 0

    def analyze(self, env, player: int) -> ResidualGateActionInfo:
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
        student_action = int(np.argmax(deployed))
        ranked = self.teacher.rank_actions(
            env, player, limit=int(getattr(self.teacher, "top_k", 4))
        )
        if not ranked or int(ranked[0][1]) == student_action:
            return ResidualGateActionInfo(
                deployed_distribution=deployed,
                student_action=student_action,
                teacher_action=(None if not ranked else int(ranked[0][1])),
                decision=None,
            )
        teacher_action = int(ranked[0][1])
        observation = env.observe(player).copy()
        canonical_observation = encoding.canonicalize_observation(
            observation, self.cfg, player
        )
        canonical_legal = encoding.canonicalize_mask(
            env.legal_mask(player), self.cfg, player
        )
        canonical_teacher = encoding.canonicalize_action(
            teacher_action, self.cfg, player
        )
        canonical_student = encoding.canonicalize_action(
            student_action, self.cfg, player
        )
        device = next(self.network.parameters()).device
        with torch.no_grad():
            features = extract_residual_gate_features(
                self.network,
                torch.as_tensor(canonical_observation, device=device).unsqueeze(0),
                torch.as_tensor(
                    canonical_legal.reshape(1, self.cfg.num_cells, self.cfg.num_cells),
                    dtype=torch.bool,
                    device=device,
                ),
                torch.as_tensor([canonical_teacher], dtype=torch.long, device=device),
                torch.as_tensor([canonical_student], dtype=torch.long, device=device),
            )
        return ResidualGateActionInfo(
            deployed_distribution=deployed,
            student_action=student_action,
            teacher_action=teacher_action,
            decision=self.gate.decide(features)[0],
        )

    def act(self, env, player: int) -> int:
        info = self.analyze(env, player)
        if info.decision is not None and info.decision.use_teacher:
            self.teacher_overrides += 1
            assert info.teacher_action is not None
            return info.teacher_action
        self.fallbacks += 1
        return int(
            self._rng.choice(
                self.cfg.num_actions, p=info.deployed_distribution
            )
        )
