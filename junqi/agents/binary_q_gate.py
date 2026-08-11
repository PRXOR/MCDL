"""Dynamic student/recovered gate learned by binary fitted Q iteration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
from ..train.rnad_matchup_iql import BinaryTreatmentQNet


@dataclass(frozen=True)
class BinaryQGateDecision:
    use_teacher: bool
    mean_delta: float
    uncertainty: float
    positive_votes: int


class BinaryTreatmentQEnsemble:
    def __init__(
        self,
        members: list[BinaryTreatmentQNet],
        thresholds: list[float],
        *,
        minimum_votes: int,
        timestep_scale: float,
    ) -> None:
        if not members or len(members) != len(thresholds):
            raise ValueError("binary Q gate member/threshold mismatch")
        if not 1 <= minimum_votes <= len(members):
            raise ValueError("binary Q gate minimum votes out of range")
        self.members = [member.eval() for member in members]
        self.thresholds = torch.as_tensor(thresholds, dtype=torch.float32)
        self.minimum_votes = int(minimum_votes)
        self.timestep_scale = float(timestep_scale)

    @torch.no_grad()
    def decide(
        self, features: torch.Tensor, context: torch.Tensor
    ) -> list[BinaryQGateDecision]:
        deltas = []
        for member in self.members:
            q1, q2 = member(features, context)
            q_values = torch.minimum(q1, q2)
            deltas.append(q_values[:, 1] - q_values[:, 0])
        stacked = torch.stack(deltas, dim=0)
        thresholds = self.thresholds.to(stacked.device)[:, None]
        votes = stacked >= thresholds
        decisions = []
        for column in range(stacked.shape[1]):
            values = stacked[:, column]
            positive_votes = int(votes[:, column].sum())
            decisions.append(
                BinaryQGateDecision(
                    use_teacher=positive_votes >= self.minimum_votes,
                    mean_delta=float(values.mean()),
                    uncertainty=float(values.std(unbiased=False)),
                    positive_votes=positive_votes,
                )
            )
        return decisions


def load_binary_q_gate_checkpoint(
    path: str | Path,
    cfg: GameConfig,
    *,
    device: str = "cpu",
) -> tuple[BinaryTreatmentQEnsemble, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format") != "rnad-v4-binary-treatment-fqi-v1":
        raise ValueError(f"unsupported binary Q gate checkpoint: {path}")
    kwargs = dict(checkpoint["network_kwargs"])
    members = []
    for state in checkpoint["member_states"]:
        member = BinaryTreatmentQNet(cfg, **kwargs).to(device)
        member.load_state_dict(state)
        members.append(member)
    ensemble = BinaryTreatmentQEnsemble(
        members,
        [float(record["threshold"]) for record in checkpoint["members"]],
        minimum_votes=int(checkpoint["minimum_votes"]),
        timestep_scale=float(checkpoint["timestep_scale"]),
    )
    return ensemble, checkpoint


class BinaryQRecoveredGateAgent(Agent):
    def __init__(
        self,
        network: RNaDPolicyValueNet,
        cfg: GameConfig,
        teacher: Agent,
        gate: BinaryTreatmentQEnsemble,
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
    def _decision(self, env, player: int, eagerness: float) -> BinaryQGateDecision:
        observation = env.observe(player).copy()
        planes = observation.reshape(encoding.obs_shape(self.cfg))
        no_combat_plane = encoding.no_combat_progress_plane(self.cfg)
        planes[no_combat_plane, :, :] = eagerness
        canonical = encoding.canonicalize_observation(observation, self.cfg, player)
        device = next(self.network.parameters()).device
        features = self.network.encode(
            torch.as_tensor(canonical, device=device).unsqueeze(0)
        )
        context = torch.as_tensor(
            [[env.move_count // 2 / self.gate.timestep_scale, player]],
            dtype=torch.float32,
            device=device,
        )
        return self.gate.decide(features, context)[0]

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
            action = int(self.teacher.act(env, player))
            if deployed[action] > 0.0:
                self.teacher_overrides += 1
                return action
            self.support_rejections += 1
        self.fallbacks += 1
        return int(self._rng.choice(self.cfg.num_actions, p=deployed))
