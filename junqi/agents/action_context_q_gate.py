"""Recovered gate conditioned on the exact student and teacher candidates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..game import encoding
from ..game.config import GameConfig
from ..train.rnad_matchup_iql import (
    ActionContextBinaryQNet,
    action_context_scalars,
)
from ..train.rnad_teacher_ppo import _canonical_deployment_state
from .base import Agent
from .deployment_policy import (
    eagerness_ratio,
    prepare_deployment_distribution,
    repetition_filtered_mask,
)
from .rnad_network import RNaDPolicyValueNet, RNaDProbabilityProvider


@dataclass(frozen=True)
class ActionContextQDecision:
    use_teacher: bool
    mean_delta: float
    uncertainty: float
    positive_votes: int


class ActionContextQEnsemble:
    def __init__(
        self,
        members: list[ActionContextBinaryQNet],
        thresholds: list[float],
        *,
        minimum_votes: int,
        minimum_timestep: int,
        timestep_scale: float,
    ) -> None:
        if not members or len(members) != len(thresholds):
            raise ValueError("action-context Q member/threshold mismatch")
        if not 1 <= minimum_votes <= len(members):
            raise ValueError("action-context Q minimum votes out of range")
        if minimum_timestep < 0 or timestep_scale <= 0.0:
            raise ValueError("action-context Q timestep settings are invalid")
        self.members = [member.eval() for member in members]
        self.thresholds = torch.as_tensor(thresholds, dtype=torch.float32)
        self.minimum_votes = int(minimum_votes)
        self.minimum_timestep = int(minimum_timestep)
        self.timestep_scale = float(timestep_scale)

    @torch.no_grad()
    def decide(
        self,
        features: torch.Tensor,
        student_actions: torch.Tensor,
        teacher_actions: torch.Tensor,
        context: torch.Tensor,
    ) -> list[ActionContextQDecision]:
        deltas = []
        for member in self.members:
            q1, q2 = member(
                features, student_actions, teacher_actions, context
            )
            q = torch.minimum(q1, q2)
            deltas.append(q[:, 1] - q[:, 0])
        stacked = torch.stack(deltas, dim=0)
        thresholds = self.thresholds.to(stacked.device)[:, None]
        votes = stacked >= thresholds
        decisions = []
        for column in range(stacked.shape[1]):
            values = stacked[:, column]
            positive_votes = int(votes[:, column].sum())
            decisions.append(
                ActionContextQDecision(
                    use_teacher=positive_votes >= self.minimum_votes,
                    mean_delta=float(values.mean()),
                    uncertainty=float(values.std(unbiased=False)),
                    positive_votes=positive_votes,
                )
            )
        return decisions


def load_action_context_q_gate_checkpoint(
    path: str | Path,
    cfg: GameConfig,
    *,
    device: str = "cpu",
) -> tuple[ActionContextQEnsemble, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format") != "rnad-v4-action-context-fqi-v1":
        raise ValueError(f"unsupported action-context Q checkpoint: {path}")
    if checkpoint.get("status") != "holdout_confirmed":
        raise ValueError("action-context Q checkpoint lacks independent confirmation")
    members = []
    for state in checkpoint["member_states"]:
        member = ActionContextBinaryQNet(
            cfg, **checkpoint["network_kwargs"]
        ).to(device)
        member.load_state_dict(state)
        members.append(member)
    ensemble = ActionContextQEnsemble(
        members,
        [float(record["threshold"]) for record in checkpoint["members"]],
        minimum_votes=int(checkpoint["minimum_votes"]),
        minimum_timestep=int(checkpoint["minimum_timestep"]),
        timestep_scale=float(checkpoint["timestep_scale"]),
    )
    return ensemble, checkpoint


class ActionContextRecoveredGateAgent(Agent):
    def __init__(
        self,
        network: RNaDPolicyValueNet,
        cfg: GameConfig,
        teacher: Agent,
        gate: ActionContextQEnsemble,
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
        self.decisions = 0
        self.phase_bypasses = 0
        self.teacher_unavailable = 0
        self.same_candidates = 0
        self.gate_eligible = 0
        self.gate_selected = 0
        self.teacher_overrides = 0

    def _teacher_proposal(self, env, player: int) -> int:
        rank_actions = getattr(self.teacher, "rank_actions", None)
        if rank_actions is None:
            return int(self.teacher.act(env, player))
        ranked = rank_actions(env, player, limit=1)
        if ranked:
            return int(ranked[0][1])
        fallback = getattr(self.teacher, "fallback_action", None)
        if fallback is not None:
            return int(fallback(env, player))
        return int(self.teacher.act(env, player))

    @torch.no_grad()
    def _gate_decision(
        self,
        env,
        player: int,
        student_action: int,
        teacher_action: int,
        student_probability: float,
    ) -> ActionContextQDecision:
        canonical_observation, _canonical_legal = _canonical_deployment_state(
            env, player, self.eagerness_alpha
        )
        canonical_student = encoding.canonicalize_action(
            student_action, self.cfg, player
        )
        canonical_teacher = encoding.canonicalize_action(
            teacher_action, self.cfg, player
        )
        device = next(self.network.parameters()).device
        features = self.network.encode(
            torch.as_tensor(canonical_observation, device=device).unsqueeze(0)
        )
        context = action_context_scalars(
            np.asarray([env.move_count // 2]),
            np.asarray([player]),
            np.asarray([student_probability]),
            timestep_scale=self.gate.timestep_scale,
        )
        return self.gate.decide(
            features,
            torch.as_tensor([canonical_student], dtype=torch.long, device=device),
            torch.as_tensor([canonical_teacher], dtype=torch.long, device=device),
            torch.as_tensor(context, dtype=torch.float32, device=device),
        )[0]

    def act(self, env, player: int) -> int:
        self.decisions += 1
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
        student_action = int(self._rng.choice(self.cfg.num_actions, p=deployed))
        timestep = env.move_count // 2
        if timestep < self.gate.minimum_timestep:
            self.phase_bypasses += 1
            return student_action

        teacher_action = self._teacher_proposal(env, player)
        canonical_teacher = encoding.canonicalize_action(
            teacher_action, self.cfg, player
        )
        canonical_legal = encoding.canonicalize_mask(legal, self.cfg, player)
        if not canonical_legal[canonical_teacher]:
            self.teacher_unavailable += 1
            return student_action
        if teacher_action == student_action:
            self.same_candidates += 1
            return student_action

        self.gate_eligible += 1
        decision = self._gate_decision(
            env,
            player,
            student_action,
            teacher_action,
            float(deployed[student_action]),
        )
        if decision.use_teacher:
            self.gate_selected += 1
            self.teacher_overrides += 1
            return teacher_action
        return student_action
