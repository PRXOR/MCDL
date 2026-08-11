"""Runtime binary PPO controller over student and recovered candidates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..game import encoding
from ..game.config import GameConfig
from ..train.action_context_ppo import ActionContextMetaController
from ..train.rnad_matchup_iql import action_context_scalars
from ..train.rnad_teacher_ppo import _canonical_deployment_state
from .base import Agent
from .deployment_policy import (
    eagerness_ratio,
    prepare_deployment_distribution,
    repetition_filtered_mask,
)
from .rnad_network import RNaDPolicyValueNet, RNaDProbabilityProvider


def load_action_context_meta_controller(
    path: str | Path,
    cfg: GameConfig,
    *,
    device: str = "cpu",
) -> tuple[ActionContextMetaController, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format") != "rnad-v4-action-context-meta-ppo-v1":
        raise ValueError(f"unsupported action-context meta-controller: {path}")
    if checkpoint.get("status") != "on_policy_trained":
        raise ValueError("meta-controller checkpoint is not trained")
    controller = ActionContextMetaController(
        cfg, **checkpoint["network_kwargs"]
    ).to(device)
    controller.load_state_dict(checkpoint["controller"])
    return controller.eval(), checkpoint


class ActionContextMetaControllerAgent(Agent):
    def __init__(
        self,
        backbone: RNaDPolicyValueNet,
        cfg: GameConfig,
        teacher: Agent,
        controller: ActionContextMetaController,
        metadata: dict,
        *,
        seed: int,
    ) -> None:
        self.backbone = backbone.eval()
        self.cfg = cfg
        self.teacher = teacher
        self.controller = controller.eval()
        self.provider = RNaDProbabilityProvider(
            backbone, cfg, device=str(next(backbone.parameters()).device)
        )
        self.threshold = float(metadata["deployment_threshold"])
        self.bins = int(metadata["deployment_bins"])
        self.eagerness_alpha = float(metadata["eagerness_alpha"])
        self.minimum_timestep = int(metadata["minimum_timestep"])
        self.timestep_scale = float(metadata["timestep_scale"])
        self._rng = np.random.default_rng(seed)
        self.decisions = 0
        self.phase_bypasses = 0
        self.teacher_unavailable = 0
        self.same_candidates = 0
        self.controller_eligible = 0
        self.teacher_treatments = 0
        self.probability_sum = 0.0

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
    def _teacher_probability(
        self,
        env,
        player: int,
        student_action: int,
        teacher_action: int,
        student_probability: float,
    ) -> float:
        observation, _legal = _canonical_deployment_state(
            env, player, self.eagerness_alpha
        )
        canonical_student = encoding.canonicalize_action(
            student_action, self.cfg, player
        )
        canonical_teacher = encoding.canonicalize_action(
            teacher_action, self.cfg, player
        )
        device = next(self.backbone.parameters()).device
        features = self.backbone.encode(
            torch.as_tensor(observation, device=device).unsqueeze(0)
        )
        context = action_context_scalars(
            np.asarray([env.move_count // 2]),
            np.asarray([player]),
            np.asarray([student_probability]),
            timestep_scale=self.timestep_scale,
        )
        logit, _value = self.controller(
            features,
            torch.as_tensor([canonical_student], dtype=torch.long, device=device),
            torch.as_tensor([canonical_teacher], dtype=torch.long, device=device),
            torch.as_tensor(context, dtype=torch.float32, device=device),
        )
        return float(torch.sigmoid(logit).item())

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
        if env.move_count // 2 < self.minimum_timestep:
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
        probability = self._teacher_probability(
            env,
            player,
            student_action,
            teacher_action,
            float(deployed[student_action]),
        )
        self.controller_eligible += 1
        self.probability_sum += probability
        if self._rng.random() < probability:
            self.teacher_treatments += 1
            return teacher_action
        return student_action
