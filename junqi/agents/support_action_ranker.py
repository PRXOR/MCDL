"""Frozen-backbone action reranking inside an exact deployment support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..game import encoding
from ..game.config import GameConfig
from ..train.rnad_teacher_ppo import _canonical_deployment_state
from .base import Agent
from .deployment_policy import DeploymentPolicyAgent
from .rnad_network import RNaDPolicyValueNet, RNaDProbabilityProvider, ResidualBlock


class SupportActionRanker(nn.Module):
    """Score deployable actions from frozen spatial policy features."""

    def __init__(
        self,
        cfg: GameConfig,
        *,
        input_channels: int,
        hidden_channels: int = 64,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        if input_channels <= 0 or hidden_channels <= 0 or blocks <= 0:
            raise ValueError("support ranker dimensions must be positive")
        self.cfg = cfg
        self.input_channels = int(input_channels)
        self.hidden_channels = int(hidden_channels)
        self.blocks = int(blocks)
        self.trunk = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 1),
            nn.GELU(),
            *[ResidualBlock(hidden_channels) for _ in range(blocks)],
        )
        self.score_head = nn.Sequential(
            nn.Linear(4 * hidden_channels + 7, 2 * hidden_channels),
            nn.GELU(),
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 1),
        )
        nn.init.zeros_(self.score_head[-1].weight)
        nn.init.zeros_(self.score_head[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        actions: torch.Tensor,
        base_probabilities: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1] != self.input_channels:
            raise ValueError("support ranker features have the wrong shape")
        if actions.ndim != 2 or actions.shape[0] != len(features):
            raise ValueError("support ranker actions must have shape [batch, support]")
        if base_probabilities.shape != actions.shape or support_mask.shape != actions.shape:
            raise ValueError("support ranker candidate arrays must share a shape")
        if bool((~support_mask.to(torch.bool).any(dim=-1)).any()):
            raise ValueError("every support ranker row needs a candidate")

        valid = support_mask.to(dtype=torch.bool)
        safe_actions = actions.clamp(min=0, max=self.cfg.num_actions - 1)
        spatial_map = self.trunk(features)
        pooled = torch.cat(
            [spatial_map.mean(dim=(2, 3)), spatial_map.amax(dim=(2, 3))], dim=-1
        )
        spatial = spatial_map.flatten(2).transpose(1, 2)
        source = torch.div(safe_actions, self.cfg.num_cells, rounding_mode="floor")
        destination = safe_actions % self.cfg.num_cells
        rows = torch.arange(len(features), device=features.device)[:, None]
        source_features = spatial[rows, source]
        destination_features = spatial[rows, destination]

        source_row = torch.div(source, self.cfg.width, rounding_mode="floor")
        source_col = source % self.cfg.width
        destination_row = torch.div(
            destination, self.cfg.width, rounding_mode="floor"
        )
        destination_col = destination % self.cfg.width
        coordinates = torch.stack(
            [
                source_row / max(self.cfg.height - 1, 1),
                source_col / max(self.cfg.width - 1, 1),
                destination_row / max(self.cfg.height - 1, 1),
                destination_col / max(self.cfg.width - 1, 1),
                (destination_row - source_row) / max(self.cfg.height - 1, 1),
                (destination_col - source_col) / max(self.cfg.width - 1, 1),
            ],
            dim=-1,
        ).to(dtype=spatial.dtype)
        normalized_log_probability = (
            torch.log(base_probabilities.clamp_min(1.0e-12)).clamp(min=-12.0)
            / 12.0
        ).unsqueeze(-1)
        expanded_pool = pooled[:, None, :].expand(-1, actions.shape[1], -1)
        inputs = torch.cat(
            [
                expanded_pool,
                source_features,
                destination_features,
                coordinates,
                normalized_log_probability,
            ],
            dim=-1,
        )
        scores = self.score_head(inputs).squeeze(-1)
        return torch.where(valid, scores, torch.zeros_like(scores))


def rerank_support_probabilities(
    base_probabilities: torch.Tensor,
    scores: torch.Tensor,
    support_mask: torch.Tensor,
    *,
    residual_scale: float,
) -> torch.Tensor:
    """Apply a score residual while preserving the exact input support."""
    if residual_scale < 0.0:
        raise ValueError("support ranker residual scale must be non-negative")
    if base_probabilities.shape != scores.shape or scores.shape != support_mask.shape:
        raise ValueError("support reranking arrays must share a shape")
    support = support_mask.to(dtype=torch.bool)
    if bool((~support.any(dim=-1)).any()):
        raise ValueError("support reranking contains an empty row")
    logits = torch.log(base_probabilities.clamp_min(1.0e-12))
    logits = logits + float(residual_scale) * scores
    logits = logits.masked_fill(~support, torch.finfo(logits.dtype).min)
    probabilities = torch.softmax(logits, dim=-1)
    return probabilities * support.to(probabilities.dtype)


def support_pairwise_ranking_loss(
    scores: torch.Tensor,
    target_ranks: torch.Tensor,
    support_mask: torch.Tensor,
    row_weights: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pairwise logistic ranking over search-labelled support candidates."""
    if scores.shape != target_ranks.shape or scores.shape != support_mask.shape:
        raise ValueError("support ranking tensors must share a shape")
    if row_weights.shape != (len(scores),):
        raise ValueError("support ranking row weights have the wrong shape")
    labelled = support_mask.to(torch.bool) & (target_ranks >= 0)
    better = target_ranks.unsqueeze(2) < target_ranks.unsqueeze(1)
    pairs = labelled.unsqueeze(2) & labelled.unsqueeze(1) & better
    pair_count = pairs.sum(dim=(1, 2))
    eligible = pair_count > 0
    if not bool(eligible.any()):
        raise ValueError("support ranking batch has no labelled action pair")
    score_margin = scores.unsqueeze(2) - scores.unsqueeze(1)
    per_pair = torch.nn.functional.softplus(-score_margin)
    per_row = (per_pair * pairs).sum(dim=(1, 2)) / pair_count.clamp_min(1)
    weights = row_weights.clamp_min(0.0) * eligible.to(row_weights.dtype)
    denominator = weights.sum().clamp_min(1.0e-12)
    loss = (weights * per_row).sum() / denominator
    with torch.no_grad():
        correct = ((score_margin > 0.0) & pairs).sum(dim=(1, 2))
        accuracy = (
            weights * (correct / pair_count.clamp_min(1)).to(weights.dtype)
        ).sum() / denominator
        mean_pairs = (weights * pair_count.to(weights.dtype)).sum() / denominator
    return loss, {
        "pair_accuracy": accuracy,
        "pairs_per_eligible_row": mean_pairs,
        "eligible_row_rate": eligible.to(torch.float32).mean(),
    }


def load_support_action_ranker(
    path: str | Path,
    cfg: GameConfig,
    *,
    device: str = "cpu",
) -> tuple[SupportActionRanker, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format") != "rnad-v4-support-action-ranker-v1":
        raise ValueError(f"unsupported support action ranker checkpoint: {path}")
    if checkpoint.get("status") != "validation_calibrated":
        raise ValueError("support action ranker is not validation calibrated")
    ranker = SupportActionRanker(cfg, **checkpoint["network_kwargs"]).to(device)
    ranker.load_state_dict(checkpoint["ranker"])
    return ranker.eval(), checkpoint


@dataclass(frozen=True)
class SupportRerankDecision:
    support_size: int
    forward_kl: float
    top1_changed: bool


class SupportRerankAgent(Agent):
    """Sample a learned residual distribution without runtime search."""

    def __init__(
        self,
        backbone: RNaDPolicyValueNet,
        cfg: GameConfig,
        ranker: SupportActionRanker,
        *,
        threshold: float,
        bins: int,
        eagerness_alpha: float,
        residual_scale: float,
        seed: int,
    ) -> None:
        self.backbone = backbone.eval()
        self.cfg = cfg
        self.ranker = ranker.eval()
        self.residual_scale = float(residual_scale)
        self.eagerness_alpha = float(eagerness_alpha)
        self._rng = np.random.default_rng(seed)
        provider = RNaDProbabilityProvider(
            backbone, cfg, device=str(next(backbone.parameters()).device)
        )
        self.base_agent = DeploymentPolicyAgent(
            provider,
            threshold=threshold,
            bins=bins,
            policy_mode="budgeted",
            eagerness_alpha=eagerness_alpha,
            seed=seed,
        )
        self.decisions = 0
        self.support_sum = 0
        self.forward_kl_sum = 0.0
        self.top1_changes = 0

    @torch.no_grad()
    def distribution(self, env, player: int) -> tuple[np.ndarray, SupportRerankDecision]:
        base = self.base_agent.distribution(env, player)
        absolute_actions = np.flatnonzero(base > 0.0)
        if len(absolute_actions) == 0:
            raise RuntimeError("base deployment produced empty support")
        canonical_actions = np.asarray(
            [
                encoding.canonicalize_action(int(action), self.cfg, player)
                for action in absolute_actions
            ],
            dtype=np.int64,
        )
        observation, _legal = _canonical_deployment_state(
            env, player, self.eagerness_alpha
        )
        device = next(self.backbone.parameters()).device
        features = self.backbone.encode(
            torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        )
        actions = torch.as_tensor(canonical_actions, device=device).unsqueeze(0)
        probabilities = torch.as_tensor(
            base[absolute_actions], dtype=torch.float32, device=device
        ).unsqueeze(0)
        support = torch.ones_like(actions, dtype=torch.bool)
        scores = self.ranker(features, actions, probabilities, support)
        reranked = rerank_support_probabilities(
            probabilities,
            scores,
            support,
            residual_scale=self.residual_scale,
        )[0].cpu().numpy()
        result = np.zeros_like(base)
        result[absolute_actions] = reranked
        result /= float(result.sum())
        deployed = result[absolute_actions]
        forward_kl = float(
            np.sum(
                base[absolute_actions]
                * (
                    np.log(np.maximum(base[absolute_actions], 1.0e-12))
                    - np.log(np.maximum(deployed, 1.0e-12))
                )
            )
        )
        decision = SupportRerankDecision(
            support_size=len(absolute_actions),
            forward_kl=forward_kl,
            top1_changed=(
                int(absolute_actions[np.argmax(base[absolute_actions])])
                != int(absolute_actions[np.argmax(deployed)])
            ),
        )
        return result, decision

    def act(self, env, player: int) -> int:
        distribution, decision = self.distribution(env, player)
        self.decisions += 1
        self.support_sum += decision.support_size
        self.forward_kl_sum += decision.forward_kl
        self.top1_changes += int(decision.top1_changed)
        return int(self._rng.choice(self.cfg.num_actions, p=distribution))
