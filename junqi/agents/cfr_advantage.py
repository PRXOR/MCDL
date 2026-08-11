"""Learned action prior for public-belief CFR candidate abstraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..game import encoding
from ..game.config import GameConfig
from ..train.rnad_teacher_ppo import _canonical_deployment_state
from .base import Agent
from .belief_search import RecoveredBeliefSearchAgent
from .rnad_network import (
    RNaDPolicyValueNet,
    ResidualBlock,
    factorized_policy_components,
)
from .support_action_ranker import SupportActionRanker


class CFRContextRegretNetwork(nn.Module):
    """Predict instantaneous regret from state, action, and live solver context."""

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
            raise ValueError("CFR context regret dimensions must be positive")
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
            nn.Linear(4 * hidden_channels + 11, 2 * hidden_channels),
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
        solver_strategy: torch.Tensor,
        cumulative_regrets: torch.Tensor,
        iteration_fraction: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1] != self.input_channels:
            raise ValueError("CFR context features have the wrong shape")
        if actions.ndim != 2 or actions.shape[0] != len(features):
            raise ValueError("CFR context actions must have shape [batch, support]")
        if not (
            base_probabilities.shape
            == solver_strategy.shape
            == cumulative_regrets.shape
            == support_mask.shape
            == actions.shape
        ):
            raise ValueError("CFR context candidate arrays must share a shape")
        if iteration_fraction.shape != (len(features),):
            raise ValueError("CFR context iteration fractions have the wrong shape")
        valid = support_mask.to(torch.bool)
        if bool((~valid.any(dim=-1)).any()):
            raise ValueError("every CFR context row needs a candidate")
        if bool(
            (
                valid
                & (
                    ~torch.isfinite(cumulative_regrets)
                    | (cumulative_regrets < 0.0)
                )
            ).any()
        ):
            raise ValueError("CFR context cumulative regrets are invalid")
        if bool(((iteration_fraction < 0.0) | (iteration_fraction > 1.0)).any()):
            raise ValueError("CFR context iteration fractions must be in [0, 1]")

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
        base_log_probability = (
            torch.log(base_probabilities.clamp_min(1.0e-12)).clamp(min=-12.0)
            / 12.0
        ).unsqueeze(-1)
        solver_log_probability = (
            torch.log(solver_strategy.clamp_min(1.0e-12)).clamp(min=-12.0) / 12.0
        ).unsqueeze(-1)
        solver_probability = solver_strategy.unsqueeze(-1)
        safe_cumulative_regrets = torch.where(
            valid, cumulative_regrets, torch.zeros_like(cumulative_regrets)
        )
        normalized_cumulative_regret = (
            torch.log1p(safe_cumulative_regrets.clamp_min(0.0)) / 5.0
        ).unsqueeze(-1)
        iteration = iteration_fraction[:, None, None].expand(
            -1, actions.shape[1], -1
        )
        expanded_pool = pooled[:, None, :].expand(-1, actions.shape[1], -1)
        inputs = torch.cat(
            [
                expanded_pool,
                source_features,
                destination_features,
                coordinates,
                base_log_probability,
                solver_probability,
                solver_log_probability,
                normalized_cumulative_regret,
                iteration,
            ],
            dim=-1,
        )
        scores = self.score_head(inputs).squeeze(-1)
        return torch.where(valid, scores, torch.zeros_like(scores))


class CFRContextRootRegretPrior:
    """Convert one learned root update into a conservative CFR+ warm start."""

    def __init__(
        self,
        backbone: RNaDPolicyValueNet,
        network: CFRContextRegretNetwork,
        cfg: GameConfig,
        *,
        eagerness_alpha: float,
        target_scale: float,
        policy_blend: float,
    ) -> None:
        if eagerness_alpha <= 0.0 or target_scale <= 0.0:
            raise ValueError("CFR root regret prior scales must be positive")
        if not 0.0 <= policy_blend <= 1.0:
            raise ValueError("CFR root regret prior blend must be in [0, 1]")
        self.backbone = backbone.eval()
        self.network = network.eval()
        self.cfg = cfg
        self.eagerness_alpha = float(eagerness_alpha)
        self.target_scale = float(target_scale)
        self.policy_blend = float(policy_blend)
        self.last_raw_regrets = np.empty(0, dtype=np.float32)
        self.last_initial_regrets = np.empty(0, dtype=np.float32)

    @torch.no_grad()
    def __call__(
        self,
        env,
        player: int,
        actions: tuple[int, ...],
        cfr_iterations: int,
    ) -> np.ndarray:
        if not actions or cfr_iterations <= 0:
            raise ValueError("CFR root regret prior needs actions and iterations")
        absolute_actions = np.asarray(actions, dtype=np.int64)
        if len(set(absolute_actions.tolist())) != len(absolute_actions):
            raise ValueError("CFR root regret prior actions contain duplicates")
        legal = env.legal_mask(player).astype(bool)
        if np.any(absolute_actions < 0) or np.any(
            absolute_actions >= self.cfg.num_actions
        ):
            raise ValueError("CFR root regret prior action is out of range")
        if not np.all(legal[absolute_actions]):
            raise ValueError("CFR root regret prior action is illegal")

        observation, _filtered_legal = _canonical_deployment_state(
            env, player, self.eagerness_alpha
        )
        canonical_legal = encoding.canonicalize_mask(legal, self.cfg, player)
        canonical_actions = np.asarray(
            [
                encoding.canonicalize_action(int(action), self.cfg, player)
                for action in absolute_actions
            ],
            dtype=np.int64,
        )
        device = next(self.backbone.parameters()).device
        observation_tensor = torch.as_tensor(
            observation, dtype=torch.float32, device=device
        ).unsqueeze(0)
        legal_tensor = torch.as_tensor(
            canonical_legal.reshape(1, self.cfg.num_cells, self.cfg.num_cells),
            dtype=torch.bool,
            device=device,
        )
        features = self.backbone.encode(observation_tensor)
        output = self.backbone.heads_from_features(features)
        _source, _destination, raw_joint = factorized_policy_components(
            output, legal_tensor
        )
        action_tensor = torch.as_tensor(
            canonical_actions, dtype=torch.long, device=device
        ).unsqueeze(0)
        base_probabilities = raw_joint.gather(1, action_tensor)
        support = torch.ones_like(action_tensor, dtype=torch.bool)
        solver_strategy = torch.full_like(
            base_probabilities, 1.0 / len(actions)
        )
        cumulative_regrets = torch.zeros_like(base_probabilities)
        iteration_fraction = torch.as_tensor(
            [1.0 / cfr_iterations], dtype=torch.float32, device=device
        )
        normalized_regrets = self.network(
            features,
            action_tensor,
            base_probabilities,
            solver_strategy,
            cumulative_regrets,
            iteration_fraction,
            support,
        )[0]
        raw_regrets = (
            normalized_regrets.cpu().numpy().astype(np.float64)
            * self.target_scale
        )
        positive = np.maximum(raw_regrets, 0.0)
        mass = float(positive.sum())
        if mass <= 1.0e-12:
            initial_regrets = np.zeros_like(positive)
        else:
            learned_strategy = positive / mass
            uniform = np.full(len(actions), 1.0 / len(actions), dtype=np.float64)
            calibrated_strategy = (
                self.policy_blend * learned_strategy
                + (1.0 - self.policy_blend) * uniform
            )
            initial_regrets = mass * calibrated_strategy
        self.last_raw_regrets = raw_regrets.astype(np.float32)
        self.last_initial_regrets = initial_regrets.astype(np.float32)
        return initial_regrets


class CFRAdvantagePrior(Agent):
    """Rank legal actions by an amortized sampled-CFR advantage model."""

    def __init__(
        self,
        backbone: RNaDPolicyValueNet,
        ranker: SupportActionRanker,
        cfg: GameConfig,
        *,
        eagerness_alpha: float,
    ) -> None:
        self.backbone = backbone.eval()
        self.ranker = ranker.eval()
        self.cfg = cfg
        self.eagerness_alpha = float(eagerness_alpha)
        if self.eagerness_alpha <= 0.0:
            raise ValueError("CFR advantage eagerness alpha must be positive")

    @torch.no_grad()
    def _score_canonical_actions(
        self,
        observation: np.ndarray,
        canonical_legal: np.ndarray,
        canonical_actions: np.ndarray,
    ) -> np.ndarray:
        device = next(self.backbone.parameters()).device
        observation_tensor = torch.as_tensor(
            observation, dtype=torch.float32, device=device
        ).unsqueeze(0)
        legal_tensor = torch.as_tensor(
            canonical_legal.reshape(1, self.cfg.num_cells, self.cfg.num_cells),
            dtype=torch.bool,
            device=device,
        )
        features = self.backbone.encode(observation_tensor)
        output = self.backbone.heads_from_features(features)
        _source, _destination, raw_joint = factorized_policy_components(
            output, legal_tensor
        )
        action_tensor = torch.as_tensor(
            canonical_actions, dtype=torch.long, device=device
        ).unsqueeze(0)
        probabilities = raw_joint[:, action_tensor[0]]
        support = torch.ones_like(action_tensor, dtype=torch.bool)
        scores = self.ranker(
            features, action_tensor, probabilities, support
        )[0].cpu().numpy()
        return scores

    @torch.no_grad()
    def score_actions(
        self, env, player: int, actions: list[int] | tuple[int, ...]
    ) -> np.ndarray:
        """Score a recovered proposal pool without leaving its labelled support."""
        absolute_actions = np.asarray(actions, dtype=np.int64)
        if absolute_actions.ndim != 1 or len(absolute_actions) == 0:
            raise ValueError("CFR advantage proposal pool must be non-empty")
        if len(set(absolute_actions.tolist())) != len(absolute_actions):
            raise ValueError("CFR advantage proposal pool contains duplicates")
        legal = env.legal_mask(player).astype(bool)
        if np.any(absolute_actions < 0) or np.any(absolute_actions >= self.cfg.num_actions):
            raise ValueError("CFR advantage proposal action is out of range")
        if not np.all(legal[absolute_actions]):
            raise ValueError("CFR advantage proposal pool contains an illegal action")
        observation, _filtered_legal = _canonical_deployment_state(
            env, player, self.eagerness_alpha
        )
        canonical_legal = encoding.canonicalize_mask(legal, self.cfg, player)
        canonical_actions = np.asarray(
            [
                encoding.canonicalize_action(int(action), self.cfg, player)
                for action in absolute_actions
            ],
            dtype=np.int64,
        )
        return self._score_canonical_actions(
            observation, canonical_legal, canonical_actions
        )

    @torch.no_grad()
    def rank_actions(
        self, env, player: int, *, limit: int | None = None
    ) -> list[tuple[float, int]]:
        observation, canonical_legal = _canonical_deployment_state(
            env, player, self.eagerness_alpha
        )
        canonical_actions = np.flatnonzero(canonical_legal)
        if len(canonical_actions) == 0:
            absolute = env.legal_actions(player)
            canonical_actions = np.asarray(
                [
                    encoding.canonicalize_action(action, self.cfg, player)
                    for action in absolute
                ],
                dtype=np.int64,
            )
            canonical_legal = np.zeros(self.cfg.num_actions, dtype=bool)
            canonical_legal[canonical_actions] = True
        if len(canonical_actions) == 0:
            return []
        scores = self._score_canonical_actions(
            observation, canonical_legal, canonical_actions
        )
        order = np.argsort(-scores, kind="stable")
        ranked = [
            (
                float(scores[index]),
                encoding.decanonicalize_action(
                    int(canonical_actions[index]), self.cfg, player
                ),
            )
            for index in order
        ]
        if limit is not None and limit > 0:
            ranked = ranked[:limit]
        return ranked

    def act(self, env, player: int) -> int:
        ranked = self.rank_actions(env, player, limit=1)
        if not ranked:
            raise RuntimeError("CFRAdvantagePrior: no legal actions")
        return int(ranked[0][1])


class RecoveredPoolCFRAdvantagePrior(Agent):
    """Compress a wider recovered-search proposal pool with learned CFR regrets."""

    def __init__(
        self,
        prior: CFRAdvantagePrior,
        *,
        pool_multiplier: int = 2,
        search_depth: int = 1,
        search_top_k: int = 8,
        candidate_samples: int = 3,
        learned_slots: int | None = None,
        seed: int | None = None,
    ) -> None:
        if min(pool_multiplier, search_depth, search_top_k, candidate_samples) < 1:
            raise ValueError("recovered CFR proposal dimensions must be positive")
        self.prior = prior
        self.pool_multiplier = int(pool_multiplier)
        if learned_slots is not None and learned_slots < 0:
            raise ValueError("learned CFR proposal slots cannot be negative")
        self.learned_slots = learned_slots
        self._proposal = RecoveredBeliefSearchAgent(
            depth=search_depth,
            top_k=search_top_k,
            samples=candidate_samples,
            min_agreement=0.0,
            min_margin=-1.0,
            time_limit_ms=0,
            tt_size=50_000,
            seed=seed,
        )

    def rank_actions(
        self, env, player: int, *, limit: int | None = None
    ) -> list[tuple[float, int]]:
        if limit is None or limit <= 0:
            raise ValueError("recovered CFR pool compression requires a final limit")
        pool_limit = max(int(limit), int(limit) * self.pool_multiplier)
        proposed = self._proposal.rank_actions(env, player, limit=pool_limit)
        if not proposed:
            proposed = self._proposal._last_unfiltered_ranked[:pool_limit]
        legal = set(env.legal_actions(player))
        actions = list(
            dict.fromkeys(
                int(action)
                for _score, action in proposed
                if int(action) in legal
            )
        )
        if not actions:
            actions = env.legal_actions(player)[:pool_limit]
        if not actions:
            return []
        scores = self.prior.score_actions(env, player, actions)
        learned_order = np.argsort(-scores, kind="stable")
        if self.learned_slots is None:
            selected = learned_order[: int(limit)].tolist()
        else:
            retained = max(int(limit) - self.learned_slots, 0)
            selected = list(range(min(retained, len(actions), int(limit))))
            for index in learned_order:
                index = int(index)
                if index not in selected:
                    selected.append(index)
                if len(selected) >= min(int(limit), len(actions)):
                    break
        return [(float(scores[index]), actions[index]) for index in selected]

    def act(self, env, player: int) -> int:
        ranked = self.rank_actions(env, player, limit=1)
        if not ranked:
            raise RuntimeError("RecoveredPoolCFRAdvantagePrior: no legal actions")
        return int(ranked[0][1])


def load_cfr_advantage_ranker(
    path: str | Path,
    cfg: GameConfig,
    *,
    device: str = "cpu",
) -> tuple[SupportActionRanker, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format") != "rnad-v4-cfr-advantage-v1":
        raise ValueError(f"unsupported CFR advantage checkpoint: {path}")
    if checkpoint.get("status") != "heldout_calibrated":
        raise ValueError("CFR advantage checkpoint did not pass its heldout gate")
    ranker = SupportActionRanker(cfg, **checkpoint["network_kwargs"]).to(device)
    ranker.load_state_dict(checkpoint["ranker"])
    return ranker.eval(), checkpoint


def load_cfr_context_regret_network(
    path: str | Path,
    cfg: GameConfig,
    *,
    device: str = "cpu",
) -> tuple[CFRContextRegretNetwork, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format") != "rnad-v4-cfr-context-regret-v2":
        raise ValueError(f"unsupported CFR context regret checkpoint: {path}")
    if checkpoint.get("status") not in {
        "heldout_calibrated",
        "development_heldout",
        "independent_accepted",
    }:
        raise ValueError("CFR context regret checkpoint did not pass its heldout gate")
    network = CFRContextRegretNetwork(cfg, **checkpoint["network_kwargs"]).to(device)
    network.load_state_dict(checkpoint["ranker"])
    return network.eval(), checkpoint


def load_cfr_context_root_regret_prior(
    path: str | Path,
    backbone: RNaDPolicyValueNet,
    cfg: GameConfig,
    *,
    eagerness_alpha: float,
    device: str = "cpu",
) -> tuple[CFRContextRootRegretPrior, dict]:
    network, checkpoint = load_cfr_context_regret_network(
        path, cfg, device=device
    )
    if checkpoint.get("information_role") != "root":
        raise ValueError("CFR root regret prior requires a root checkpoint")
    if checkpoint.get("status") != "independent_accepted":
        raise ValueError(
            "CFR root regret prior requires an accepted independent evaluation"
        )
    if checkpoint.get("instantaneous_regret_target") != "synchronous":
        raise ValueError(
            "CFR root regret prior requires synchronous regret supervision"
        )
    if (
        checkpoint.get("instantaneous_regret_schema")
        != "synchronous_consensus_preupdate_v2"
    ):
        raise ValueError(
            "CFR root regret prior requires repeated consensus supervision"
        )
    if checkpoint.get("iteration_scope") != "first":
        raise ValueError("CFR root regret prior requires first-iteration supervision")
    prior = CFRContextRootRegretPrior(
        backbone,
        network,
        cfg,
        eagerness_alpha=eagerness_alpha,
        target_scale=float(checkpoint["target_scale"]),
        policy_blend=float(checkpoint["regret_policy_blend"]),
    )
    return prior, checkpoint
