"""On-policy PPO for a binary student/recovered meta-controller."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..agents.deployment_policy import DeploymentPolicyAgent
from ..agents.rnad_network import RNaDProbabilityProvider, ResidualBlock
from ..game import encoding
from ..game.config import game_config_from_dict
from ..game.env import JunqiEnv
from .rnad_learner import load_rnad_network_checkpoint
from .rnad_matchup_iql import action_context_scalars
from .rnad_teacher_ppo import _canonical_deployment_state
from .sb3_env import make_sb3_opponent


@dataclass(frozen=True)
class MetaControllerTrajectory:
    features: np.ndarray
    student_actions: np.ndarray
    teacher_actions: np.ndarray
    context: np.ndarray
    treatments: np.ndarray
    behavior_teacher_probabilities: np.ndarray
    behavior_values: np.ndarray
    outcome: float
    game_id: int
    model_player: int
    env_steps: int
    combats: int
    phase_bypasses: int
    teacher_unavailable: int
    same_candidates: int

    @property
    def length(self) -> int:
        return int(len(self.treatments))

    def validate(self, cfg, input_channels: int) -> None:
        count = self.length
        if self.features.shape != (
            count,
            input_channels,
            cfg.height,
            cfg.width,
        ):
            raise ValueError("meta-controller feature shape mismatch")
        arrays = (
            self.student_actions,
            self.teacher_actions,
            self.context,
            self.behavior_teacher_probabilities,
            self.behavior_values,
        )
        if any(len(values) != count for values in arrays):
            raise ValueError("meta-controller trajectory length mismatch")
        if self.context.shape != (count, 3):
            raise ValueError("meta-controller context shape mismatch")
        if np.any((self.treatments < 0) | (self.treatments > 1)):
            raise ValueError("meta-controller treatments must be binary")
        if np.any(
            (self.behavior_teacher_probabilities <= 0.0)
            | (self.behavior_teacher_probabilities >= 1.0)
        ):
            raise ValueError("meta-controller probabilities must be in (0, 1)")
        if not all(np.all(np.isfinite(values)) for values in arrays):
            raise ValueError("meta-controller trajectory contains non-finite values")
        if self.outcome not in (-1.0, 0.0, 1.0):
            raise ValueError("meta-controller outcome is invalid")


class ActionContextMetaController(nn.Module):
    """Binary actor-critic over a frozen state feature map and candidate pair."""

    def __init__(
        self,
        cfg,
        *,
        input_channels: int,
        hidden_channels: int = 32,
        blocks: int = 1,
        initial_teacher_probability: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_channels <= 0 or blocks <= 0:
            raise ValueError("meta-controller dimensions must be positive")
        if not 0.0 < initial_teacher_probability < 1.0:
            raise ValueError("initial teacher probability must be in (0, 1)")
        self.cfg = cfg
        self.trunk = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 1),
            nn.GELU(),
            *[ResidualBlock(hidden_channels) for _ in range(blocks)],
        )
        pair_dim = 6 * hidden_channels + 15
        self.shared = nn.Sequential(
            nn.Linear(pair_dim, 2 * hidden_channels),
            nn.GELU(),
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.GELU(),
        )
        self.actor = nn.Linear(hidden_channels, 1)
        self.value = nn.Linear(hidden_channels, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.constant_(
            self.actor.bias,
            math.log(initial_teacher_probability / (1.0 - initial_teacher_probability)),
        )
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def _candidate_features(self, spatial, actions):
        cells = self.cfg.num_cells
        source = actions // cells
        destination = actions % cells
        rows = torch.arange(len(actions), device=actions.device)
        source_features = spatial[rows, source]
        destination_features = spatial[rows, destination]
        source_row = source // self.cfg.width
        source_col = source % self.cfg.width
        destination_row = destination // self.cfg.width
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
        return source_features, destination_features, coordinates

    def forward(self, features, student_actions, teacher_actions, context):
        if context.ndim != 2 or context.shape != (len(features), 3):
            raise ValueError("meta-controller context must be [batch, 3]")
        spatial_map = self.trunk(features)
        pooled = torch.cat(
            [spatial_map.mean((2, 3)), spatial_map.amax((2, 3))], dim=-1
        )
        spatial = spatial_map.flatten(2).transpose(1, 2)
        student_source, student_destination, student_coordinates = (
            self._candidate_features(spatial, student_actions)
        )
        teacher_source, teacher_destination, teacher_coordinates = (
            self._candidate_features(spatial, teacher_actions)
        )
        pair = torch.cat(
            [
                pooled,
                student_source,
                student_destination,
                teacher_source,
                teacher_destination,
                student_coordinates,
                teacher_coordinates,
                context,
            ],
            dim=-1,
        )
        hidden = self.shared(pair)
        return self.actor(hidden).squeeze(-1), torch.tanh(
            self.value(hidden).squeeze(-1)
        )


def _teacher_proposal(teacher, env, player: int) -> int:
    rank_actions = getattr(teacher, "rank_actions", None)
    if rank_actions is None:
        return int(teacher.act(env, player))
    ranked = rank_actions(env, player, limit=1)
    if ranked:
        return int(ranked[0][1])
    fallback = getattr(teacher, "fallback_action", None)
    if fallback is not None:
        return int(fallback(env, player))
    return int(teacher.act(env, player))


def collect_meta_controller_chunk(
    cfg_dict: dict,
    backbone_checkpoint: str,
    controller_checkpoint: str,
    opponent_name: str,
    game_indices: list[int],
    *,
    base_seed: int,
    worker_index: int,
    threshold: float,
    bins: int,
    eagerness_alpha: float,
) -> list[MetaControllerTrajectory]:
    """Collect complete on-policy games for the current binary controller."""
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    backbone = load_rnad_network_checkpoint(backbone_checkpoint, cfg, device="cpu")
    provider = RNaDProbabilityProvider(backbone, cfg, device="cpu")
    student_agent = DeploymentPolicyAgent(
        provider,
        threshold=threshold,
        bins=bins,
        eagerness_alpha=eagerness_alpha,
        seed=0,
    )
    checkpoint = torch.load(
        controller_checkpoint, map_location="cpu", weights_only=False
    )
    if checkpoint.get("format") != "rnad-v4-action-context-meta-ppo-v1":
        raise ValueError("unsupported meta-controller behavior checkpoint")
    controller = ActionContextMetaController(
        cfg, **checkpoint["network_kwargs"]
    ).eval()
    controller.load_state_dict(checkpoint["controller"])
    minimum_timestep = int(checkpoint["minimum_timestep"])
    trajectories = []
    for game_index in game_indices:
        game_seed = base_seed + game_index
        rng = np.random.default_rng(
            base_seed + worker_index * 1_000_003 + game_index * 97 + 31
        )
        proposal_teacher = make_sb3_opponent(
            opponent_name, seed=base_seed + game_index * 10_007 + 17
        )
        opponent = make_sb3_opponent(
            opponent_name, seed=base_seed + game_index * 10_007 + 23
        )
        env = JunqiEnv(cfg)
        env.reset(seed=game_seed)
        model_player = game_index % 2
        features = []
        student_actions = []
        teacher_actions = []
        contexts = []
        treatments = []
        probabilities = []
        values = []
        phase_bypasses = 0
        teacher_unavailable = 0
        same_candidates = 0
        combats = 0
        while not env.done:
            player = env.current_player
            if player != model_player:
                action = int(opponent.act(env, player))
                env.step(action)
                combats += int(
                    env.last_move is not None and env.last_move.combat is not None
                )
                continue

            distribution = student_agent.distribution(env, player)
            student_action = int(rng.choice(cfg.num_actions, p=distribution))
            timestep = env.move_count // 2
            if timestep < minimum_timestep:
                phase_bypasses += 1
                action = student_action
            else:
                teacher_action = _teacher_proposal(proposal_teacher, env, player)
                canonical_observation, canonical_legal = _canonical_deployment_state(
                    env, player, eagerness_alpha
                )
                canonical_student = encoding.canonicalize_action(
                    student_action, cfg, player
                )
                canonical_teacher = encoding.canonicalize_action(
                    teacher_action, cfg, player
                )
                if not canonical_legal[canonical_teacher]:
                    teacher_unavailable += 1
                    action = student_action
                elif teacher_action == student_action:
                    same_candidates += 1
                    action = student_action
                else:
                    context = action_context_scalars(
                        np.asarray([timestep]),
                        np.asarray([player]),
                        np.asarray([distribution[student_action]]),
                        timestep_scale=float(checkpoint["timestep_scale"]),
                    )
                    with torch.no_grad():
                        feature = backbone.encode(
                            torch.as_tensor(canonical_observation).unsqueeze(0)
                        )
                        logit, value = controller(
                            feature,
                            torch.as_tensor([canonical_student]),
                            torch.as_tensor([canonical_teacher]),
                            torch.as_tensor(context),
                        )
                        probability = float(torch.sigmoid(logit).item())
                    treatment = int(rng.random() < probability)
                    action = teacher_action if treatment else student_action
                    features.append(feature[0].cpu().numpy().astype(np.float16))
                    student_actions.append(canonical_student)
                    teacher_actions.append(canonical_teacher)
                    contexts.append(context[0])
                    treatments.append(treatment)
                    probabilities.append(probability)
                    values.append(float(value.item()))
            env.step(action)
            combats += int(
                env.last_move is not None and env.last_move.combat is not None
            )
        outcome = (
            0.0
            if env.winner is None
            else (1.0 if env.winner == model_player else -1.0)
        )
        feature_shape = (
            0,
            int(checkpoint["network_kwargs"]["input_channels"]),
            cfg.height,
            cfg.width,
        )
        trajectory = MetaControllerTrajectory(
            features=(
                np.asarray(features, dtype=np.float16)
                if features
                else np.zeros(feature_shape, dtype=np.float16)
            ),
            student_actions=np.asarray(student_actions, dtype=np.int64),
            teacher_actions=np.asarray(teacher_actions, dtype=np.int64),
            context=np.asarray(contexts, dtype=np.float32).reshape(-1, 3),
            treatments=np.asarray(treatments, dtype=np.int8),
            behavior_teacher_probabilities=np.asarray(
                probabilities, dtype=np.float32
            ),
            behavior_values=np.asarray(values, dtype=np.float32),
            outcome=outcome,
            game_id=game_index,
            model_player=model_player,
            env_steps=env.move_count,
            combats=combats,
            phase_bypasses=phase_bypasses,
            teacher_unavailable=teacher_unavailable,
            same_candidates=same_candidates,
        )
        trajectory.validate(
            cfg, int(checkpoint["network_kwargs"]["input_channels"])
        )
        trajectories.append(trajectory)
    return trajectories


def meta_gae_targets(trajectory, gamma: float, gae_lambda: float):
    values = trajectory.behavior_values.astype(np.float64)
    advantages = np.zeros_like(values)
    gae = 0.0
    for index in range(len(values) - 1, -1, -1):
        terminal = index == len(values) - 1
        reward = trajectory.outcome if terminal else 0.0
        next_value = 0.0 if terminal else values[index + 1]
        delta = reward + gamma * next_value - values[index]
        gae = delta + (0.0 if terminal else gamma * gae_lambda * gae)
        advantages[index] = gae
    return advantages.astype(np.float32), (advantages + values).astype(np.float32)


@torch.no_grad()
def _controller_predictions(network, arrays, device, batch_size):
    probabilities = []
    values = []
    network.eval()
    for start in range(0, len(arrays["treatments"]), batch_size):
        stop = min(start + batch_size, len(arrays["treatments"]))
        rows = slice(start, stop)
        logits, batch_values = network(
            torch.as_tensor(arrays["features"][rows], dtype=torch.float32, device=device),
            torch.as_tensor(arrays["student_actions"][rows], device=device),
            torch.as_tensor(arrays["teacher_actions"][rows], device=device),
            torch.as_tensor(arrays["context"][rows], device=device),
        )
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        values.append(batch_values.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(values)


def _bernoulli_kl(old_probability, new_probability):
    old = np.clip(old_probability, 1.0e-6, 1.0 - 1.0e-6)
    new = np.clip(new_probability, 1.0e-6, 1.0 - 1.0e-6)
    return old * np.log(old / new) + (1.0 - old) * np.log(
        (1.0 - old) / (1.0 - new)
    )


def train_meta_controller_ppo(
    network,
    trajectories,
    *,
    device,
    epochs,
    minibatch_size,
    learning_rate,
    weight_decay,
    clip_epsilon,
    value_coefficient,
    entropy_coefficient,
    target_behavior_kl,
    gamma,
    gae_lambda,
    gradient_clip,
    seed,
):
    nonempty = [trajectory for trajectory in trajectories if trajectory.length > 0]
    if not nonempty:
        raise ValueError("meta-controller PPO received no eligible decisions")
    advantages_and_returns = [
        meta_gae_targets(trajectory, gamma, gae_lambda) for trajectory in nonempty
    ]
    arrays = {
        "features": np.concatenate([t.features for t in nonempty]),
        "student_actions": np.concatenate([t.student_actions for t in nonempty]),
        "teacher_actions": np.concatenate([t.teacher_actions for t in nonempty]),
        "context": np.concatenate([t.context for t in nonempty]),
        "treatments": np.concatenate([t.treatments for t in nonempty]),
        "old_probabilities": np.concatenate(
            [t.behavior_teacher_probabilities for t in nonempty]
        ),
        "old_values": np.concatenate([t.behavior_values for t in nonempty]),
        "advantages": np.concatenate([item[0] for item in advantages_and_returns]),
        "returns": np.concatenate([item[1] for item in advantages_and_returns]),
        "weights": np.concatenate(
            [np.full(t.length, 1.0 / t.length, dtype=np.float32) for t in nonempty]
        ),
    }
    arrays["weights"] /= arrays["weights"].mean()
    advantage_mean = float(
        np.average(arrays["advantages"], weights=arrays["weights"])
    )
    advantage_variance = float(
        np.average(
            (arrays["advantages"] - advantage_mean) ** 2,
            weights=arrays["weights"],
        )
    )
    arrays["advantages"] = (
        arrays["advantages"] - advantage_mean
    ) / max(math.sqrt(advantage_variance), 1.0e-6)
    old_state = {
        key: value.detach().cpu().clone() for key, value in network.state_dict().items()
    }
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    rng = np.random.default_rng(seed)
    epoch_records = []
    network.train()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(arrays["treatments"]))
        totals = {"policy": 0.0, "value": 0.0, "entropy": 0.0, "weight": 0.0}
        for start in range(0, len(order), minibatch_size):
            rows = order[start : start + minibatch_size]
            logits, values = network(
                torch.as_tensor(
                    arrays["features"][rows], dtype=torch.float32, device=device
                ),
                torch.as_tensor(arrays["student_actions"][rows], device=device),
                torch.as_tensor(arrays["teacher_actions"][rows], device=device),
                torch.as_tensor(arrays["context"][rows], device=device),
            )
            actions = torch.as_tensor(
                arrays["treatments"][rows], dtype=torch.float32, device=device
            )
            old_probabilities = torch.as_tensor(
                arrays["old_probabilities"][rows], device=device
            )
            old_log_probs = torch.where(
                actions > 0.5,
                torch.log(old_probabilities),
                torch.log1p(-old_probabilities),
            )
            log_probs = -F.binary_cross_entropy_with_logits(
                logits, actions, reduction="none"
            )
            ratio = torch.exp(log_probs - old_log_probs)
            advantages = torch.as_tensor(
                arrays["advantages"][rows], device=device
            )
            unclipped = ratio * advantages
            clipped = torch.clamp(
                ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon
            ) * advantages
            weights = torch.as_tensor(arrays["weights"][rows], device=device)
            denominator = weights.sum().clamp_min(1.0e-12)
            policy_loss = -(weights * torch.minimum(unclipped, clipped)).sum() / denominator
            returns = torch.as_tensor(arrays["returns"][rows], device=device)
            value_loss = (weights * (values - returns).square()).sum() / denominator
            probability = torch.sigmoid(logits)
            entropy = -(
                probability * F.logsigmoid(logits)
                + (1.0 - probability) * F.logsigmoid(-logits)
            )
            mean_entropy = (weights * entropy).sum() / denominator
            loss = (
                policy_loss
                + value_coefficient * value_loss
                - entropy_coefficient * mean_entropy
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), gradient_clip)
            optimizer.step()
            batch_weight = float(denominator.detach().cpu())
            totals["policy"] += float(policy_loss.detach().cpu()) * batch_weight
            totals["value"] += float(value_loss.detach().cpu()) * batch_weight
            totals["entropy"] += float(mean_entropy.detach().cpu()) * batch_weight
            totals["weight"] += batch_weight
        new_probability, _new_values = _controller_predictions(
            network, arrays, device, minibatch_size
        )
        behavior_kl = float(
            np.average(
                _bernoulli_kl(arrays["old_probabilities"], new_probability),
                weights=arrays["weights"],
            )
        )
        epoch_records.append(
            {
                "epoch": epoch,
                "policy_loss": totals["policy"] / totals["weight"],
                "value_loss": totals["value"] / totals["weight"],
                "entropy": totals["entropy"] / totals["weight"],
                "behavior_kl": behavior_kl,
            }
        )
        if target_behavior_kl > 0.0 and behavior_kl > 1.5 * target_behavior_kl:
            break

    proposed_state = {
        key: value.detach().cpu().clone() for key, value in network.state_dict().items()
    }
    accepted_scale = 1.0
    while True:
        interpolated = {
            key: old_state[key] + accepted_scale * (proposed_state[key] - old_state[key])
            for key in old_state
        }
        network.load_state_dict(interpolated)
        new_probability, new_values = _controller_predictions(
            network, arrays, device, minibatch_size
        )
        behavior_kl = float(
            np.average(
                _bernoulli_kl(arrays["old_probabilities"], new_probability),
                weights=arrays["weights"],
            )
        )
        if target_behavior_kl <= 0.0 or behavior_kl <= target_behavior_kl:
            break
        accepted_scale *= 0.5
        if accepted_scale < 1.0 / 1024.0:
            network.load_state_dict(old_state)
            accepted_scale = 0.0
            new_probability = arrays["old_probabilities"].copy()
            new_values = arrays["old_values"].copy()
            behavior_kl = 0.0
            break
    treatment = arrays["treatments"]
    selected_before = arrays["old_probabilities"][treatment == 1]
    selected_after = new_probability[treatment == 1]
    return {
        "rows": len(treatment),
        "games_with_decisions": len(nonempty),
        "epochs_completed": len(epoch_records),
        "epoch_records": epoch_records,
        "accepted_scale": accepted_scale,
        "behavior_kl": behavior_kl,
        "teacher_probability_before": float(
            np.average(arrays["old_probabilities"], weights=arrays["weights"])
        ),
        "teacher_probability_after": float(
            np.average(new_probability, weights=arrays["weights"])
        ),
        "mean_abs_probability_change": float(
            np.average(
                np.abs(new_probability - arrays["old_probabilities"]),
                weights=arrays["weights"],
            )
        ),
        "selected_action_probability_gain": float(
            np.mean(selected_after - selected_before)
            if len(selected_before)
            else 0.0
        ),
        "value_mse_before": float(
            np.average(
                (arrays["old_values"] - arrays["returns"]) ** 2,
                weights=arrays["weights"],
            )
        ),
        "value_mse_after": float(
            np.average(
                (new_values - arrays["returns"]) ** 2,
                weights=arrays["weights"],
            )
        ),
        "advantage_mean_before_normalization": advantage_mean,
        "advantage_std_before_normalization": math.sqrt(advantage_variance),
    }


def save_meta_controller_checkpoint(path: str | Path, metadata: dict, network) -> None:
    torch.save({**metadata, "controller": network.state_dict()}, path)
