"""Anchored PPO updates for an R-NaD policy against a fixed teacher."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from ..agents.deployment_policy import (
    DeploymentPolicyAgent,
    eagerness_ratio,
    prepare_anchored_budgeted_distribution,
    prepare_policy_distribution,
    repetition_filtered_mask,
)
from ..agents.rnad_network import RNaDProbabilityProvider, factorized_policy_components
from ..game import encoding
from ..game.config import game_config_from_dict
from ..game.env import JunqiEnv
from .rnad_learner import load_rnad_network_checkpoint
from .sb3_env import make_sb3_opponent


@dataclass(frozen=True)
class TeacherPPOTrajectory:
    observations: np.ndarray
    legal_masks: np.ndarray
    actions: np.ndarray
    behavior_log_probs: np.ndarray
    behavior_values: np.ndarray
    outcome: float
    model_player: int
    length: int
    combats: int
    group_id: int = -1
    deployment_supports: np.ndarray | None = None


def _canonical_deployment_state(
    env: JunqiEnv, player: int, eagerness_alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    observation = env.observe(player).copy()
    no_combat_limit = env.cfg.max_no_combat_moves or env.cfg.max_moves
    ratio = env._no_combat_count / float(max(no_combat_limit, 1))
    planes = observation.reshape(encoding.obs_shape(env.cfg))
    no_combat_plane = encoding.no_combat_progress_plane(env.cfg)
    planes[no_combat_plane, :, :] = eagerness_ratio(ratio, eagerness_alpha)
    legal = repetition_filtered_mask(env, player)
    return (
        encoding.canonicalize_observation(observation, env.cfg, player),
        encoding.canonicalize_mask(legal, env.cfg, player),
    )


def collect_teacher_ppo_chunk(
    cfg_dict: dict,
    checkpoint: str,
    teacher_name: str | None,
    game_indices: list[int],
    *,
    base_seed: int,
    worker_index: int,
    eagerness_alpha: float,
    deployment_threshold: float,
    deployment_bins: int,
    deployment_mode: str = "discrete",
    opponent_checkpoint: str | None = None,
    opponent_policy_mode: str = "budgeted",
) -> list[TeacherPPOTrajectory]:
    """Collect independent games under one frozen behavior checkpoint."""
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(checkpoint, cfg, device="cpu")
    if (teacher_name is None) == (opponent_checkpoint is None):
        raise ValueError("exactly one scripted or checkpoint opponent is required")
    teacher = (
        make_sb3_opponent(
            teacher_name, seed=base_seed + worker_index * 997 + 17
        )
        if teacher_name is not None
        else None
    )
    opponent_provider = None
    if opponent_checkpoint is not None:
        opponent_network = load_rnad_network_checkpoint(
            opponent_checkpoint, cfg, device="cpu"
        )
        opponent_provider = RNaDProbabilityProvider(
            opponent_network, cfg, device="cpu"
        )
    rng = np.random.default_rng(base_seed + worker_index * 997 + 31)
    env = JunqiEnv(cfg)
    absolute_to_canonical = {
        player: np.asarray(
            [
                encoding.canonicalize_action(action, cfg, player)
                for action in range(cfg.num_actions)
            ],
            dtype=np.int64,
        )
        for player in (0, 1)
    }
    trajectories: list[TeacherPPOTrajectory] = []
    for game_index in game_indices:
        env.reset(seed=base_seed + game_index)
        opponent = teacher
        if opponent_provider is not None:
            opponent = DeploymentPolicyAgent(
                opponent_provider,
                threshold=deployment_threshold,
                bins=deployment_bins,
                policy_mode=opponent_policy_mode,
                eagerness_alpha=eagerness_alpha,
                seed=base_seed + game_index * 10_007 + 17,
            )
        assert opponent is not None
        model_player = game_index % 2
        observations: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        actions: list[int] = []
        log_probs: list[float] = []
        values: list[float] = []
        deployment_supports: list[np.ndarray] = []
        combats = 0
        while not env.done:
            player = env.current_player
            if player == model_player:
                observation, legal = _canonical_deployment_state(
                    env, player, eagerness_alpha
                )
                obs_tensor = torch.as_tensor(observation).unsqueeze(0)
                mask_tensor = torch.as_tensor(
                    legal.reshape(1, cfg.num_cells, cfg.num_cells),
                    dtype=torch.bool,
                )
                with torch.no_grad():
                    output = network(obs_tensor)
                    _source, _destination, joint = factorized_policy_components(
                        output, mask_tensor
                    )
                canonical_raw = joint[0].cpu().numpy().astype(np.float64)
                permutation = absolute_to_canonical[player]
                absolute_probabilities = prepare_policy_distribution(
                    canonical_raw[permutation],
                    legal[permutation],
                    mode=deployment_mode,
                    threshold=deployment_threshold,
                    bins=deployment_bins,
                )
                action = int(
                    rng.choice(cfg.num_actions, p=absolute_probabilities)
                )
                canonical_action = int(permutation[action])
                observations.append(observation)
                masks.append(legal)
                actions.append(canonical_action)
                log_probs.append(
                    float(np.log(max(absolute_probabilities[action], 1.0e-12)))
                )
                values.append(float(output.value.item()))
                canonical_support = np.zeros(cfg.num_actions, dtype=bool)
                canonical_support[permutation] = absolute_probabilities > 0.0
                deployment_supports.append(canonical_support)
            else:
                action = int(opponent.act(env, player))
            env.step(action)
            combats += int(
                env.last_move is not None and env.last_move.combat is not None
            )
        outcome = (
            0.0
            if env.winner is None
            else (1.0 if env.winner == model_player else -1.0)
        )
        trajectories.append(
            TeacherPPOTrajectory(
                observations=np.asarray(observations, dtype=np.float32),
                legal_masks=np.asarray(masks, dtype=bool),
                actions=np.asarray(actions, dtype=np.int64),
                behavior_log_probs=np.asarray(log_probs, dtype=np.float32),
                behavior_values=np.asarray(values, dtype=np.float32),
                outcome=outcome,
                model_player=model_player,
                length=env.move_count,
                combats=combats,
                group_id=game_index,
                deployment_supports=np.asarray(deployment_supports, dtype=bool),
            )
        )
    return trajectories


def collect_grouped_teacher_chunk(
    cfg_dict: dict,
    checkpoint: str,
    teacher_name: str,
    group_indices: list[int],
    *,
    replicas_per_group: int,
    base_seed: int,
    worker_index: int,
    eagerness_alpha: float,
    deployment_threshold: float,
    deployment_bins: int,
    deployment_mode: str = "discrete",
    support_checkpoint: str | None = None,
) -> list[TeacherPPOTrajectory]:
    """Collect common-layout rollout groups for outcome-relative policy updates."""
    if replicas_per_group < 2:
        raise ValueError("grouped rollouts require at least two replicas")
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(checkpoint, cfg, device="cpu")
    support_network = None
    if deployment_mode == "anchored_budgeted":
        if support_checkpoint is None:
            raise ValueError("anchored grouped collection requires a support checkpoint")
        support_network = load_rnad_network_checkpoint(
            support_checkpoint, cfg, device="cpu"
        )
    absolute_to_canonical = {
        player: np.asarray(
            [
                encoding.canonicalize_action(action, cfg, player)
                for action in range(cfg.num_actions)
            ],
            dtype=np.int64,
        )
        for player in (0, 1)
    }
    trajectories: list[TeacherPPOTrajectory] = []
    for group_index in group_indices:
        layout_seed = base_seed + group_index
        model_player = group_index % 2
        teacher_seed = base_seed + group_index * 10_007 + 17
        for replica in range(replicas_per_group):
            teacher = make_sb3_opponent(teacher_name, seed=teacher_seed)
            rng = np.random.default_rng(
                base_seed
                + worker_index * 1_000_003
                + group_index * replicas_per_group
                + replica
                + 31
            )
            env = JunqiEnv(cfg)
            env.reset(seed=layout_seed)
            observations: list[np.ndarray] = []
            masks: list[np.ndarray] = []
            actions: list[int] = []
            log_probs: list[float] = []
            values: list[float] = []
            deployment_supports: list[np.ndarray] = []
            combats = 0
            while not env.done:
                player = env.current_player
                if player == model_player:
                    observation, legal = _canonical_deployment_state(
                        env, player, eagerness_alpha
                    )
                    obs_tensor = torch.as_tensor(observation).unsqueeze(0)
                    mask_tensor = torch.as_tensor(
                        legal.reshape(1, cfg.num_cells, cfg.num_cells),
                        dtype=torch.bool,
                    )
                    with torch.no_grad():
                        output = network(obs_tensor)
                        _source, _destination, joint = factorized_policy_components(
                            output, mask_tensor
                        )
                        support_joint = None
                        if support_network is not None:
                            support_output = support_network(obs_tensor)
                            _ss, _sd, support_joint = factorized_policy_components(
                                support_output, mask_tensor
                            )
                    canonical_raw = joint[0].cpu().numpy().astype(np.float64)
                    permutation = absolute_to_canonical[player]
                    if deployment_mode == "anchored_budgeted":
                        assert support_joint is not None
                        canonical_support = (
                            support_joint[0].cpu().numpy().astype(np.float64)
                        )
                        absolute_probabilities = (
                            prepare_anchored_budgeted_distribution(
                                canonical_raw[permutation],
                                canonical_support[permutation],
                                legal[permutation],
                                threshold=deployment_threshold,
                                bins=deployment_bins,
                            )
                        )
                    else:
                        absolute_probabilities = prepare_policy_distribution(
                            canonical_raw[permutation],
                            legal[permutation],
                            mode=deployment_mode,
                            threshold=deployment_threshold,
                            bins=deployment_bins,
                        )
                    action = int(
                        rng.choice(cfg.num_actions, p=absolute_probabilities)
                    )
                    canonical_action = int(permutation[action])
                    observations.append(observation)
                    masks.append(legal)
                    actions.append(canonical_action)
                    log_probs.append(
                        float(
                            np.log(max(absolute_probabilities[action], 1.0e-12))
                        )
                    )
                    values.append(float(output.value.item()))
                    canonical_support = np.zeros(cfg.num_actions, dtype=bool)
                    canonical_support[permutation] = absolute_probabilities > 0.0
                    deployment_supports.append(canonical_support)
                else:
                    action = int(teacher.act(env, player))
                env.step(action)
                combats += int(
                    env.last_move is not None and env.last_move.combat is not None
                )
            outcome = (
                0.0
                if env.winner is None
                else (1.0 if env.winner == model_player else -1.0)
            )
            trajectories.append(
                TeacherPPOTrajectory(
                    observations=np.asarray(observations, dtype=np.float32),
                    legal_masks=np.asarray(masks, dtype=bool),
                    actions=np.asarray(actions, dtype=np.int64),
                    behavior_log_probs=np.asarray(log_probs, dtype=np.float32),
                    behavior_values=np.asarray(values, dtype=np.float32),
                    outcome=outcome,
                    model_player=model_player,
                    length=env.move_count,
                    combats=combats,
                    group_id=group_index,
                    deployment_supports=np.asarray(
                        deployment_supports, dtype=bool
                    ),
                )
            )
    return trajectories


def _gae_targets(
    trajectory: TeacherPPOTrajectory, gamma: float, gae_lambda: float
) -> tuple[np.ndarray, np.ndarray]:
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
    returns = advantages + values
    return advantages.astype(np.float32), returns.astype(np.float32)


def _deployed_policy_straight_through(
    raw_joint: torch.Tensor,
    legal_masks: torch.Tensor,
    players: np.ndarray,
    *,
    cfg,
    threshold: float,
    bins: int,
) -> torch.Tensor:
    """Use exact deployment probabilities forward and raw-policy gradients backward."""
    player_tensor = torch.as_tensor(players, dtype=torch.long, device=raw_joint.device)
    permutations = torch.tensor(
        _deployment_action_permutations(
            cfg.height, cfg.width, cfg.board_type, cfg.num_actions
        ),
        dtype=torch.long,
        device=raw_joint.device,
    )
    row_permutations = permutations[player_tensor]
    absolute_raw = raw_joint.detach().gather(1, row_permutations)
    absolute_mask = legal_masks.reshape(-1, cfg.num_actions).gather(
        1, row_permutations
    )
    absolute_deployed = _batched_deployment_distribution(
        absolute_raw,
        absolute_mask,
        threshold=threshold,
        bins=bins,
    )
    deployed = torch.zeros_like(raw_joint).scatter(
        1, row_permutations, absolute_deployed
    )
    return raw_joint + (deployed - raw_joint).detach()


def _runtime_policy_straight_through(
    raw_joint: torch.Tensor,
    legal_masks: torch.Tensor,
    players: np.ndarray,
    *,
    cfg,
    mode: str,
    threshold: float,
    bins: int,
    support_raw_joint: torch.Tensor | None = None,
    support_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if mode == "continuous":
        return raw_joint
    if mode == "thresholded":
        legal = legal_masks.reshape(-1, cfg.num_actions).to(torch.bool)
        kept = legal & (raw_joint >= threshold)
        empty = ~kept.any(dim=-1)
        if bool(empty.any()):
            kept = kept.clone()
            kept[empty, raw_joint[empty].argmax(dim=-1)] = True
        thresholded = torch.where(kept, raw_joint, torch.zeros_like(raw_joint))
        return thresholded / thresholded.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(thresholded.dtype).tiny
        )
    if mode == "budgeted":
        deployed = _deployed_policy_straight_through(
            raw_joint,
            legal_masks,
            players,
            cfg=cfg,
            threshold=threshold,
            bins=bins,
        )
        support = deployed.detach() > 0.0
        budgeted = torch.where(support, raw_joint, torch.zeros_like(raw_joint))
        return budgeted / budgeted.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(budgeted.dtype).tiny
        )
    if mode == "anchored_budgeted":
        if support_mask is not None:
            if support_mask.shape != raw_joint.shape:
                raise ValueError("anchored budgeted policy support mask shape mismatch")
            support = support_mask.to(device=raw_joint.device, dtype=torch.bool)
            legal = legal_masks.reshape_as(raw_joint).to(torch.bool)
            if bool((support & ~legal).any()) or bool((~support.any(dim=-1)).any()):
                raise ValueError("anchored budgeted policy has an invalid support mask")
        else:
            if support_raw_joint is None or support_raw_joint.shape != raw_joint.shape:
                raise ValueError("anchored budgeted policy requires matching support logits")
            deployed_support = _deployed_policy_straight_through(
                support_raw_joint.detach(),
                legal_masks,
                players,
                cfg=cfg,
                threshold=threshold,
                bins=bins,
            )
            support = deployed_support.detach() > 0.0
        anchored = torch.where(support, raw_joint, torch.zeros_like(raw_joint))
        return anchored / anchored.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(anchored.dtype).tiny
        )
    if mode == "discrete":
        return _deployed_policy_straight_through(
            raw_joint,
            legal_masks,
            players,
            cfg=cfg,
            threshold=threshold,
            bins=bins,
        )
    raise ValueError(f"unsupported policy distribution mode: {mode}")


@lru_cache(maxsize=16)
def _deployment_action_permutations(
    height: int, width: int, board_type: str, num_actions: int
) -> np.ndarray:
    """Map absolute action indices to each player's canonical orientation."""
    identity = np.arange(num_actions, dtype=np.int64)
    if board_type == "junqi":
        rotated = identity[::-1].copy()
    else:
        num_cells = height * width
        opposite_direction = np.asarray([1, 0, 3, 2], dtype=np.int64)
        cells = identity // 4
        directions = identity % 4
        rotated = (num_cells - 1 - cells) * 4 + opposite_direction[directions]
    result = np.stack((identity, rotated))
    result.setflags(write=False)
    return result


def _batched_deployment_distribution(
    probabilities: torch.Tensor,
    legal_masks: torch.Tensor,
    *,
    threshold: float,
    bins: int,
) -> torch.Tensor:
    """Vectorized Torch equivalent of ``prepare_deployment_distribution``."""
    if probabilities.ndim != 2 or legal_masks.shape != probabilities.shape:
        raise ValueError("batched deployment expects matching two-dimensional tensors")
    if threshold < 0.0 or threshold >= 1.0:
        raise ValueError("threshold must be in [0, 1)")
    if bins <= 0:
        raise ValueError("bins must be positive")

    output_dtype = probabilities.dtype
    probabilities = probabilities.to(torch.float64)
    legal_masks = legal_masks.to(torch.bool)
    legal_mass = legal_masks.sum(dim=-1, keepdim=True)
    if bool((legal_mass == 0).any()):
        raise ValueError("cannot normalize a distribution with no legal actions")

    probabilities = torch.where(
        legal_masks, probabilities.clamp_min(0.0), torch.zeros_like(probabilities)
    )
    total = probabilities.sum(dim=-1, keepdim=True)
    uniform = legal_masks.to(torch.float64) / legal_mass
    normalized = torch.where(
        total > 0.0, probabilities / total.clamp_min(torch.finfo(torch.float64).tiny), uniform
    )
    kept = normalized >= threshold
    empty = ~kept.any(dim=-1)
    if bool(empty.any()):
        kept[empty, normalized[empty].argmax(dim=-1)] = True
    thresholded = torch.where(kept, normalized, torch.zeros_like(normalized))
    thresholded /= thresholded.sum(dim=-1, keepdim=True)

    action_count = thresholded.shape[1]
    selected_count = min(bins, action_count)
    candidate_count = min(selected_count + 1, action_count)
    candidate_probabilities, candidate_order = torch.topk(
        thresholded,
        k=candidate_count,
        dim=-1,
        largest=True,
        sorted=True,
    )
    sorted_probabilities = candidate_probabilities[:, :selected_count].clone()
    order = candidate_order[:, :selected_count].clone()
    tied = torch.zeros(len(thresholded), dtype=torch.bool, device=thresholded.device)
    if selected_count > 1:
        tied |= (
            (sorted_probabilities[:, 1:] == sorted_probabilities[:, :-1])
            & (sorted_probabilities[:, 1:] > 0.0)
        ).any(dim=-1)
    if candidate_count > selected_count:
        tied |= (
            (candidate_probabilities[:, selected_count] > 0.0)
            & (
                candidate_probabilities[:, selected_count]
                == sorted_probabilities[:, -1]
            )
        )
    if bool(tied.any()):
        stable_order = torch.argsort(
            thresholded[tied], dim=-1, descending=True, stable=True
        )[:, :selected_count]
        order[tied] = stable_order
        sorted_probabilities[tied] = thresholded[tied].gather(1, stable_order)
    requested = torch.ceil(sorted_probabilities * bins).to(torch.int64)
    requested = torch.where(
        sorted_probabilities > 0.0, requested, torch.zeros_like(requested)
    )
    preceding = torch.cumsum(requested, dim=-1) - requested
    available = (bins - preceding).clamp(min=0)
    assigned = torch.minimum(requested, available)
    assigned[:, 0] += bins - assigned.sum(dim=-1)
    units = torch.zeros_like(thresholded, dtype=torch.int64).scatter(
        1, order, assigned
    )
    return (units.to(torch.float64) / float(bins)).to(output_dtype)


def train_anchored_teacher_ppo(
    network,
    anchor_network,
    optimizer,
    trajectories: list[TeacherPPOTrajectory],
    *,
    cfg,
    device: str,
    epochs: int,
    minibatch_size: int,
    clip_epsilon: float,
    value_coefficient: float,
    entropy_coefficient: float,
    anchor_kl_coefficient: float,
    target_behavior_kl: float,
    gamma: float,
    gae_lambda: float,
    gradient_clip: float,
    deployment_threshold: float,
    deployment_bins: int,
    seed: int,
    deployment_mode: str = "discrete",
    deployment_audit_mode: str | None = None,
) -> dict[str, float]:
    nonempty = [trajectory for trajectory in trajectories if len(trajectory.actions)]
    if not nonempty:
        raise ValueError("teacher PPO batch has no model decisions")
    observations = np.concatenate([t.observations for t in nonempty])
    legal_masks = np.concatenate([t.legal_masks for t in nonempty])
    actions = np.concatenate([t.actions for t in nonempty])
    old_log_probs = np.concatenate([t.behavior_log_probs for t in nonempty])
    players = np.concatenate(
        [np.full(len(t.actions), t.model_player, dtype=np.int8) for t in nonempty]
    )
    targets = [_gae_targets(t, gamma, gae_lambda) for t in nonempty]
    advantages = np.concatenate([item[0] for item in targets])
    returns = np.concatenate([item[1] for item in targets])
    advantages = (advantages - advantages.mean()) / max(advantages.std(), 1.0e-6)
    rng = np.random.default_rng(seed)
    device_obj = torch.device(device)
    anchor_network.eval()
    anchor_network.requires_grad_(False)
    metrics: list[dict[str, float]] = []
    completed_epochs = 0
    for _epoch in range(epochs):
        order = rng.permutation(len(actions))
        epoch_behavior_kl: list[float] = []
        for start in range(0, len(order), minibatch_size):
            indices = order[start : start + minibatch_size]
            obs = torch.as_tensor(observations[indices], device=device_obj)
            mask = torch.as_tensor(
                legal_masks[indices].reshape(-1, cfg.num_cells, cfg.num_cells),
                dtype=torch.bool,
                device=device_obj,
            )
            action = torch.as_tensor(actions[indices], dtype=torch.long, device=device_obj)
            old_log = torch.as_tensor(old_log_probs[indices], device=device_obj)
            advantage = torch.as_tensor(advantages[indices], device=device_obj)
            value_target = torch.as_tensor(returns[indices], device=device_obj)
            output = network(obs)
            _source, _destination, raw_joint = factorized_policy_components(
                output, mask
            )
            joint = _runtime_policy_straight_through(
                raw_joint,
                mask,
                players[indices],
                cfg=cfg,
                mode=deployment_mode,
                threshold=deployment_threshold,
                bins=deployment_bins,
            )
            current_log = torch.log(
                joint.gather(1, action.unsqueeze(-1)).squeeze(-1).clamp_min(1.0e-12)
            )
            ratio = torch.exp(current_log - old_log)
            unclipped = ratio * advantage
            clipped = torch.clamp(
                ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon
            ) * advantage
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            source = action // cfg.num_cells
            rows = torch.arange(len(action), device=device_obj)
            value_loss = 0.5 * (
                F.mse_loss(output.value, value_target)
                + F.mse_loss(output.destination_values[rows, source], value_target)
            )
            entropy = -(joint * torch.log(joint.clamp_min(1.0e-12))).sum(dim=-1).mean()
            with torch.no_grad():
                anchor_output = anchor_network(obs)
                _as, _ad, anchor_raw_joint = factorized_policy_components(
                    anchor_output, mask
                )
                anchor_deployed = _runtime_policy_straight_through(
                    anchor_raw_joint,
                    mask,
                    players[indices],
                    cfg=cfg,
                    mode=deployment_mode,
                    threshold=deployment_threshold,
                    bins=deployment_bins,
                )
            anchor_kl = (
                anchor_raw_joint
                * (
                    torch.log(anchor_raw_joint.clamp_min(1.0e-12))
                    - torch.log(raw_joint.clamp_min(1.0e-12))
                )
            ).sum(dim=-1).mean()
            deployment_support_change = (
                (joint.detach() > 0.0) != (anchor_deployed > 0.0)
            ).any(dim=-1).float().mean()
            loss = (
                policy_loss
                + value_coefficient * value_loss
                - entropy_coefficient * entropy
                + anchor_kl_coefficient * anchor_kl
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                network.parameters(), gradient_clip
            )
            optimizer.step()
            log_ratio = current_log - old_log
            behavior_kl = (
                (torch.exp(log_ratio) - 1.0) - log_ratio
            ).mean().clamp_min(0.0)
            epoch_behavior_kl.append(float(behavior_kl.detach().cpu()))
            metrics.append(
                {
                    "loss": float(loss.detach().cpu()),
                    "policy_loss": float(policy_loss.detach().cpu()),
                    "value_loss": float(value_loss.detach().cpu()),
                    "entropy": float(entropy.detach().cpu()),
                    "anchor_kl": float(anchor_kl.detach().cpu()),
                    "behavior_kl": float(behavior_kl.detach().cpu()),
                    "clip_fraction": float(
                        ((ratio - 1.0).abs() > clip_epsilon).float().mean().detach().cpu()
                    ),
                    "deployment_support_change": float(
                        deployment_support_change.cpu()
                    ),
                    "gradient_norm": float(torch.as_tensor(gradient_norm).cpu()),
                }
            )
        completed_epochs += 1
        if target_behavior_kl > 0.0 and np.mean(epoch_behavior_kl) > target_behavior_kl:
            break
    result = {
        key: float(np.mean([metric[key] for metric in metrics]))
        for key in metrics[0]
    }
    result.update(
        {
            "steps": float(len(actions)),
            "ppo_epochs": float(completed_epochs),
            "rollout_games": float(len(trajectories)),
            "rollout_wins": float(sum(t.outcome > 0 for t in trajectories)),
            "rollout_losses": float(sum(t.outcome < 0 for t in trajectories)),
            "rollout_draws": float(sum(t.outcome == 0 for t in trajectories)),
            "rollout_mean_length": float(np.mean([t.length for t in trajectories])),
            "rollout_combat_rate": float(
                sum(t.combats for t in trajectories)
                / max(sum(t.length for t in trajectories), 1)
            ),
        }
    )
    if deployment_audit_mode is not None:
        audit = evaluate_runtime_policy_shift(
            network,
            anchor_network,
            observations,
            legal_masks,
            players,
            cfg=cfg,
            device=device,
            threshold=deployment_threshold,
            bins=deployment_bins,
            mode=deployment_audit_mode,
            batch_size=minibatch_size,
        )
        result.update({f"deployment_{key}": value for key, value in audit.items()})
    return result


@torch.no_grad()
def evaluate_runtime_policy_shift(
    network,
    reference,
    observations: np.ndarray,
    legal_masks: np.ndarray,
    players: np.ndarray,
    *,
    cfg,
    device: str,
    threshold: float,
    bins: int,
    mode: str,
    batch_size: int = 512,
) -> dict[str, float]:
    """Audit a trained policy after the exact declared runtime transform."""
    if mode not in {"continuous", "thresholded", "budgeted", "discrete"}:
        raise ValueError(f"unsupported deployment audit mode: {mode}")
    if len(observations) == 0 or batch_size <= 0:
        raise ValueError("deployment audit requires observations and a batch size")
    network.eval()
    reference.eval()
    totals = {
        "forward_kl": 0.0,
        "total_variation": 0.0,
        "support_change": 0.0,
        "top1_change": 0.0,
    }
    rows_seen = 0
    device_obj = torch.device(device)
    for start in range(0, len(observations), batch_size):
        stop = min(start + batch_size, len(observations))
        obs = torch.as_tensor(observations[start:stop], device=device_obj)
        mask = torch.as_tensor(
            legal_masks[start:stop].reshape(-1, cfg.num_cells, cfg.num_cells),
            dtype=torch.bool,
            device=device_obj,
        )
        _s, _d, current_raw = factorized_policy_components(network(obs), mask)
        _rs, _rd, reference_raw = factorized_policy_components(
            reference(obs), mask
        )
        current = _runtime_policy_straight_through(
            current_raw,
            mask,
            players[start:stop],
            cfg=cfg,
            mode=mode,
            threshold=threshold,
            bins=bins,
        )
        anchor = _runtime_policy_straight_through(
            reference_raw,
            mask,
            players[start:stop],
            cfg=cfg,
            mode=mode,
            threshold=threshold,
            bins=bins,
        )
        values = {
            "forward_kl": (
                anchor
                * (
                    torch.log(anchor.clamp_min(1.0e-12))
                    - torch.log(current.clamp_min(1.0e-12))
                )
            ).sum(dim=-1),
            "total_variation": 0.5 * (anchor - current).abs().sum(dim=-1),
            "support_change": ((anchor > 0.0) != (current > 0.0))
            .any(dim=-1)
            .float(),
            "top1_change": (anchor.argmax(dim=-1) != current.argmax(dim=-1)).float(),
        }
        count = stop - start
        for key, value in values.items():
            totals[key] += float(value.sum().cpu())
        rows_seen += count
    return {key: value / rows_seen for key, value in totals.items()}


def grouped_outcome_advantages(
    trajectories: list[TeacherPPOTrajectory],
) -> tuple[np.ndarray, dict[str, float]]:
    """Return one standardized terminal advantage per common-layout rollout."""
    if not trajectories:
        raise ValueError("grouped advantages require trajectories")
    advantages = np.zeros(len(trajectories), dtype=np.float32)
    group_to_indices: dict[int, list[int]] = {}
    for index, trajectory in enumerate(trajectories):
        if trajectory.group_id < 0:
            raise ValueError("grouped trajectory has no group id")
        group_to_indices.setdefault(trajectory.group_id, []).append(index)
    mixed_groups = 0
    for indices in group_to_indices.values():
        if len(indices) < 2:
            raise ValueError("each outcome group requires at least two rollouts")
        outcomes = np.asarray(
            [trajectories[index].outcome for index in indices], dtype=np.float64
        )
        standard_deviation = float(outcomes.std())
        if standard_deviation > 1.0e-6:
            mixed_groups += 1
            advantages[indices] = (
                (outcomes - outcomes.mean()) / standard_deviation
            ).astype(np.float32)
    return advantages, {
        "rollout_groups": float(len(group_to_indices)),
        "mixed_outcome_groups": float(mixed_groups),
        "mixed_outcome_group_rate": float(mixed_groups / len(group_to_indices)),
        "mean_abs_group_advantage": float(np.mean(np.abs(advantages))),
    }


def grouped_value_control_variate_advantages(
    trajectories: list[TeacherPPOTrajectory],
    *,
    folds: int = 5,
    seed: int = 0,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Cross-fit a state-value baseline, then normalize advantages per group."""
    if not trajectories or folds < 2:
        raise ValueError("grouped value advantages require trajectories and >=2 folds")
    group_to_indices: dict[int, list[int]] = {}
    for index, trajectory in enumerate(trajectories):
        if trajectory.group_id < 0 or not len(trajectory.behavior_values):
            raise ValueError("grouped value trajectory is missing values or group id")
        group_to_indices.setdefault(trajectory.group_id, []).append(index)
    if len(group_to_indices) < 2:
        raise ValueError("cross-fitted value advantages require at least two groups")
    if any(len(indices) < 2 for indices in group_to_indices.values()):
        raise ValueError("each value-advantage group requires at least two rollouts")

    rng = np.random.default_rng(seed)
    shuffled_groups = np.asarray(sorted(group_to_indices), dtype=np.int64)
    rng.shuffle(shuffled_groups)
    fold_count = min(int(folds), len(shuffled_groups))
    group_fold = {
        int(group_id): index % fold_count
        for index, group_id in enumerate(shuffled_groups)
    }
    predictions = [
        np.zeros(len(trajectory.behavior_values), dtype=np.float32)
        for trajectory in trajectories
    ]
    slopes: list[float] = []
    intercepts: list[float] = []
    for fold in range(fold_count):
        training = [
            trajectory
            for trajectory in trajectories
            if group_fold[trajectory.group_id] != fold
        ]
        values = np.concatenate(
            [trajectory.behavior_values.astype(np.float64) for trajectory in training]
        )
        outcomes = np.concatenate(
            [
                np.full(
                    len(trajectory.behavior_values),
                    trajectory.outcome,
                    dtype=np.float64,
                )
                for trajectory in training
            ]
        )
        weights = np.concatenate(
            [
                np.full(
                    len(trajectory.behavior_values),
                    1.0 / len(trajectory.behavior_values),
                    dtype=np.float64,
                )
                for trajectory in training
            ]
        )
        design = np.column_stack((values, np.ones_like(values)))
        root_weight = np.sqrt(weights)
        slope, intercept = np.linalg.lstsq(
            design * root_weight[:, None],
            outcomes * root_weight,
            rcond=None,
        )[0]
        slopes.append(float(slope))
        intercepts.append(float(intercept))
        for index, trajectory in enumerate(trajectories):
            if group_fold[trajectory.group_id] == fold:
                predictions[index] = np.clip(
                    slope * trajectory.behavior_values + intercept,
                    -1.0,
                    1.0,
                ).astype(np.float32)

    advantages = [
        np.zeros(len(trajectory.behavior_values), dtype=np.float32)
        for trajectory in trajectories
    ]
    mixed_groups = 0
    for indices in group_to_indices.values():
        outcomes = np.asarray(
            [trajectories[index].outcome for index in indices], dtype=np.float64
        )
        if float(outcomes.std()) <= 1.0e-6:
            continue
        mixed_groups += 1
        raw = [
            trajectories[index].outcome - predictions[index].astype(np.float64)
            for index in indices
        ]
        group_mean = float(np.mean([values.mean() for values in raw]))
        group_variance = float(
            np.mean([np.mean((values - group_mean) ** 2) for values in raw])
        )
        group_scale = max(np.sqrt(group_variance), 1.0e-6)
        for index, values in zip(indices, raw, strict=True):
            advantages[index] = ((values - group_mean) / group_scale).astype(
                np.float32
            )

    all_outcomes = np.concatenate(
        [
            np.full(
                len(trajectory.behavior_values),
                trajectory.outcome,
                dtype=np.float64,
            )
            for trajectory in trajectories
        ]
    )
    all_predictions = np.concatenate(predictions).astype(np.float64)
    all_weights = np.concatenate(
        [
            np.full(
                len(trajectory.behavior_values),
                1.0 / len(trajectory.behavior_values),
                dtype=np.float64,
            )
            for trajectory in trajectories
        ]
    )
    weighted_mean = float(np.average(all_outcomes, weights=all_weights))
    residual_variance = float(
        np.average((all_outcomes - all_predictions) ** 2, weights=all_weights)
    )
    outcome_variance = float(
        np.average((all_outcomes - weighted_mean) ** 2, weights=all_weights)
    )
    mean_abs_advantage = float(
        np.mean([np.mean(np.abs(values)) for values in advantages])
    )
    return advantages, {
        "rollout_groups": float(len(group_to_indices)),
        "mixed_outcome_groups": float(mixed_groups),
        "mixed_outcome_group_rate": float(mixed_groups / len(group_to_indices)),
        "mean_abs_group_advantage": mean_abs_advantage,
        "value_control_variate": 1.0,
        "crossfit_value_explained_variance": float(
            1.0 - residual_variance / max(outcome_variance, 1.0e-12)
        ),
        "crossfit_value_slope": float(np.mean(slopes)),
        "crossfit_value_intercept": float(np.mean(intercepts)),
    }


def _trajectory_support_masks(
    trajectories: list[TeacherPPOTrajectory],
) -> np.ndarray | None:
    present = [trajectory.deployment_supports is not None for trajectory in trajectories]
    if any(present) and not all(present):
        raise ValueError("trajectory batch mixes stored and reconstructed supports")
    if not any(present):
        return None
    supports = []
    for trajectory in trajectories:
        support = np.asarray(trajectory.deployment_supports, dtype=bool)
        if support.ndim != 2 or len(support) != len(trajectory.actions):
            raise ValueError("trajectory deployment support shape mismatch")
        supports.append(support)
    return np.concatenate(supports)


@torch.no_grad()
def evaluate_grouped_teacher_policy_shift(
    network,
    anchor_network,
    trajectories: list[TeacherPPOTrajectory],
    *,
    cfg,
    device: str,
    minibatch_size: int,
    clip_epsilon: float,
    deployment_threshold: float,
    deployment_bins: int,
    deployment_mode: str = "discrete",
) -> dict[str, float]:
    """Measure post-update shift under exact trajectory-balanced deployment."""
    nonempty = [trajectory for trajectory in trajectories if len(trajectory.actions)]
    if len(nonempty) != len(trajectories):
        raise ValueError("policy-shift batch contains an empty model trajectory")
    observations = np.concatenate([trajectory.observations for trajectory in nonempty])
    legal_masks = np.concatenate([trajectory.legal_masks for trajectory in nonempty])
    actions = np.concatenate([trajectory.actions for trajectory in nonempty])
    old_log_probs = np.concatenate(
        [trajectory.behavior_log_probs for trajectory in nonempty]
    )
    players = np.concatenate(
        [
            np.full(len(trajectory.actions), trajectory.model_player, dtype=np.int8)
            for trajectory in nonempty
        ]
    )
    stored_supports = _trajectory_support_masks(nonempty)
    step_weights = np.concatenate(
        [
            np.full(
                len(trajectory.actions),
                1.0 / len(trajectory.actions),
                dtype=np.float32,
            )
            for trajectory in nonempty
        ]
    )
    device_obj = torch.device(device)
    network.eval()
    anchor_network.eval().requires_grad_(False)
    total_weight = float(step_weights.sum())
    totals = {
        "anchor_kl": 0.0,
        "behavior_kl": 0.0,
        "clip_fraction": 0.0,
        "deployment_support_change": 0.0,
    }
    for start in range(0, len(actions), minibatch_size):
        indices = np.arange(start, min(start + minibatch_size, len(actions)))
        obs = torch.as_tensor(observations[indices], device=device_obj)
        mask = torch.as_tensor(
            legal_masks[indices].reshape(-1, cfg.num_cells, cfg.num_cells),
            dtype=torch.bool,
            device=device_obj,
        )
        action = torch.as_tensor(actions[indices], dtype=torch.long, device=device_obj)
        old_log = torch.as_tensor(old_log_probs[indices], device=device_obj)
        weight = torch.as_tensor(step_weights[indices], device=device_obj)
        output = network(obs)
        _source, _destination, raw_joint = factorized_policy_components(output, mask)
        anchor_output = anchor_network(obs)
        _as, _ad, anchor_raw_joint = factorized_policy_components(
            anchor_output, mask
        )
        joint = _runtime_policy_straight_through(
            raw_joint,
            mask,
            players[indices],
            cfg=cfg,
            mode=deployment_mode,
            threshold=deployment_threshold,
            bins=deployment_bins,
            support_raw_joint=(
                anchor_raw_joint
                if deployment_mode == "anchored_budgeted"
                else None
            ),
            support_mask=(
                torch.as_tensor(
                    stored_supports[indices], dtype=torch.bool, device=device_obj
                )
                if stored_supports is not None
                else None
            ),
        )
        current_log = torch.log(
            joint.gather(1, action.unsqueeze(-1)).squeeze(-1).clamp_min(1.0e-12)
        )
        ratio = torch.exp(current_log - old_log)
        anchor_deployed = _runtime_policy_straight_through(
            anchor_raw_joint,
            mask,
            players[indices],
            cfg=cfg,
            mode=deployment_mode,
            threshold=deployment_threshold,
            bins=deployment_bins,
            support_raw_joint=(
                anchor_raw_joint
                if deployment_mode == "anchored_budgeted"
                else None
            ),
            support_mask=(
                torch.as_tensor(
                    stored_supports[indices], dtype=torch.bool, device=device_obj
                )
                if stored_supports is not None
                else None
            ),
        )
        anchor_kl = (
            anchor_deployed
            * (
                torch.log(anchor_deployed.clamp_min(1.0e-12))
                - torch.log(joint.clamp_min(1.0e-12))
            )
        ).sum(dim=-1)
        log_ratio = current_log - old_log
        values = {
            "anchor_kl": anchor_kl,
            "behavior_kl": (torch.exp(log_ratio) - 1.0) - log_ratio,
            "clip_fraction": ((ratio - 1.0).abs() > clip_epsilon).float(),
            "deployment_support_change": (
                (joint > 0.0) != (anchor_deployed > 0.0)
            ).any(dim=-1).float(),
        }
        for key, value in values.items():
            totals[key] += float((weight * value).sum().cpu())
    return {key: value / total_weight for key, value in totals.items()}


def train_grouped_teacher_grpo(
    network,
    anchor_network,
    optimizer,
    trajectories: list[TeacherPPOTrajectory],
    *,
    cfg,
    device: str,
    epochs: int,
    minibatch_size: int,
    clip_epsilon: float,
    entropy_coefficient: float,
    anchor_kl_coefficient: float,
    target_behavior_kl: float,
    gradient_clip: float,
    deployment_threshold: float,
    deployment_bins: int,
    seed: int,
    deployment_mode: str = "discrete",
    single_optimizer_step: bool = False,
    advantage_mode: str = "group_outcome",
) -> dict[str, float]:
    """GRPO with trajectory-balanced common-layout terminal advantages."""
    nonempty = [trajectory for trajectory in trajectories if len(trajectory.actions)]
    if len(nonempty) != len(trajectories):
        raise ValueError("grouped GRPO batch contains an empty model trajectory")
    if advantage_mode == "group_outcome":
        trajectory_advantages, group_stats = grouped_outcome_advantages(nonempty)
        trajectory_step_advantages = [
            np.full(
                len(trajectory.actions), trajectory_advantages[index], dtype=np.float32
            )
            for index, trajectory in enumerate(nonempty)
        ]
        group_stats["value_control_variate"] = 0.0
    elif advantage_mode == "group_value":
        trajectory_step_advantages, group_stats = (
            grouped_value_control_variate_advantages(nonempty, seed=seed)
        )
    else:
        raise ValueError(f"unknown grouped GRPO advantage mode: {advantage_mode}")
    observations = np.concatenate([trajectory.observations for trajectory in nonempty])
    legal_masks = np.concatenate([trajectory.legal_masks for trajectory in nonempty])
    actions = np.concatenate([trajectory.actions for trajectory in nonempty])
    old_log_probs = np.concatenate(
        [trajectory.behavior_log_probs for trajectory in nonempty]
    )
    players = np.concatenate(
        [
            np.full(len(trajectory.actions), trajectory.model_player, dtype=np.int8)
            for trajectory in nonempty
        ]
    )
    stored_supports = _trajectory_support_masks(nonempty)
    advantages = np.concatenate(trajectory_step_advantages)
    step_weights = np.concatenate(
        [
            np.full(
                len(trajectory.actions),
                1.0 / len(trajectory.actions),
                dtype=np.float32,
            )
            for trajectory in nonempty
        ]
    )
    rng = np.random.default_rng(seed)
    device_obj = torch.device(device)
    anchor_network.eval().requires_grad_(False)
    if single_optimizer_step:
        if epochs != 1:
            raise ValueError("single-step grouped GRPO requires exactly one epoch")
        order = rng.permutation(len(actions))
        total_weight = float(step_weights.sum())
        optimizer.zero_grad(set_to_none=True)
        training_totals = {
            "loss": 0.0,
            "policy_loss": 0.0,
            "entropy": 0.0,
        }
        for start in range(0, len(order), minibatch_size):
            indices = order[start : start + minibatch_size]
            obs = torch.as_tensor(observations[indices], device=device_obj)
            mask = torch.as_tensor(
                legal_masks[indices].reshape(-1, cfg.num_cells, cfg.num_cells),
                dtype=torch.bool,
                device=device_obj,
            )
            action = torch.as_tensor(actions[indices], dtype=torch.long, device=device_obj)
            old_log = torch.as_tensor(old_log_probs[indices], device=device_obj)
            advantage = torch.as_tensor(advantages[indices], device=device_obj)
            weight = torch.as_tensor(step_weights[indices], device=device_obj)
            batch_weight = weight.sum().clamp_min(1.0e-12)
            output = network(obs)
            _source, _destination, raw_joint = factorized_policy_components(output, mask)
            with torch.no_grad():
                anchor_output = anchor_network(obs)
                _as, _ad, anchor_raw_joint = factorized_policy_components(
                    anchor_output, mask
                )
            joint = _runtime_policy_straight_through(
                raw_joint,
                mask,
                players[indices],
                cfg=cfg,
                mode=deployment_mode,
                threshold=deployment_threshold,
                bins=deployment_bins,
                support_raw_joint=(
                    anchor_raw_joint
                    if deployment_mode == "anchored_budgeted"
                    else None
                ),
                support_mask=(
                    torch.as_tensor(
                        stored_supports[indices],
                        dtype=torch.bool,
                        device=device_obj,
                    )
                    if stored_supports is not None
                    else None
                ),
            )
            current_log = torch.log(
                joint.gather(1, action.unsqueeze(-1)).squeeze(-1).clamp_min(1.0e-12)
            )
            ratio = torch.exp(current_log - old_log)
            unclipped = ratio * advantage
            clipped = torch.clamp(
                ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon
            ) * advantage
            policy_loss = -(
                weight * torch.minimum(unclipped, clipped)
            ).sum() / batch_weight
            entropy_per_row = -(
                joint * torch.log(joint.clamp_min(1.0e-12))
            ).sum(dim=-1)
            entropy = (weight * entropy_per_row).sum() / batch_weight
            anchor_runtime = _runtime_policy_straight_through(
                anchor_raw_joint,
                mask,
                players[indices],
                cfg=cfg,
                mode=deployment_mode,
                threshold=deployment_threshold,
                bins=deployment_bins,
                support_raw_joint=(
                    anchor_raw_joint
                    if deployment_mode == "anchored_budgeted"
                    else None
                ),
                support_mask=(
                    torch.as_tensor(
                        stored_supports[indices],
                        dtype=torch.bool,
                        device=device_obj,
                    )
                    if stored_supports is not None
                    else None
                ),
            )
            anchor_kl_per_row = (
                anchor_runtime
                * (
                    torch.log(anchor_runtime.clamp_min(1.0e-12))
                    - torch.log(joint.clamp_min(1.0e-12))
                )
            ).sum(dim=-1)
            anchor_kl = (weight * anchor_kl_per_row).sum() / batch_weight
            loss = (
                policy_loss
                - entropy_coefficient * entropy
                + anchor_kl_coefficient * anchor_kl
            )
            scale = batch_weight / total_weight
            (loss * scale).backward()
            for key, value in (
                ("loss", loss),
                ("policy_loss", policy_loss),
                ("entropy", entropy),
            ):
                training_totals[key] += float(value.detach().cpu()) * float(
                    batch_weight.detach().cpu()
                )
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            network.parameters(), gradient_clip
        )
        optimizer.step()

        result = {
            key: value / total_weight for key, value in training_totals.items()
        }
        result.update(
            evaluate_grouped_teacher_policy_shift(
                network,
                anchor_network,
                nonempty,
                cfg=cfg,
                device=device,
                minibatch_size=minibatch_size,
                clip_epsilon=clip_epsilon,
                deployment_threshold=deployment_threshold,
                deployment_bins=deployment_bins,
                deployment_mode=deployment_mode,
            )
        )
        result["gradient_norm"] = float(torch.as_tensor(gradient_norm).cpu())
        result.update(group_stats)
        result.update(
            {
                "steps": float(len(actions)),
                "grpo_epochs": 1.0,
                "optimizer_steps": 1.0,
                "rollout_games": float(len(nonempty)),
                "rollout_wins": float(sum(t.outcome > 0 for t in nonempty)),
                "rollout_losses": float(sum(t.outcome < 0 for t in nonempty)),
                "rollout_draws": float(sum(t.outcome == 0 for t in nonempty)),
                "rollout_mean_length": float(
                    np.mean([t.length for t in nonempty])
                ),
                "rollout_combat_rate": float(
                    sum(t.combats for t in nonempty)
                    / max(sum(t.length for t in nonempty), 1)
                ),
            }
        )
        return result

    metrics: list[dict[str, float]] = []
    completed_epochs = 0
    for _epoch in range(epochs):
        order = rng.permutation(len(actions))
        epoch_behavior_kl: list[float] = []
        for start in range(0, len(order), minibatch_size):
            indices = order[start : start + minibatch_size]
            obs = torch.as_tensor(observations[indices], device=device_obj)
            mask = torch.as_tensor(
                legal_masks[indices].reshape(-1, cfg.num_cells, cfg.num_cells),
                dtype=torch.bool,
                device=device_obj,
            )
            action = torch.as_tensor(actions[indices], dtype=torch.long, device=device_obj)
            old_log = torch.as_tensor(old_log_probs[indices], device=device_obj)
            advantage = torch.as_tensor(advantages[indices], device=device_obj)
            weight = torch.as_tensor(step_weights[indices], device=device_obj)
            normalizer = weight.sum().clamp_min(1.0e-12)
            output = network(obs)
            _source, _destination, raw_joint = factorized_policy_components(output, mask)
            with torch.no_grad():
                anchor_output = anchor_network(obs)
                _as, _ad, anchor_raw_joint = factorized_policy_components(
                    anchor_output, mask
                )
            joint = _runtime_policy_straight_through(
                raw_joint,
                mask,
                players[indices],
                cfg=cfg,
                mode=deployment_mode,
                threshold=deployment_threshold,
                bins=deployment_bins,
                support_raw_joint=(
                    anchor_raw_joint
                    if deployment_mode == "anchored_budgeted"
                    else None
                ),
                support_mask=(
                    torch.as_tensor(
                        stored_supports[indices],
                        dtype=torch.bool,
                        device=device_obj,
                    )
                    if stored_supports is not None
                    else None
                ),
            )
            current_log = torch.log(
                joint.gather(1, action.unsqueeze(-1)).squeeze(-1).clamp_min(1.0e-12)
            )
            ratio = torch.exp(current_log - old_log)
            unclipped = ratio * advantage
            clipped = torch.clamp(
                ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon
            ) * advantage
            policy_loss = -(
                weight * torch.minimum(unclipped, clipped)
            ).sum() / normalizer
            entropy_per_row = -(
                joint * torch.log(joint.clamp_min(1.0e-12))
            ).sum(dim=-1)
            entropy = (weight * entropy_per_row).sum() / normalizer
            anchor_deployed = _runtime_policy_straight_through(
                anchor_raw_joint,
                mask,
                players[indices],
                cfg=cfg,
                mode=deployment_mode,
                threshold=deployment_threshold,
                bins=deployment_bins,
                support_raw_joint=(
                    anchor_raw_joint
                    if deployment_mode == "anchored_budgeted"
                    else None
                ),
                support_mask=(
                    torch.as_tensor(
                        stored_supports[indices],
                        dtype=torch.bool,
                        device=device_obj,
                    )
                    if stored_supports is not None
                    else None
                ),
            )
            anchor_kl_per_row = (
                anchor_deployed
                * (
                    torch.log(anchor_deployed.clamp_min(1.0e-12))
                    - torch.log(joint.clamp_min(1.0e-12))
                )
            ).sum(dim=-1)
            anchor_kl = (weight * anchor_kl_per_row).sum() / normalizer
            support_change = (
                (joint.detach() > 0.0) != (anchor_deployed > 0.0)
            ).any(dim=-1).float()
            deployment_support_change = (
                weight * support_change
            ).sum() / normalizer
            loss = (
                policy_loss
                - entropy_coefficient * entropy
                + anchor_kl_coefficient * anchor_kl
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                network.parameters(), gradient_clip
            )
            optimizer.step()
            log_ratio = current_log - old_log
            behavior_kl_per_row = (torch.exp(log_ratio) - 1.0) - log_ratio
            behavior_kl = (
                weight * behavior_kl_per_row
            ).sum().clamp_min(0.0) / normalizer
            epoch_behavior_kl.append(float(behavior_kl.detach().cpu()))
            metrics.append(
                {
                    "loss": float(loss.detach().cpu()),
                    "policy_loss": float(policy_loss.detach().cpu()),
                    "entropy": float(entropy.detach().cpu()),
                    "anchor_kl": float(anchor_kl.detach().cpu()),
                    "behavior_kl": float(behavior_kl.detach().cpu()),
                    "clip_fraction": float(
                        (
                            weight
                            * ((ratio - 1.0).abs() > clip_epsilon).float()
                        ).sum().detach().cpu()
                        / float(normalizer.detach().cpu())
                    ),
                    "deployment_support_change": float(
                        deployment_support_change.detach().cpu()
                    ),
                    "gradient_norm": float(torch.as_tensor(gradient_norm).cpu()),
                }
            )
        completed_epochs += 1
        if target_behavior_kl > 0.0 and np.mean(epoch_behavior_kl) > target_behavior_kl:
            break
    result = {
        key: float(np.mean([metric[key] for metric in metrics]))
        for key in metrics[0]
    }
    result.update(group_stats)
    result.update(
        {
            "steps": float(len(actions)),
            "grpo_epochs": float(completed_epochs),
            "rollout_games": float(len(nonempty)),
            "rollout_wins": float(sum(t.outcome > 0 for t in nonempty)),
            "rollout_losses": float(sum(t.outcome < 0 for t in nonempty)),
            "rollout_draws": float(sum(t.outcome == 0 for t in nonempty)),
            "rollout_mean_length": float(np.mean([t.length for t in nonempty])),
            "rollout_combat_rate": float(
                sum(t.combats for t in nonempty)
                / max(sum(t.length for t in nonempty), 1)
            ),
        }
    )
    return result
