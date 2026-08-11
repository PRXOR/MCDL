"""Common-layout trajectory preference optimization for R-NaD policies."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..agents.rnad_network import factorized_policy_components
from .rnad_teacher_ppo import (
    TeacherPPOTrajectory,
    _runtime_policy_straight_through,
)


def grouped_trajectory_preferences(
    trajectories: list[TeacherPPOTrajectory],
) -> dict[str, np.ndarray]:
    """Pair higher-outcome and lower-outcome replicas with equal group mass."""
    if not trajectories:
        raise ValueError("trajectory preferences require rollouts")
    group_to_indices: dict[int, list[int]] = {}
    for index, trajectory in enumerate(trajectories):
        if trajectory.group_id < 0:
            raise ValueError("trajectory preference rollout has no group id")
        group_to_indices.setdefault(trajectory.group_id, []).append(index)
    preferred: list[int] = []
    rejected: list[int] = []
    weights: list[float] = []
    groups: list[int] = []
    for group_id, indices in group_to_indices.items():
        pairs = []
        for left_offset, left in enumerate(indices[:-1]):
            for right in indices[left_offset + 1 :]:
                difference = trajectories[left].outcome - trajectories[right].outcome
                if difference > 0.0:
                    pairs.append((left, right))
                elif difference < 0.0:
                    pairs.append((right, left))
        if not pairs:
            continue
        weight = 1.0 / len(pairs)
        for better, worse in pairs:
            preferred.append(better)
            rejected.append(worse)
            weights.append(weight)
            groups.append(group_id)
    if not preferred:
        raise ValueError("trajectory rollouts contain no mixed-outcome preferences")
    return {
        "preferred": np.asarray(preferred, dtype=np.int64),
        "rejected": np.asarray(rejected, dtype=np.int64),
        "weights": np.asarray(weights, dtype=np.float32),
        "group_ids": np.asarray(groups, dtype=np.int64),
    }


def _preference_batch_loss(
    network,
    anchor_network,
    trajectories,
    preferences,
    pair_indices,
    *,
    cfg,
    device,
    beta,
    anchor_kl_coefficient,
    deployment_mode,
    deployment_threshold,
    deployment_bins,
):
    preferred = preferences["preferred"][pair_indices]
    rejected = preferences["rejected"][pair_indices]
    trajectory_indices = np.unique(np.concatenate([preferred, rejected]))
    local_by_global = {
        int(global_index): local
        for local, global_index in enumerate(trajectory_indices.tolist())
    }
    selected = [trajectories[int(index)] for index in trajectory_indices]
    lengths = np.asarray([len(item.actions) for item in selected], dtype=np.int64)
    if np.any(lengths <= 0):
        raise ValueError("trajectory DPO cannot train on empty trajectories")
    observations = np.concatenate([item.observations for item in selected])
    legal_masks = np.concatenate([item.legal_masks for item in selected])
    actions = np.concatenate([item.actions for item in selected])
    old_log_probs = np.concatenate([item.behavior_log_probs for item in selected])
    players = np.concatenate(
        [
            np.full(len(item.actions), item.model_player, dtype=np.int8)
            for item in selected
        ]
    )
    support_presence = [item.deployment_supports is not None for item in selected]
    if any(support_presence) and not all(support_presence):
        raise ValueError("trajectory DPO batch mixes stored and reconstructed supports")
    stored_supports = (
        np.concatenate(
            [np.asarray(item.deployment_supports, dtype=bool) for item in selected]
        )
        if all(support_presence)
        else None
    )
    row_trajectory = np.repeat(np.arange(len(selected)), lengths)
    device_obj = torch.device(device)
    observation = torch.as_tensor(observations, device=device_obj)
    mask = torch.as_tensor(
        legal_masks.reshape(-1, cfg.num_cells, cfg.num_cells),
        dtype=torch.bool,
        device=device_obj,
    )
    action = torch.as_tensor(actions, dtype=torch.long, device=device_obj)
    old_log = torch.as_tensor(old_log_probs, device=device_obj)
    output = network(observation)
    _source, _destination, raw_joint = factorized_policy_components(output, mask)
    with torch.no_grad():
        anchor_output = anchor_network(observation)
        _as, _ad, anchor_raw = factorized_policy_components(anchor_output, mask)
    joint = _runtime_policy_straight_through(
        raw_joint,
        mask,
        players,
        cfg=cfg,
        mode=deployment_mode,
        threshold=deployment_threshold,
        bins=deployment_bins,
        support_raw_joint=(
            anchor_raw if deployment_mode == "anchored_budgeted" else None
        ),
        support_mask=(
            torch.as_tensor(stored_supports, dtype=torch.bool, device=device_obj)
            if stored_supports is not None
            else None
        ),
    )
    current_log = torch.log(
        joint.gather(1, action.unsqueeze(-1)).squeeze(-1).clamp_min(1.0e-12)
    )
    with torch.no_grad():
        anchor_runtime = _runtime_policy_straight_through(
            anchor_raw,
            mask,
            players,
            cfg=cfg,
            mode=deployment_mode,
            threshold=deployment_threshold,
            bins=deployment_bins,
            support_raw_joint=(
                anchor_raw if deployment_mode == "anchored_budgeted" else None
            ),
            support_mask=(
                torch.as_tensor(stored_supports, dtype=torch.bool, device=device_obj)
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
    row_index = torch.as_tensor(row_trajectory, dtype=torch.long, device=device_obj)
    length_tensor = torch.as_tensor(lengths, dtype=torch.float32, device=device_obj)
    sequence_log_ratio = torch.zeros(len(selected), device=device_obj)
    sequence_log_ratio.index_add_(0, row_index, current_log - old_log)
    sequence_log_ratio /= length_tensor
    sequence_anchor_kl = torch.zeros(len(selected), device=device_obj)
    sequence_anchor_kl.index_add_(0, row_index, anchor_kl_per_row)
    sequence_anchor_kl /= length_tensor

    preferred_local = torch.as_tensor(
        [local_by_global[int(index)] for index in preferred],
        dtype=torch.long,
        device=device_obj,
    )
    rejected_local = torch.as_tensor(
        [local_by_global[int(index)] for index in rejected],
        dtype=torch.long,
        device=device_obj,
    )
    weights = torch.as_tensor(
        preferences["weights"][pair_indices], device=device_obj
    )
    normalizer = weights.sum().clamp_min(1.0e-12)
    margins = (
        sequence_log_ratio[preferred_local] - sequence_log_ratio[rejected_local]
    )
    preference_loss = (weights * F.softplus(-beta * margins)).sum() / normalizer
    pair_anchor_kl = 0.5 * (
        sequence_anchor_kl[preferred_local] + sequence_anchor_kl[rejected_local]
    )
    anchor_kl = (weights * pair_anchor_kl).sum() / normalizer
    loss = preference_loss + float(anchor_kl_coefficient) * anchor_kl
    metrics = {
        "loss": loss,
        "preference_loss": preference_loss,
        "anchor_kl": anchor_kl,
        "preference_accuracy": (
            weights * (margins > 0.0).float()
        ).sum()
        / normalizer,
        "mean_sequence_margin": (weights * margins).sum() / normalizer,
    }
    return loss, metrics, float(normalizer.detach().cpu())


def train_grouped_trajectory_dpo(
    network,
    anchor_network,
    optimizer,
    trajectories: list[TeacherPPOTrajectory],
    *,
    cfg,
    device: str,
    pair_minibatch_size: int,
    beta: float,
    anchor_kl_coefficient: float,
    gradient_clip: float,
    deployment_mode: str,
    deployment_threshold: float,
    deployment_bins: int,
    seed: int,
) -> dict[str, float]:
    if pair_minibatch_size <= 0 or beta <= 0.0 or gradient_clip <= 0.0:
        raise ValueError("trajectory DPO dimensions must be positive")
    preferences = grouped_trajectory_preferences(trajectories)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(preferences["preferred"]))
    total_weight = float(preferences["weights"].sum())
    optimizer.zero_grad(set_to_none=True)
    totals: dict[str, float] = {}
    for start in range(0, len(order), pair_minibatch_size):
        pair_indices = order[start : start + pair_minibatch_size]
        loss, metrics, batch_weight = _preference_batch_loss(
            network,
            anchor_network,
            trajectories,
            preferences,
            pair_indices,
            cfg=cfg,
            device=device,
            beta=beta,
            anchor_kl_coefficient=anchor_kl_coefficient,
            deployment_mode=deployment_mode,
            deployment_threshold=deployment_threshold,
            deployment_bins=deployment_bins,
        )
        (loss * (batch_weight / total_weight)).backward()
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().cpu()) * batch_weight
    gradient_norm = torch.nn.utils.clip_grad_norm_(network.parameters(), gradient_clip)
    optimizer.step()
    return {
        **{key: value / total_weight for key, value in totals.items()},
        "gradient_norm": float(torch.as_tensor(gradient_norm).cpu()),
        "preference_pairs": float(len(preferences["preferred"])),
        "preference_groups": float(len(np.unique(preferences["group_ids"]))),
        "optimizer_steps": 1.0,
    }
