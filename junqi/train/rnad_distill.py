"""Search-policy distillation helpers for the factorized R-NaD network."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..agents.rnad_network import RNaDNetworkOutput, factorized_policy_components
from ..game import encoding
from ..game.config import GameConfig


def merge_search_datasets(datasets: list[dict]) -> dict[str, np.ndarray]:
    """Merge search shards while padding their sparse ranked-action widths."""
    if not datasets:
        raise ValueError("at least one search dataset is required")
    widths = []
    for data in datasets:
        actions = np.asarray(data["topk_actions"])
        scores = np.asarray(data["topk_scores"])
        if actions.ndim != 2 or actions.shape != scores.shape:
            raise ValueError("search dataset ranked-action shape mismatch")
        widths.append(actions.shape[1])
    target_width = max(widths)
    padded = []
    for data, width in zip(datasets, widths, strict=True):
        current = dict(data)
        if width < target_width:
            rows = len(current["topk_actions"])
            actions = np.full((rows, target_width), -1, dtype=np.int64)
            scores = np.full((rows, target_width), -np.inf, dtype=np.float32)
            actions[:, :width] = np.asarray(current["topk_actions"])
            scores[:, :width] = np.asarray(current["topk_scores"])
            current["topk_actions"] = actions
            current["topk_scores"] = scores
        padded.append(current)

    rows = len(padded[0]["action"])
    keys = [
        key
        for key, value in padded[0].items()
        if np.asarray(value).ndim > 0 and np.asarray(value).shape[0] == rows
    ]
    merged = {}
    for key in keys:
        values = [np.asarray(data[key]) for data in padded]
        try:
            merged[key] = np.concatenate(values, axis=0)
        except ValueError as exc:
            raise ValueError(f"search dataset field {key!r} shape mismatch") from exc
    return merged


def confidence_weight_vote_search_dataset(data: dict) -> dict:
    """Apply agreement/margin confidence weights to a belief-vote shard."""
    actions = np.asarray(data["topk_actions"], dtype=np.int64)
    scores = np.asarray(data["topk_scores"], dtype=np.float32)
    selected = np.asarray(data["action"], dtype=np.int64)
    agreement = np.asarray(data["label_agreement"], dtype=np.float32)
    margin = np.asarray(data["label_margin"], dtype=np.float32)
    samples = np.asarray(data["label_samples"], dtype=np.int64)
    rows = len(selected)
    if actions.ndim != 2 or actions.shape != scores.shape:
        raise ValueError("vote dataset ranked-action shape mismatch")
    for name, values in (
        ("agreement", agreement),
        ("margin", margin),
        ("samples", samples),
    ):
        if values.shape != (rows,):
            raise ValueError(f"vote dataset {name} shape mismatch")
    if np.any(actions[:, 0] != selected) or np.any(samples <= 0):
        raise ValueError("vote dataset plurality action or sample count is invalid")
    if np.any(~np.isfinite(scores[:, 0])):
        raise ValueError("vote dataset plurality score must be finite")

    confidence = agreement * np.maximum(margin, 1.0 / samples)
    confidence = np.clip(confidence, 0.0, 1.0).astype(np.float32)
    result = dict(data)
    result["sample_weight"] = confidence
    result["sample_weight_mode"] = np.asarray("agreement_margin")
    return result


def harden_vote_search_dataset(data: dict) -> dict:
    """Convert sparse belief votes to confidence-weighted plurality labels."""
    result = confidence_weight_vote_search_dataset(data)
    scores = np.asarray(result["topk_scores"], dtype=np.float32)
    hardened_scores = np.full_like(scores, -np.inf)
    hardened_scores[:, 0] = 0.0
    result["topk_scores"] = hardened_scores
    result["target_mode"] = np.asarray("hard_vote")
    return result


def canonicalize_search_dataset(
    data,
    cfg: GameConfig,
    *,
    temperature: float = 1.0,
    eagerness_alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if eagerness_alpha <= 0.0:
        raise ValueError("eagerness alpha must be positive")
    observations = np.asarray(data["obs"], dtype=np.float32)
    masks = np.asarray(data["action_mask"], dtype=bool)
    players = np.asarray(data["player"], dtype=np.int64)
    top_actions = np.asarray(data["topk_actions"], dtype=np.int64)
    top_scores = np.asarray(data["topk_scores"], dtype=np.float64)
    rows = observations.shape[0]
    if masks.shape != (rows, cfg.num_actions):
        raise ValueError("search dataset action-mask shape mismatch")
    if players.shape != (rows,) or top_actions.shape != top_scores.shape:
        raise ValueError("search dataset row shape mismatch")

    canonical_obs = np.empty_like(observations)
    canonical_masks = np.empty_like(masks)
    targets = np.zeros((rows, cfg.num_actions), dtype=np.float32)
    for row in range(rows):
        player = int(players[row])
        observation = observations[row].copy()
        if cfg.belief_version >= 4:
            planes = observation.reshape(encoding.obs_shape(cfg))
            progress_plane = encoding.no_combat_progress_plane(cfg)
            ratio = np.clip(planes[progress_plane], 0.0, 1.0)
            planes[progress_plane] = 1.0 - np.power(
                1.0 - ratio, eagerness_alpha
            )
        canonical_obs[row] = encoding.canonicalize_observation(
            observation, cfg, player
        )
        canonical_masks[row] = encoding.canonicalize_mask(masks[row], cfg, player)
        valid = top_actions[row] >= 0
        actions = top_actions[row, valid]
        scores = top_scores[row, valid]
        if len(actions) == 0:
            raise ValueError("search dataset row has no ranked action")
        finite = np.isfinite(scores)
        actions = actions[finite]
        scores = scores[finite]
        if len(actions) == 0:
            raise ValueError("search dataset row has no finite ranked score")
        shifted = (scores - scores.max()) / temperature
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum()
        for action, probability in zip(actions, probabilities, strict=True):
            canonical_action = encoding.canonicalize_action(int(action), cfg, player)
            if not canonical_masks[row, canonical_action]:
                raise ValueError("search dataset contains an illegal ranked action")
            targets[row, canonical_action] += float(probability)
    return {
        "observations": canonical_obs,
        "legal_masks": canonical_masks,
        "players": players.astype(np.int8),
        "policy_targets": targets,
        "value_targets": np.asarray(
            [
                0.0
                if int(winner) < 0
                else (1.0 if int(winner) == int(player) else -1.0)
                for winner, player in zip(data["winner"], players, strict=True)
            ],
            dtype=np.float32,
        ),
        "sample_weights": np.asarray(
            data.get("sample_weight", np.ones(rows)), dtype=np.float32
        ),
        "game_ids": np.asarray(data["game_id"], dtype=np.int64),
    }


def canonicalize_search_preferences(
    data,
    cfg: GameConfig,
    *,
    eagerness_alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    """Canonicalize ranked search actions without assigning zero to unsearched moves."""
    base = canonicalize_search_dataset(
        data, cfg, eagerness_alpha=eagerness_alpha
    )
    players = np.asarray(data["player"], dtype=np.int64)
    top_actions = np.asarray(data["topk_actions"], dtype=np.int64)
    top_scores = np.asarray(data["topk_scores"], dtype=np.float64)
    ranked = np.full(top_actions.shape, -1, dtype=np.int64)
    for row in range(len(players)):
        valid = (top_actions[row] >= 0) & np.isfinite(top_scores[row])
        actions = top_actions[row, valid]
        scores = top_scores[row, valid]
        order = np.argsort(-scores, kind="stable")
        for column, action in enumerate(actions[order]):
            canonical_action = encoding.canonicalize_action(
                int(action), cfg, int(players[row])
            )
            if not base["legal_masks"][row, canonical_action]:
                raise ValueError("search preference contains an illegal ranked action")
            ranked[row, column] = canonical_action
    base["ranked_actions"] = ranked
    return base


def canonicalize_gate_distillation_dataset(
    data, cfg: GameConfig
) -> dict[str, np.ndarray]:
    """Canonicalize gate trajectories while keeping fallback rows anchor-only."""
    observations = np.asarray(data["obs"], dtype=np.float32)
    masks = np.asarray(data["action_mask"], dtype=bool)
    players = np.asarray(data["player"], dtype=np.int64)
    teacher_actions = np.asarray(data["teacher_action"], dtype=np.int64)
    student_actions = np.asarray(data["student_action"], dtype=np.int64)
    overrides = np.asarray(data["gate_override"], dtype=bool)
    rows = observations.shape[0]
    if masks.shape != (rows, cfg.num_actions):
        raise ValueError("gate dataset action-mask shape mismatch")
    for name, values in (
        ("player", players),
        ("teacher_action", teacher_actions),
        ("student_action", student_actions),
        ("gate_override", overrides),
    ):
        if values.shape != (rows,):
            raise ValueError(f"gate dataset {name} row shape mismatch")

    canonical_obs = np.empty_like(observations)
    canonical_masks = np.empty_like(masks)
    canonical_teacher = np.full(rows, -1, dtype=np.int64)
    canonical_student = np.empty(rows, dtype=np.int64)
    for row in range(rows):
        player = int(players[row])
        if player not in (0, 1):
            raise ValueError("gate dataset player must be 0 or 1")
        canonical_obs[row] = encoding.canonicalize_observation(
            observations[row], cfg, player
        )
        canonical_masks[row] = encoding.canonicalize_mask(masks[row], cfg, player)
        canonical_student[row] = encoding.canonicalize_action(
            int(student_actions[row]), cfg, player
        )
        if not canonical_masks[row, canonical_student[row]]:
            raise ValueError("gate dataset contains an illegal student action")
        if teacher_actions[row] >= 0:
            canonical_teacher[row] = encoding.canonicalize_action(
                int(teacher_actions[row]), cfg, player
            )
            if not canonical_masks[row, canonical_teacher[row]]:
                raise ValueError("gate dataset contains an illegal teacher action")
        if overrides[row] and canonical_teacher[row] < 0:
            raise ValueError("gate override row has no teacher action")
        if overrides[row] and canonical_teacher[row] == canonical_student[row]:
            raise ValueError("gate override row has identical teacher/student actions")
    return {
        "observations": canonical_obs,
        "legal_masks": canonical_masks,
        "teacher_actions": canonical_teacher,
        "student_actions": canonical_student,
        "gate_overrides": overrides,
        "sample_weights": np.asarray(
            data.get("sample_weight", np.ones(rows)), dtype=np.float32
        ),
        "game_ids": np.asarray(data["game_id"], dtype=np.int64),
    }


def canonicalize_gate_behavior_dataset(
    data, cfg: GameConfig
) -> dict[str, np.ndarray]:
    """Canonicalize sparse final-action distributions emitted by a gate policy."""
    base = canonicalize_gate_distillation_dataset(data, cfg)
    players = np.asarray(data["player"], dtype=np.int64)
    actions = np.asarray(data["behavior_top_actions"], dtype=np.int64)
    probabilities = np.asarray(
        data["behavior_top_probabilities"], dtype=np.float32
    )
    sampling_probability = np.asarray(
        data["sampling_probability"], dtype=np.float32
    )
    rows = len(players)
    if actions.ndim != 2 or actions.shape != probabilities.shape:
        raise ValueError("gate behavior sparse-policy shape mismatch")
    if actions.shape[0] != rows or sampling_probability.shape != (rows,):
        raise ValueError("gate behavior row shape mismatch")
    if np.any(sampling_probability <= 0.0) or np.any(
        sampling_probability > 1.0
    ):
        raise ValueError("gate behavior sampling probabilities must be in (0, 1]")

    canonical_actions = np.full_like(actions, -1)
    for row in range(rows):
        valid = actions[row] >= 0
        if not np.any(valid):
            raise ValueError("gate behavior row has empty support")
        if np.any(~np.isfinite(probabilities[row])) or np.any(
            probabilities[row] < 0.0
        ):
            raise ValueError("gate behavior probabilities must be finite and non-negative")
        if not np.isclose(float(probabilities[row, valid].sum()), 1.0, atol=1.0e-5):
            raise ValueError("gate behavior probabilities must sum to one")
        for column in np.flatnonzero(valid):
            canonical_action = encoding.canonicalize_action(
                int(actions[row, column]), cfg, int(players[row])
            )
            if not base["legal_masks"][row, canonical_action]:
                raise ValueError("gate behavior contains an illegal action")
            canonical_actions[row, column] = canonical_action
    base["behavior_actions"] = canonical_actions
    base["behavior_probabilities"] = probabilities
    base["sampling_probabilities"] = sampling_probability
    base["state_weights"] = np.reciprocal(sampling_probability).astype(np.float32)
    return base


def augment_preferences_horizontal_mirror(
    arrays: dict[str, np.ndarray], cfg: GameConfig
) -> dict[str, np.ndarray]:
    """Double canonical preference rows with the board's left-right symmetry."""
    if cfg.board_type != "junqi":
        raise ValueError("horizontal preference augmentation currently requires junqi")
    rows = len(arrays["observations"])
    action_map = np.empty(cfg.num_actions, dtype=np.int64)
    for action in range(cfg.num_actions):
        source, destination = divmod(action, cfg.num_cells)
        source_row, source_col = divmod(source, cfg.width)
        destination_row, destination_col = divmod(destination, cfg.width)
        mirrored_source = source_row * cfg.width + (cfg.width - 1 - source_col)
        mirrored_destination = (
            destination_row * cfg.width + (cfg.width - 1 - destination_col)
        )
        action_map[action] = mirrored_source * cfg.num_cells + mirrored_destination

    observations = arrays["observations"].reshape(rows, *encoding.obs_shape(cfg))
    mirrored_observations = np.flip(observations, axis=3).copy().reshape(
        rows, -1
    )
    mirrored_masks = np.zeros_like(arrays["legal_masks"])
    mirrored_masks[:, action_map] = arrays["legal_masks"]
    mirrored_targets = np.zeros_like(arrays["policy_targets"])
    mirrored_targets[:, action_map] = arrays["policy_targets"]
    mirrored_ranked = arrays["ranked_actions"].copy()
    valid = mirrored_ranked >= 0
    mirrored_ranked[valid] = action_map[mirrored_ranked[valid]]

    result: dict[str, np.ndarray] = {}
    for key, values in arrays.items():
        if key == "observations":
            mirrored = mirrored_observations
        elif key == "legal_masks":
            mirrored = mirrored_masks
        elif key == "policy_targets":
            mirrored = mirrored_targets
        elif key == "ranked_actions":
            mirrored = mirrored_ranked
        else:
            mirrored = values.copy()
        result[key] = np.concatenate([values, mirrored], axis=0)
    return result


def factorized_preference_loss(
    output: RNaDNetworkOutput,
    reference_output: RNaDNetworkOutput,
    conditional_mask: torch.Tensor,
    ranked_actions: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    beta: float,
    anchor_kl_coefficient: float,
    sft_coefficient: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """DPO-style ranked-action update around a frozen reference policy."""
    if beta <= 0.0:
        raise ValueError("preference beta must be positive")
    _source, _destination, joint = factorized_policy_components(
        output, conditional_mask
    )
    with torch.no_grad():
        _rs, _rd, reference_joint = factorized_policy_components(
            reference_output, conditional_mask
        )
    current_log = torch.log(joint.clamp_min(1.0e-12))
    reference_log = torch.log(reference_joint.clamp_min(1.0e-12))
    winner = ranked_actions[:, :1]
    losers = ranked_actions[:, 1:]
    valid = losers >= 0
    safe_losers = losers.clamp_min(0)
    current_winner = current_log.gather(1, winner).expand_as(losers)
    current_loser = current_log.gather(1, safe_losers)
    reference_winner = reference_log.gather(1, winner).expand_as(losers)
    reference_loser = reference_log.gather(1, safe_losers)
    preference_logit = beta * (
        (current_winner - current_loser)
        - (reference_winner - reference_loser)
    )
    pair_weights = sample_weights.clamp_min(0.0).unsqueeze(-1) * valid
    pair_normalizer = pair_weights.sum().clamp_min(1.0e-12)
    preference_loss = (
        pair_weights * F.softplus(-preference_logit)
    ).sum() / pair_normalizer

    row_weights = sample_weights.clamp_min(0.0)
    row_normalizer = row_weights.sum().clamp_min(1.0e-12)
    anchor_kl_per_row = (
        reference_joint * (reference_log - current_log)
    ).sum(dim=-1)
    anchor_kl = (
        (row_weights * anchor_kl_per_row).sum() / row_normalizer
    ).clamp_min(0.0)
    winner_log = current_log.gather(1, winner).squeeze(-1)
    sft_loss = -(row_weights * winner_log).sum() / row_normalizer
    loss = (
        preference_loss
        + float(anchor_kl_coefficient) * anchor_kl
        + float(sft_coefficient) * sft_loss
    )
    with torch.no_grad():
        preference_accuracy = (
            pair_weights * (current_winner > current_loser).float()
        ).sum() / pair_normalizer
        relative_margin = (
            pair_weights
            * (
                (current_winner - current_loser)
                - (reference_winner - reference_loser)
            )
        ).sum() / pair_normalizer
    return loss, {
        "preference_loss": preference_loss,
        "anchor_kl": anchor_kl,
        "sft_loss": sft_loss,
        "preference_accuracy": preference_accuracy,
        "relative_margin": relative_margin,
    }


def anchored_deployment_preference_loss(
    output: RNaDNetworkOutput,
    reference_output: RNaDNetworkOutput,
    conditional_mask: torch.Tensor,
    ranked_actions: torch.Tensor,
    sample_weights: torch.Tensor,
    players: np.ndarray,
    *,
    cfg: GameConfig,
    threshold: float,
    bins: int,
    beta: float,
    anchor_kl_coefficient: float,
    sft_coefficient: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Rank recovered actions inside a frozen exact-deployment support set."""
    from .rnad_teacher_ppo import _runtime_policy_straight_through

    if beta <= 0.0:
        raise ValueError("preference beta must be positive")
    _source, _destination, raw_joint = factorized_policy_components(
        output, conditional_mask
    )
    with torch.no_grad():
        _rs, _rd, reference_raw = factorized_policy_components(
            reference_output, conditional_mask
        )
    current = _runtime_policy_straight_through(
        raw_joint,
        conditional_mask,
        players,
        cfg=cfg,
        mode="anchored_budgeted",
        threshold=threshold,
        bins=bins,
        support_raw_joint=reference_raw,
    )
    reference = _runtime_policy_straight_through(
        reference_raw,
        conditional_mask,
        players,
        cfg=cfg,
        mode="anchored_budgeted",
        threshold=threshold,
        bins=bins,
        support_raw_joint=reference_raw,
    )
    current_log = torch.log(current.clamp_min(1.0e-12))
    reference_log = torch.log(reference.clamp_min(1.0e-12))

    valid_rank = ranked_actions >= 0
    safe_ranked = ranked_actions.clamp_min(0)
    in_support = reference.gather(1, safe_ranked) > 0.0
    feasible_rank = valid_rank & in_support
    feasible_order = feasible_rank.to(torch.int64).cumsum(dim=-1)
    winner_position = feasible_rank.to(torch.int64).argmax(dim=-1, keepdim=True)
    winner = safe_ranked.gather(1, winner_position)
    has_winner = feasible_rank.any(dim=-1)
    pair_valid = feasible_rank & (feasible_order > 1)

    current_winner = current_log.gather(1, winner).expand_as(safe_ranked)
    current_loser = current_log.gather(1, safe_ranked)
    reference_winner = reference_log.gather(1, winner).expand_as(safe_ranked)
    reference_loser = reference_log.gather(1, safe_ranked)
    preference_logit = beta * (
        (current_winner - current_loser)
        - (reference_winner - reference_loser)
    )
    row_weights = sample_weights.clamp_min(0.0)
    pair_weights = row_weights.unsqueeze(-1) * pair_valid
    pair_normalizer = pair_weights.sum().clamp_min(1.0e-12)
    preference_loss = (
        pair_weights * F.softplus(-preference_logit)
    ).sum() / pair_normalizer

    row_normalizer = row_weights.sum().clamp_min(1.0e-12)
    anchor_kl_per_row = (
        reference * (reference_log - current_log)
    ).sum(dim=-1)
    anchor_kl = (
        (row_weights * anchor_kl_per_row).sum() / row_normalizer
    ).clamp_min(0.0)
    winner_weights = row_weights * has_winner
    winner_normalizer = winner_weights.sum().clamp_min(1.0e-12)
    winner_log = current_log.gather(1, winner).squeeze(-1)
    sft_loss = -(winner_weights * winner_log).sum() / winner_normalizer
    loss = (
        preference_loss
        + float(anchor_kl_coefficient) * anchor_kl
        + float(sft_coefficient) * sft_loss
    )
    with torch.no_grad():
        preference_accuracy = (
            pair_weights * (current_winner > current_loser).float()
        ).sum() / pair_normalizer
        relative_margin = (
            pair_weights
            * (
                (current_winner - current_loser)
                - (reference_winner - reference_loser)
            )
        ).sum() / pair_normalizer
        eligible_row_rate = (
            (row_weights * pair_valid.any(dim=-1)).sum() / row_normalizer
        )
    return loss, {
        "preference_loss": preference_loss,
        "anchor_kl": anchor_kl,
        "sft_loss": sft_loss,
        "preference_accuracy": preference_accuracy,
        "relative_margin": relative_margin,
        "eligible_row_rate": eligible_row_rate,
        "eligible_pairs_per_row": pair_valid.to(torch.float32).sum()
        / float(len(ranked_actions)),
    }


def anchored_deployment_distillation_loss(
    output: RNaDNetworkOutput,
    reference_output: RNaDNetworkOutput,
    conditional_mask: torch.Tensor,
    policy_targets: torch.Tensor,
    sample_weights: torch.Tensor,
    players: np.ndarray,
    *,
    cfg: GameConfig,
    threshold: float,
    bins: int,
    anchor_kl_coefficient: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Distill a behavior strategy after projection into frozen deployment support."""
    from .rnad_teacher_ppo import _runtime_policy_straight_through

    if anchor_kl_coefficient < 0.0:
        raise ValueError("anchor KL coefficient must be non-negative")
    _source, _destination, raw_joint = factorized_policy_components(
        output, conditional_mask
    )
    with torch.no_grad():
        _rs, _rd, reference_raw = factorized_policy_components(
            reference_output, conditional_mask
        )
    current = _runtime_policy_straight_through(
        raw_joint,
        conditional_mask,
        players,
        cfg=cfg,
        mode="anchored_budgeted",
        threshold=threshold,
        bins=bins,
        support_raw_joint=reference_raw,
    )
    reference = _runtime_policy_straight_through(
        reference_raw,
        conditional_mask,
        players,
        cfg=cfg,
        mode="anchored_budgeted",
        threshold=threshold,
        bins=bins,
        support_raw_joint=reference_raw,
    )
    target = policy_targets.reshape_as(current).clamp_min(0.0)
    support = reference > 0.0
    projected = torch.where(support, target, torch.zeros_like(target))
    target_coverage = projected.sum(dim=-1)
    eligible = target_coverage > 1.0e-12
    projected = projected / target_coverage.unsqueeze(-1).clamp_min(1.0e-12)

    current_log = torch.log(current.clamp_min(1.0e-12))
    reference_log = torch.log(reference.clamp_min(1.0e-12))
    target_log = torch.log(projected.clamp_min(1.0e-12))
    target_kl_per_row = (projected * (target_log - current_log)).sum(dim=-1)
    anchor_kl_per_row = (
        reference * (reference_log - current_log)
    ).sum(dim=-1)
    row_weights = sample_weights.clamp_min(0.0)
    effective_weights = row_weights * target_coverage * eligible
    effective_normalizer = effective_weights.sum().clamp_min(1.0e-12)
    row_normalizer = row_weights.sum().clamp_min(1.0e-12)
    target_kl = (
        effective_weights * target_kl_per_row
    ).sum() / effective_normalizer
    anchor_kl = (
        row_weights * anchor_kl_per_row
    ).sum() / row_normalizer
    loss = target_kl + float(anchor_kl_coefficient) * anchor_kl
    with torch.no_grad():
        target_top1 = projected.argmax(dim=-1)
        top1_accuracy = (
            effective_weights * (current.argmax(dim=-1) == target_top1).float()
        ).sum() / effective_normalizer
        total_variation = (
            effective_weights * 0.5 * (current - projected).abs().sum(dim=-1)
        ).sum() / effective_normalizer
        eligible_row_rate = (
            row_weights * eligible.float()
        ).sum() / row_normalizer
        mean_target_coverage = (
            row_weights * target_coverage
        ).sum() / row_normalizer
    return loss, {
        "target_kl": target_kl,
        "anchor_kl": anchor_kl,
        "top1_accuracy": top1_accuracy,
        "total_variation": total_variation,
        "eligible_row_rate": eligible_row_rate,
        "mean_target_coverage": mean_target_coverage,
    }


@torch.no_grad()
def evaluate_deployment_policy_shift(
    network,
    reference,
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    *,
    cfg: GameConfig,
    device: str,
    batch_size: int,
    threshold: float,
    bins: int,
    deployment_mode: str = "discrete",
) -> dict[str, float]:
    """Measure policy drift after the exact threshold/bin deployment transform."""
    from .rnad_teacher_ppo import (
        _batched_deployment_distribution,
        _runtime_policy_straight_through,
    )

    if len(indices) == 0:
        raise ValueError("deployment shift evaluation needs at least one row")
    network.eval()
    reference.eval()
    totals = {
        "forward_kl": 0.0,
        "total_variation": 0.0,
        "support_change": 0.0,
        "top1_change": 0.0,
    }
    total_weight = 0.0
    for start in range(0, len(indices), batch_size):
        rows = indices[start : start + batch_size]
        observation = torch.as_tensor(arrays["observations"][rows], device=device)
        legal = torch.as_tensor(
            arrays["legal_masks"][rows], dtype=torch.bool, device=device
        )
        conditional = legal.reshape(-1, cfg.num_cells, cfg.num_cells)
        weights = torch.as_tensor(
            arrays["sample_weights"][rows], dtype=torch.float32, device=device
        ).clamp_min(0.0)
        _s, _d, current_raw = factorized_policy_components(
            network(observation), conditional
        )
        _rs, _rd, reference_raw = factorized_policy_components(
            reference(observation), conditional
        )
        if deployment_mode == "anchored_budgeted":
            if "players" not in arrays:
                raise ValueError("anchored deployment audit requires players")
            players = np.asarray(arrays["players"])[rows]
            current = _runtime_policy_straight_through(
                current_raw,
                conditional,
                players,
                cfg=cfg,
                mode=deployment_mode,
                threshold=threshold,
                bins=bins,
                support_raw_joint=reference_raw,
            )
            anchor = _runtime_policy_straight_through(
                reference_raw,
                conditional,
                players,
                cfg=cfg,
                mode=deployment_mode,
                threshold=threshold,
                bins=bins,
                support_raw_joint=reference_raw,
            )
        elif deployment_mode == "discrete":
            current = _batched_deployment_distribution(
                current_raw, legal, threshold=threshold, bins=bins
            )
            anchor = _batched_deployment_distribution(
                reference_raw, legal, threshold=threshold, bins=bins
            )
        else:
            raise ValueError(f"unsupported deployment audit mode: {deployment_mode}")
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
        for key, value in values.items():
            totals[key] += float((weights * value).sum().cpu())
        total_weight += float(weights.sum().cpu())
    if total_weight <= 0.0:
        raise ValueError("deployment shift evaluation has zero total weight")
    return {key: value / total_weight for key, value in totals.items()}


def gate_distillation_loss(
    output: RNaDNetworkOutput,
    reference_output: RNaDNetworkOutput,
    conditional_mask: torch.Tensor,
    teacher_actions: torch.Tensor,
    student_actions: torch.Tensor,
    gate_overrides: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    beta: float,
    anchor_kl_coefficient: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """DPO on approved overrides plus forward KL on every recorded state."""
    if beta <= 0.0 or anchor_kl_coefficient < 0.0:
        raise ValueError("invalid gate distillation coefficients")
    _source, _destination, joint = factorized_policy_components(
        output, conditional_mask
    )
    with torch.no_grad():
        _rs, _rd, reference_joint = factorized_policy_components(
            reference_output, conditional_mask
        )
    current_log = torch.log(joint.clamp_min(1.0e-12))
    reference_log = torch.log(reference_joint.clamp_min(1.0e-12))
    row_weights = sample_weights.clamp_min(0.0)
    row_normalizer = row_weights.sum().clamp_min(1.0e-12)
    anchor_kl_per_row = (
        reference_joint * (reference_log - current_log)
    ).sum(dim=-1)
    anchor_kl = (
        (row_weights * anchor_kl_per_row).sum() / row_normalizer
    ).clamp_min(0.0)

    safe_teacher = teacher_actions.clamp_min(0).unsqueeze(-1)
    student = student_actions.unsqueeze(-1)
    current_margin = (
        current_log.gather(1, safe_teacher) - current_log.gather(1, student)
    ).squeeze(-1)
    reference_margin = (
        reference_log.gather(1, safe_teacher) - reference_log.gather(1, student)
    ).squeeze(-1)
    relative_margin_per_row = current_margin - reference_margin
    preference_logit = beta * relative_margin_per_row
    preference_weights = row_weights * gate_overrides.to(row_weights.dtype)
    preference_normalizer = preference_weights.sum().clamp_min(1.0e-12)
    preference_loss = (
        preference_weights * F.softplus(-preference_logit)
    ).sum() / preference_normalizer
    loss = preference_loss + float(anchor_kl_coefficient) * anchor_kl
    with torch.no_grad():
        preference_accuracy = (
            preference_weights * (current_margin > 0.0).to(row_weights.dtype)
        ).sum() / preference_normalizer
        relative_margin = (
            preference_weights * relative_margin_per_row
        ).sum() / preference_normalizer
        override_fraction = gate_overrides.float().mean()
    return loss, {
        "preference_loss": preference_loss,
        "anchor_kl": anchor_kl,
        "preference_accuracy": preference_accuracy,
        "relative_margin": relative_margin,
        "override_fraction": override_fraction,
    }


def gate_behavior_distillation_loss(
    output: RNaDNetworkOutput,
    reference_output: RNaDNetworkOutput,
    conditional_mask: torch.Tensor,
    behavior_actions: torch.Tensor,
    behavior_probabilities: torch.Tensor,
    state_weights: torch.Tensor,
    *,
    anchor_kl_coefficient: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Match the final gate policy with sampling correction and anchor KL."""
    if anchor_kl_coefficient < 0.0:
        raise ValueError("anchor KL coefficient must be non-negative")
    _source, _destination, joint = factorized_policy_components(
        output, conditional_mask
    )
    with torch.no_grad():
        _rs, _rd, reference_joint = factorized_policy_components(
            reference_output, conditional_mask
        )
    current_log = torch.log(joint.clamp_min(1.0e-12))
    reference_log = torch.log(reference_joint.clamp_min(1.0e-12))
    valid = behavior_actions >= 0
    safe_actions = behavior_actions.clamp_min(0)
    target = behavior_probabilities * valid.to(behavior_probabilities.dtype)
    target_log_probability = current_log.gather(1, safe_actions)
    behavior_cross_entropy_per_row = -(
        target * target_log_probability
    ).sum(dim=-1)
    weights = state_weights.clamp_min(0.0)
    normalizer = weights.sum().clamp_min(1.0e-12)
    behavior_cross_entropy = (
        weights * behavior_cross_entropy_per_row
    ).sum() / normalizer
    anchor_kl_per_row = (
        reference_joint * (reference_log - current_log)
    ).sum(dim=-1)
    anchor_kl = (
        weights * anchor_kl_per_row
    ).sum() / normalizer
    loss = behavior_cross_entropy + float(anchor_kl_coefficient) * anchor_kl
    with torch.no_grad():
        target_top = behavior_actions.gather(
            1, target.argmax(dim=-1, keepdim=True)
        ).squeeze(-1)
        top1_accuracy = (
            weights * (joint.argmax(dim=-1) == target_top).float()
        ).sum() / normalizer
        target_probability = (
            target * joint.gather(1, safe_actions)
        ).sum(dim=-1)
        mean_target_probability = (
            weights * target_probability
        ).sum() / normalizer
    return loss, {
        "behavior_cross_entropy": behavior_cross_entropy,
        "anchor_kl": anchor_kl,
        "top1_accuracy": top1_accuracy,
        "mean_target_probability": mean_target_probability,
    }


def continuous_deployment_distillation_loss(
    student_joint: torch.Tensor,
    deployed_target: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    tail_mass_coefficient: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Fit a continuous policy to a frozen sparse deployment distribution."""
    if student_joint.shape != deployed_target.shape or student_joint.ndim != 2:
        raise ValueError("continuous deployment policies must be matching matrices")
    if sample_weights.shape != (len(student_joint),):
        raise ValueError("continuous deployment weights have the wrong shape")
    if tail_mass_coefficient < 0.0:
        raise ValueError("tail mass coefficient must be non-negative")
    target = deployed_target.detach()
    if not torch.allclose(
        target.sum(dim=-1),
        torch.ones(len(target), device=target.device, dtype=target.dtype),
        atol=1.0e-5,
        rtol=1.0e-5,
    ):
        raise ValueError("deployed targets must be normalized")
    student_log = torch.log(student_joint.clamp_min(1.0e-12))
    target_log = torch.log(target.clamp_min(1.0e-12))
    forward_kl_per_row = (target * (target_log - student_log)).sum(dim=-1)
    target_support = target > 0.0
    tail_mass_per_row = torch.where(
        target_support, torch.zeros_like(student_joint), student_joint
    ).sum(dim=-1)
    weights = sample_weights.clamp_min(0.0)
    normalizer = weights.sum().clamp_min(1.0e-12)
    forward_kl = (weights * forward_kl_per_row).sum() / normalizer
    tail_mass = (weights * tail_mass_per_row).sum() / normalizer
    loss = forward_kl + float(tail_mass_coefficient) * tail_mass
    with torch.no_grad():
        total_variation = (
            weights * 0.5 * (target - student_joint).abs().sum(dim=-1)
        ).sum() / normalizer
        top1_accuracy = (
            weights
            * (target.argmax(dim=-1) == student_joint.argmax(dim=-1)).float()
        ).sum() / normalizer
    return loss, {
        "forward_kl": forward_kl,
        "tail_mass": tail_mass,
        "total_variation": total_variation,
        "top1_accuracy": top1_accuracy,
    }


def factorized_distillation_loss(
    output: RNaDNetworkOutput,
    conditional_mask: torch.Tensor,
    policy_targets: torch.Tensor,
    value_targets: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    value_coefficient: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    batch, cells, _ = conditional_mask.shape
    joint_targets = policy_targets.view(batch, cells, cells)
    source_targets = joint_targets.sum(dim=-1)
    source_mask = conditional_mask.any(dim=-1)
    minimum = torch.finfo(output.source_logits.dtype).min
    source_log_prob = F.log_softmax(
        output.source_logits.masked_fill(~source_mask, minimum), dim=-1
    )
    destination_log_prob = F.log_softmax(
        output.destination_logits.masked_fill(~conditional_mask, minimum), dim=-1
    )
    policy_per_row = -(
        (source_targets * source_log_prob).sum(dim=-1)
        + (joint_targets * destination_log_prob).sum(dim=(-1, -2))
    )
    state_value_per_row = (output.value - value_targets).square()
    destination_value_per_row = (
        source_targets
        * (output.destination_values - value_targets.unsqueeze(-1)).square()
    ).sum(dim=-1)
    weights = sample_weights.clamp_min(0.0)
    normalizer = weights.sum().clamp_min(1.0e-12)
    policy_loss = (weights * policy_per_row).sum() / normalizer
    value_loss = (
        weights * (state_value_per_row + destination_value_per_row)
    ).sum() / normalizer
    loss = policy_loss + float(value_coefficient) * value_loss

    with torch.no_grad():
        _source, _destination, joint = factorized_policy_components(
            output, conditional_mask
        )
        accuracy = (
            joint.argmax(dim=-1) == policy_targets.argmax(dim=-1)
        ).float()
        accuracy = (weights * accuracy).sum() / normalizer
    return loss, {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "top1_accuracy": accuracy,
    }
