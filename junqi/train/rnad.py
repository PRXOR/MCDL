"""Core numerical building blocks for Regularized Nash Dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def rnad_transform_rewards(
    rewards: np.ndarray,
    actors: np.ndarray,
    policy_action_prob: np.ndarray,
    regularization_action_prob: np.ndarray,
    *,
    eta: float,
    epsilon: float = 1.0e-12,
) -> np.ndarray:
    """Apply the policy-dependent R-NaD reward transform.

    The acting player receives ``-eta * log(pi / pi_reg)`` and the other
    player receives the opposite term, preserving zero-sum rewards exactly.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    actors = np.asarray(actors, dtype=np.int64)
    policy_action_prob = np.asarray(policy_action_prob, dtype=np.float64)
    regularization_action_prob = np.asarray(
        regularization_action_prob, dtype=np.float64
    )
    if rewards.ndim != 2 or rewards.shape[1] != 2:
        raise ValueError(f"rewards must have shape [T, 2], got {rewards.shape}")
    length = rewards.shape[0]
    for name, value in (
        ("actors", actors),
        ("policy_action_prob", policy_action_prob),
        ("regularization_action_prob", regularization_action_prob),
    ):
        if value.shape != (length,):
            raise ValueError(f"{name} must have shape [{length}], got {value.shape}")
    if np.any((actors < 0) | (actors > 1)):
        raise ValueError("actors must contain only player ids 0 and 1")
    if eta < 0.0:
        raise ValueError("eta must be non-negative")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    log_ratio = np.log(
        np.maximum(policy_action_prob, epsilon)
        / np.maximum(regularization_action_prob, epsilon)
    )
    adjustment = float(eta) * log_ratio
    transformed = rewards.copy()
    rows = np.arange(length)
    transformed[rows, actors] -= adjustment
    transformed[rows, 1 - actors] += adjustment
    return transformed


def interpolate_regularization_policy(
    previous: np.ndarray,
    current: np.ndarray,
    alpha: float,
    *,
    epsilon: float = 1.0e-12,
) -> np.ndarray:
    """Smoothly move from the previous to the current reference policy."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    previous = np.asarray(previous, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    if previous.shape != current.shape:
        raise ValueError("regularization policies must have the same shape")
    mixed = (1.0 - alpha) * previous + alpha * current
    mixed = np.maximum(mixed, epsilon)
    return mixed / mixed.sum(axis=-1, keepdims=True)


@torch.no_grad()
def polyak_update_(
    target: torch.nn.Module, online: torch.nn.Module, tau: float
) -> None:
    """Update target parameters toward online parameters in place."""
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must be in [0, 1]")
    target_parameters = list(target.parameters())
    online_parameters = list(online.parameters())
    if len(target_parameters) != len(online_parameters):
        raise ValueError("target and online networks have different parameter counts")
    for target_parameter, online_parameter in zip(
        target_parameters, online_parameters, strict=True
    ):
        if target_parameter.shape != online_parameter.shape:
            raise ValueError("target and online parameter shapes differ")
        target_parameter.lerp_(online_parameter, float(tau))


def full_episode_two_player_vtrace(
    rewards: np.ndarray,
    actors: np.ndarray,
    target_action_prob: np.ndarray,
    behavior_action_prob: np.ndarray,
    actor_values: np.ndarray,
    *,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
    epsilon: float = 1.0e-12,
) -> np.ndarray:
    """Compute DeepNash's full-episode turn-based two-player V-trace.

    ``actor_values[t]`` is the value predicted from the acting player's
    observation at turn ``t``. The result has shape ``[T, 2]`` and carries a
    player's value through turns where the opponent acts.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    actors = np.asarray(actors, dtype=np.int64)
    target_action_prob = np.asarray(target_action_prob, dtype=np.float64)
    behavior_action_prob = np.asarray(behavior_action_prob, dtype=np.float64)
    actor_values = np.asarray(actor_values, dtype=np.float64)
    if rewards.ndim != 2 or rewards.shape[1] != 2:
        raise ValueError(f"rewards must have shape [T, 2], got {rewards.shape}")
    length = rewards.shape[0]
    for name, value in (
        ("actors", actors),
        ("target_action_prob", target_action_prob),
        ("behavior_action_prob", behavior_action_prob),
        ("actor_values", actor_values),
    ):
        if value.shape != (length,):
            raise ValueError(f"{name} must have shape [{length}], got {value.shape}")
    if np.any((actors < 0) | (actors > 1)):
        raise ValueError("actors must contain only player ids 0 and 1")
    if rho_bar <= 0.0 or c_bar <= 0.0:
        raise ValueError("rho_bar and c_bar must be positive")

    ratios = target_action_prob / np.maximum(behavior_action_prob, epsilon)
    targets = np.zeros((length + 1, 2), dtype=np.float64)
    next_baseline = np.zeros(2, dtype=np.float64)
    accumulated_reward = np.zeros(2, dtype=np.float64)
    accumulated_ratio = np.ones(2, dtype=np.float64)

    for t in range(length - 1, -1, -1):
        actor = int(actors[t])
        ratio = float(ratios[t])
        for player in (0, 1):
            if player != actor:
                targets[t, player] = targets[t + 1, player]
                accumulated_reward[player] = (
                    rewards[t, player] + ratio * accumulated_reward[player]
                )
                accumulated_ratio[player] = ratio * accumulated_ratio[player]
                continue

            trace_ratio = ratio * accumulated_ratio[player]
            rho = min(float(rho_bar), trace_ratio)
            c = min(float(c_bar), trace_ratio)
            delta = rho * (
                rewards[t, player]
                + ratio * accumulated_reward[player]
                + next_baseline[player]
                - actor_values[t]
            )
            targets[t, player] = (
                actor_values[t]
                + delta
                + c * (targets[t + 1, player] - next_baseline[player])
            )
            next_baseline[player] = actor_values[t]
            accumulated_reward[player] = 0.0
            accumulated_ratio[player] = 1.0

    return targets[:-1]


def neurd_loss(
    logits: torch.Tensor,
    q_values: torch.Tensor,
    legal_mask: torch.Tensor,
    *,
    step_size: float = 1.0,
    beta: float | None = 2.0,
    advantage_clip: float = 10_000.0,
) -> torch.Tensor:
    """All-action NeuRD objective with gradients bypassing softmax.

    The Q baseline and clipping mask are detached. Consequently the logit
    gradient is proportional to advantage itself, not to policy probability
    times advantage as in a standard softmax policy gradient.
    """
    if logits.shape != q_values.shape or logits.shape != legal_mask.shape:
        raise ValueError("logits, q_values, and legal_mask must share a shape")
    if logits.ndim < 2:
        raise ValueError("NeuRD inputs must have shape [..., actions]")
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    if advantage_clip <= 0.0:
        raise ValueError("advantage_clip must be positive")
    legal = legal_mask.to(dtype=torch.bool)
    if not torch.all(legal.any(dim=-1)):
        raise ValueError("every NeuRD row must have at least one legal action")

    masked_logits = logits.masked_fill(~legal, torch.finfo(logits.dtype).min)
    probabilities = torch.softmax(masked_logits, dim=-1)
    baseline = (probabilities * q_values).sum(dim=-1, keepdim=True)
    advantages = (q_values - baseline).clamp(
        min=-float(advantage_clip), max=float(advantage_clip)
    )
    advantages = advantages.masked_fill(~legal, 0.0).detach()

    if beta is not None:
        if beta <= 0.0:
            raise ValueError("beta must be positive when provided")
        legal_count = legal.sum(dim=-1, keepdim=True).clamp_min(1)
        centered_logits = logits - (
            logits.masked_fill(~legal, 0.0).sum(dim=-1, keepdim=True) / legal_count
        )
        proposed = centered_logits.detach() + float(step_size) * advantages
        gradient_gate = (proposed.abs() <= float(beta)).to(logits.dtype)
        advantages = advantages * gradient_gate

    per_row = -(logits * advantages).sum(dim=-1)
    return per_row.mean()


def hierarchical_neurd_loss(
    source_logits: torch.Tensor,
    destination_logits: torch.Tensor,
    q_values: torch.Tensor,
    conditional_mask: torch.Tensor,
    selected_sources: torch.Tensor,
    destination_probabilities: torch.Tensor,
    *,
    step_size: float,
    beta: float | None = 2.0,
    advantage_clip: float = 10_000.0,
) -> torch.Tensor:
    """NeuRD update for ``P(source) * P(destination | source)``.

    Source values marginalize destination Q under the frozen conditional
    policy. The destination update is applied only to the source information
    state that was actually reached in the sampled trajectory.
    """
    if destination_logits.ndim != 3:
        raise ValueError("destination_logits must have shape [B, cells, cells]")
    batch, cells, destination_cells = destination_logits.shape
    if cells != destination_cells:
        raise ValueError("destination logits must be square")
    if source_logits.shape != (batch, cells):
        raise ValueError("source_logits shape does not match destination logits")
    if q_values.shape != (batch, cells * cells):
        raise ValueError("q_values must contain one value per source/destination pair")
    if conditional_mask.shape != destination_logits.shape:
        raise ValueError("conditional_mask shape does not match destination logits")
    if selected_sources.shape != (batch,):
        raise ValueError("selected_sources must have shape [B]")

    q_matrix = q_values.reshape(batch, cells, cells).detach()
    source_q = (destination_probabilities.detach() * q_matrix).sum(dim=-1)
    source_mask = conditional_mask.any(dim=-1)
    source_loss = neurd_loss(
        source_logits,
        source_q,
        source_mask,
        step_size=step_size,
        beta=beta,
        advantage_clip=advantage_clip,
    )

    rows = torch.arange(batch, device=destination_logits.device)
    selected_destination_logits = destination_logits[rows, selected_sources]
    selected_destination_q = q_matrix[rows, selected_sources]
    selected_destination_mask = conditional_mask[rows, selected_sources]
    destination_loss = neurd_loss(
        selected_destination_logits,
        selected_destination_q,
        selected_destination_mask,
        step_size=step_size,
        beta=beta,
        advantage_clip=advantage_clip,
    )
    return source_loss + destination_loss


@dataclass(frozen=True)
class NormalFormRNADResult:
    policy0: np.ndarray
    policy1: np.ndarray
    outer_history: tuple[tuple[np.ndarray, np.ndarray], ...]


@dataclass(frozen=True)
class RNADTrajectoryTargets:
    transformed_rewards: np.ndarray
    value_targets: np.ndarray
    q_values: np.ndarray


def full_episode_rnad_targets(
    rewards: np.ndarray,
    actors: np.ndarray,
    actions: np.ndarray,
    target_policy: np.ndarray,
    regularization_policy: np.ndarray,
    behavior_action_prob: np.ndarray,
    actor_values: np.ndarray,
    legal_mask: np.ndarray,
    *,
    eta: float = 0.2,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
    epsilon: float = 1.0e-12,
) -> RNADTrajectoryTargets:
    """Build transformed rewards, V-trace values, and all-action Q targets."""
    rewards = np.asarray(rewards, dtype=np.float64)
    actors = np.asarray(actors, dtype=np.int64)
    actions = np.asarray(actions, dtype=np.int64)
    target_policy = np.asarray(target_policy, dtype=np.float64)
    regularization_policy = np.asarray(regularization_policy, dtype=np.float64)
    behavior_action_prob = np.asarray(behavior_action_prob, dtype=np.float64)
    actor_values = np.asarray(actor_values, dtype=np.float64)
    legal = np.asarray(legal_mask, dtype=bool)
    if target_policy.ndim != 2:
        raise ValueError("target_policy must have shape [T, actions]")
    length, num_actions = target_policy.shape
    if rewards.shape != (length, 2):
        raise ValueError("rewards must have shape [T, 2]")
    if regularization_policy.shape != target_policy.shape or legal.shape != target_policy.shape:
        raise ValueError("target, regularization, and legal policy arrays must share a shape")
    for name, value in (
        ("actors", actors),
        ("actions", actions),
        ("behavior_action_prob", behavior_action_prob),
        ("actor_values", actor_values),
    ):
        if value.shape != (length,):
            raise ValueError(f"{name} must have shape [{length}]")
    if np.any((actions < 0) | (actions >= num_actions)):
        raise ValueError("actions contain an out-of-range index")
    rows = np.arange(length)
    if not np.all(legal[rows, actions]):
        raise ValueError("trajectory contains an illegal action")

    selected_target = target_policy[rows, actions]
    selected_regularization = regularization_policy[rows, actions]
    transformed = rnad_transform_rewards(
        rewards,
        actors,
        selected_target,
        selected_regularization,
        eta=eta,
        epsilon=epsilon,
    )
    value_targets = full_episode_two_player_vtrace(
        transformed,
        actors,
        selected_target,
        behavior_action_prob,
        actor_values,
        rho_bar=rho_bar,
        c_bar=c_bar,
        epsilon=epsilon,
    )

    ratios = selected_target / np.maximum(behavior_action_prob, epsilon)
    future_accumulated_rewards = np.zeros((length, 2), dtype=np.float64)
    accumulated = np.zeros(2, dtype=np.float64)
    for t in range(length - 1, -1, -1):
        future_accumulated_rewards[t] = accumulated
        actor = int(actors[t])
        accumulated[actor] = 0.0
        opponent = 1 - actor
        accumulated[opponent] = (
            transformed[t, opponent] + ratios[t] * accumulated[opponent]
        )

    padded_values = np.concatenate(
        [value_targets, np.zeros((1, 2), dtype=np.float64)], axis=0
    )
    q_values = np.zeros_like(target_policy, dtype=np.float64)
    for t in range(length):
        actor = int(actors[t])
        log_ratio = np.log(
            np.maximum(target_policy[t], epsilon)
            / np.maximum(regularization_policy[t], epsilon)
        )
        q_row = actor_values[t] - eta * log_ratio
        action = int(actions[t])
        correction = (
            transformed[t, actor]
            + eta * log_ratio[action]
            + ratios[t]
            * (future_accumulated_rewards[t, actor] + padded_values[t + 1, actor])
            - actor_values[t]
        ) / max(float(behavior_action_prob[t]), epsilon)
        q_row[action] += correction
        q_values[t] = np.where(legal[t], q_row, 0.0)

    return RNADTrajectoryTargets(
        transformed_rewards=transformed,
        value_targets=value_targets,
        q_values=q_values,
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exp = np.exp(shifted)
    return exp / float(exp.sum())


def solve_normal_form_rnad(
    payoff_player0: np.ndarray,
    regularization_policy0: np.ndarray,
    regularization_policy1: np.ndarray,
    *,
    eta: float = 0.2,
    outer_iterations: int = 6,
    inner_steps: int = 5_000,
    step_size: float = 0.05,
) -> NormalFormRNADResult:
    """Reference tabular R-NaD solver used as an executable oracle test."""
    payoff = np.asarray(payoff_player0, dtype=np.float64)
    reg0 = np.asarray(regularization_policy0, dtype=np.float64).copy()
    reg1 = np.asarray(regularization_policy1, dtype=np.float64).copy()
    if payoff.ndim != 2 or payoff.shape != (reg0.size, reg1.size):
        raise ValueError("payoff dimensions must match both policy sizes")
    if np.any(reg0 <= 0.0) or np.any(reg1 <= 0.0):
        raise ValueError("regularization policies must have full support")
    if eta <= 0.0 or outer_iterations <= 0 or inner_steps <= 0 or step_size <= 0.0:
        raise ValueError("eta, iteration counts, and step_size must be positive")
    reg0 /= reg0.sum()
    reg1 /= reg1.sum()
    history: list[tuple[np.ndarray, np.ndarray]] = []

    for _ in range(outer_iterations):
        logits0 = np.log(reg0)
        logits1 = np.log(reg1)
        for _ in range(inner_steps):
            policy0 = _softmax(logits0)
            policy1 = _softmax(logits1)
            q0 = payoff @ policy1 - eta * np.log(policy0 / reg0)
            q1 = -(policy0 @ payoff) - eta * np.log(policy1 / reg1)
            logits0 += step_size * (q0 - float(policy0 @ q0))
            logits1 += step_size * (q1 - float(policy1 @ q1))
        reg0 = _softmax(logits0)
        reg1 = _softmax(logits1)
        history.append((reg0.copy(), reg1.copy()))

    return NormalFormRNADResult(
        policy0=reg0,
        policy1=reg1,
        outer_history=tuple(history),
    )
