"""Neural priors and regression objectives for online full-board Deep CFR."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from ..agents.public_belief_search import CFRInformationSetInput
from ..agents.rnad_network import (
    RNaDNetworkOutput,
    RNaDPolicyValueNet,
    factorized_policy_components,
)
from ..game import encoding
from ..game.config import GameConfig
from .deep_cfr_reservoir import (
    DeepCFRAdvantageSample,
    DeepCFRReplay,
    DeepCFRStrategySample,
    deep_cfr_loss_weights,
)


def gather_action_advantages(
    output: RNaDNetworkOutput,
    actions: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Gather signed source-plus-destination scores on a local action support."""
    if actions.shape != valid.shape or actions.ndim != 2:
        raise ValueError("Deep CFR action tensors must share a two-dimensional shape")
    if actions.shape[0] != len(output.source_logits):
        raise ValueError("Deep CFR action rows do not match the network batch")
    scores = (
        output.source_logits.unsqueeze(-1) + output.destination_logits
    ).flatten(1)
    gathered = scores.gather(1, actions.clamp(min=0))
    return torch.where(valid, gathered, torch.zeros_like(gathered))


def _canonical_observation(
    observation: np.ndarray, cfg: GameConfig, player: int
) -> np.ndarray:
    return encoding.canonicalize_observation(
        np.asarray(observation, dtype=np.float32), cfg, player
    ).copy()


def _canonical_actions(
    actions: Sequence[int] | np.ndarray, cfg: GameConfig, player: int
) -> np.ndarray:
    return np.asarray(
        [encoding.canonicalize_action(int(action), cfg, player) for action in actions],
        dtype=np.int64,
    )


class DeepCFRRegretPrior:
    """Batch player-specific advantage networks into non-negative CFR priors."""

    def __init__(
        self,
        networks: dict[int, RNaDPolicyValueNet],
        cfg: GameConfig,
        *,
        batch_size: int = 256,
    ) -> None:
        if set(networks) != {0, 1}:
            raise ValueError("Deep CFR regret priors require one network per player")
        if batch_size <= 0:
            raise ValueError("Deep CFR prior batch size must be positive")
        self.networks = {player: network.eval() for player, network in networks.items()}
        self.cfg = cfg
        self.batch_size = int(batch_size)
        self.calls = 0
        self.rows = 0
        self.uniform_rows = 0

    @torch.no_grad()
    def __call__(
        self, inputs: Sequence[CFRInformationSetInput]
    ) -> tuple[np.ndarray, ...]:
        requests = tuple(inputs)
        if not requests:
            return ()
        results: list[np.ndarray | None] = [None] * len(requests)
        for player in (0, 1):
            row_ids = [
                index for index, request in enumerate(requests)
                if request.player == player
            ]
            network = self.networks[player]
            device = next(network.parameters()).device
            for start in range(0, len(row_ids), self.batch_size):
                batch_ids = row_ids[start : start + self.batch_size]
                observations = torch.as_tensor(
                    np.stack(
                        [
                            _canonical_observation(
                                requests[index].observation, self.cfg, player
                            )
                            for index in batch_ids
                        ]
                    ),
                    dtype=torch.float32,
                    device=device,
                )
                width = max(len(requests[index].actions) for index in batch_ids)
                actions = np.zeros((len(batch_ids), width), dtype=np.int64)
                valid = np.zeros_like(actions, dtype=bool)
                for row, index in enumerate(batch_ids):
                    canonical = _canonical_actions(
                        requests[index].actions, self.cfg, player
                    )
                    actions[row, : len(canonical)] = canonical
                    valid[row, : len(canonical)] = True
                scores = gather_action_advantages(
                    network(observations),
                    torch.as_tensor(actions, device=device),
                    torch.as_tensor(valid, device=device),
                ).cpu().numpy()
                for row, index in enumerate(batch_ids):
                    count = len(requests[index].actions)
                    prior = np.maximum(scores[row, :count], 0.0).astype(
                        np.float64, copy=True
                    )
                    self.uniform_rows += int(float(prior.sum()) <= 1.0e-12)
                    results[index] = prior
        if any(result is None for result in results):
            raise RuntimeError("Deep CFR regret prior missed an information set")
        self.calls += 1
        self.rows += len(requests)
        return tuple(result for result in results if result is not None)


def _collate_advantage_rows(
    samples: Sequence[DeepCFRAdvantageSample],
    indices: np.ndarray,
    cfg: GameConfig,
    device: torch.device,
    target_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    selected = [samples[int(index)] for index in indices]
    observations = np.stack(
        [
            _canonical_observation(sample.observation, cfg, sample.player)
            for sample in selected
        ]
    )
    width = max(len(sample.actions) for sample in selected)
    actions = np.zeros((len(selected), width), dtype=np.int64)
    valid = np.zeros_like(actions, dtype=bool)
    targets = np.zeros((len(selected), width), dtype=np.float32)
    for row, sample in enumerate(selected):
        count = len(sample.actions)
        actions[row, :count] = _canonical_actions(
            sample.actions, cfg, sample.player
        )
        valid[row, :count] = True
        targets[row, :count] = sample.regrets / float(target_scale)
    return (
        torch.as_tensor(observations, dtype=torch.float32, device=device),
        torch.as_tensor(actions, device=device),
        torch.as_tensor(valid, device=device),
        torch.as_tensor(targets, device=device),
    )


def _advantage_target_scale(
    samples: Sequence[DeepCFRAdvantageSample], weights: np.ndarray
) -> float:
    numerator = 0.0
    denominator = 0.0
    for sample, weight in zip(samples, weights, strict=True):
        numerator += float(weight) * float(np.mean(np.square(sample.regrets)))
        denominator += float(weight)
    return max(float(np.sqrt(numerator / max(denominator, 1.0e-12))), 1.0e-6)


@torch.no_grad()
def evaluate_advantage_network(
    network: RNaDPolicyValueNet,
    samples: Sequence[DeepCFRAdvantageSample],
    cfg: GameConfig,
    *,
    chance_enumerated: bool,
    target_scale: float,
    batch_size: int = 512,
) -> dict[str, float | int]:
    rows = tuple(samples)
    if not rows:
        raise ValueError("advantage evaluation needs samples")
    weights = deep_cfr_loss_weights(
        rows, chance_enumerated=chance_enumerated
    ).astype(np.float64)
    device = next(network.parameters()).device
    weighted_squared = weighted_absolute = weight_total = 0.0
    pair_correct = pair_total = 0
    positive_correct = positive_total = negative_correct = negative_total = 0
    network.eval()
    for start in range(0, len(rows), batch_size):
        indices = np.arange(start, min(start + batch_size, len(rows)))
        observations, actions, valid, targets = _collate_advantage_rows(
            rows, indices, cfg, device, target_scale
        )
        predicted = gather_action_advantages(
            network(observations), actions, valid
        ).cpu().numpy()
        target_values = targets.cpu().numpy()
        valid_values = valid.cpu().numpy()
        for local, index in enumerate(indices):
            mask = valid_values[local]
            prediction = predicted[local, mask]
            target = target_values[local, mask]
            weight = float(weights[int(index)])
            residual = prediction - target
            weighted_squared += weight * float(np.mean(np.square(residual)))
            weighted_absolute += weight * float(np.mean(np.abs(residual)))
            weight_total += weight
            positive = target > 1.0e-7
            negative = target < -1.0e-7
            positive_correct += int(np.sum(prediction[positive] > 0.0))
            positive_total += int(np.sum(positive))
            negative_correct += int(np.sum(prediction[negative] < 0.0))
            negative_total += int(np.sum(negative))
            better = target[:, None] > target[None, :] + 1.0e-7
            pair_correct += int(
                np.sum((prediction[:, None] > prediction[None, :]) & better)
            )
            pair_total += int(np.sum(better))
    sign_parts = []
    if positive_total:
        sign_parts.append(positive_correct / positive_total)
    if negative_total:
        sign_parts.append(negative_correct / negative_total)
    return {
        "weighted_mse": weighted_squared / weight_total,
        "weighted_mae": weighted_absolute / weight_total,
        "pair_accuracy": pair_correct / max(pair_total, 1),
        "balanced_sign_accuracy": float(np.mean(sign_parts)) if sign_parts else 1.0,
        "positive_labels": positive_total,
        "negative_labels": negative_total,
        "rows": len(rows),
    }


def fit_advantage_network(
    network: RNaDPolicyValueNet,
    samples: Sequence[DeepCFRAdvantageSample],
    cfg: GameConfig,
    *,
    chance_enumerated: bool,
    steps: int,
    batch_size: int,
    learning_rate: float,
    gradient_clip: float,
    rng: np.random.Generator,
    validation_samples: Sequence[DeepCFRAdvantageSample] = (),
    evaluation_interval: int = 0,
    patience: int = 0,
    weight_decay: float = 0.0,
) -> dict[str, object]:
    rows = tuple(samples)
    if not rows or steps <= 0 or batch_size <= 0:
        raise ValueError("advantage fitting needs samples and positive dimensions")
    players = {sample.player for sample in rows}
    if len(players) != 1:
        raise ValueError("one advantage network cannot mix players")
    if learning_rate <= 0.0 or gradient_clip <= 0.0 or weight_decay < 0.0:
        raise ValueError("advantage optimizer settings must be positive")
    validation_rows = tuple(validation_samples)
    if validation_rows and evaluation_interval <= 0:
        raise ValueError("advantage validation requires an evaluation interval")
    if patience < 0:
        raise ValueError("advantage patience cannot be negative")
    weights = deep_cfr_loss_weights(
        rows, chance_enumerated=chance_enumerated
    )
    target_scale = _advantage_target_scale(rows, weights)
    device = next(network.parameters()).device
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    best_state = None
    best_validation_mse = float("inf")
    best_step = 0
    stale_evaluations = 0
    completed_steps = 0
    network.train()
    for step in range(1, steps + 1):
        indices = rng.integers(0, len(rows), size=batch_size)
        observations, actions, valid, targets = _collate_advantage_rows(
            rows, indices, cfg, device, target_scale
        )
        predicted = gather_action_advantages(
            network(observations), actions, valid
        )
        per_row = (
            (predicted - targets).square() * valid
        ).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        batch_weights = torch.as_tensor(
            weights[indices], dtype=torch.float32, device=device
        )
        loss = (batch_weights * per_row).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("non-finite Deep CFR advantage loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            network.parameters(), float(gradient_clip)
        )
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError("non-finite Deep CFR advantage gradient")
        optimizer.step()
        completed_steps = step
        if validation_rows and (
            step % evaluation_interval == 0 or step == steps
        ):
            validation = evaluate_advantage_network(
                network,
                validation_rows,
                cfg,
                chance_enumerated=chance_enumerated,
                target_scale=target_scale,
                batch_size=max(batch_size, 256),
            )
            validation_mse = float(validation["weighted_mse"])
            if validation_mse < best_validation_mse:
                best_validation_mse = validation_mse
                best_step = step
                best_state = copy.deepcopy(network.state_dict())
                stale_evaluations = 0
            else:
                stale_evaluations += 1
            network.train()
            if patience and stale_evaluations >= patience:
                break
    if best_state is not None:
        network.load_state_dict(best_state)
    metrics = evaluate_advantage_network(
        network,
        rows,
        cfg,
        chance_enumerated=chance_enumerated,
        target_scale=target_scale,
        batch_size=max(batch_size, 256),
    )
    result: dict[str, object] = {
        "target_scale": target_scale,
        "completed_steps": completed_steps,
        "best_step": best_step if validation_rows else completed_steps,
        **metrics,
    }
    if validation_rows:
        validation = evaluate_advantage_network(
            network,
            validation_rows,
            cfg,
            chance_enumerated=chance_enumerated,
            target_scale=target_scale,
            batch_size=max(batch_size, 256),
        )
        result.update(
            {f"validation_{key}": value for key, value in validation.items()}
        )
    return result


def _collate_strategy_rows(
    samples: Sequence[DeepCFRStrategySample],
    indices: np.ndarray,
    cfg: GameConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    selected = [samples[int(index)] for index in indices]
    observations = np.stack(
        [
            _canonical_observation(sample.observation, cfg, sample.player)
            for sample in selected
        ]
    )
    legal_masks = np.stack(
        [
            encoding.canonicalize_mask(sample.legal_mask, cfg, sample.player)
            for sample in selected
        ]
    ).reshape(len(selected), cfg.num_cells, cfg.num_cells)
    width = max(len(sample.actions) for sample in selected)
    actions = np.zeros((len(selected), width), dtype=np.int64)
    valid = np.zeros_like(actions, dtype=bool)
    targets = np.zeros((len(selected), width), dtype=np.float32)
    for row, sample in enumerate(selected):
        count = len(sample.actions)
        actions[row, :count] = _canonical_actions(
            sample.actions, cfg, sample.player
        )
        valid[row, :count] = True
        targets[row, :count] = sample.strategy
    return (
        torch.as_tensor(observations, dtype=torch.float32, device=device),
        torch.as_tensor(legal_masks, dtype=torch.bool, device=device),
        torch.as_tensor(actions, device=device),
        torch.as_tensor(valid, device=device),
        torch.as_tensor(targets, device=device),
    )


@torch.no_grad()
def evaluate_strategy_network(
    network: RNaDPolicyValueNet,
    samples: Sequence[DeepCFRStrategySample],
    cfg: GameConfig,
    *,
    chance_enumerated: bool,
    batch_size: int = 512,
) -> dict[str, float | int]:
    rows = tuple(samples)
    if not rows:
        raise ValueError("strategy evaluation needs samples")
    weights = deep_cfr_loss_weights(
        rows, chance_enumerated=chance_enumerated
    ).astype(np.float64)
    device = next(network.parameters()).device
    cross_entropy = conditional_cross_entropy = entropy = support_mass = weight_total = 0.0
    top1_correct = 0.0
    network.eval()
    for start in range(0, len(rows), batch_size):
        indices = np.arange(start, min(start + batch_size, len(rows)))
        observations, legal, actions, valid, targets = _collate_strategy_rows(
            rows, indices, cfg, device
        )
        _source, _destination, joint = factorized_policy_components(
            network(observations), legal
        )
        selected = joint.gather(1, actions).cpu().numpy()
        target_values = targets.cpu().numpy()
        valid_values = valid.cpu().numpy()
        for local, index in enumerate(indices):
            mask = valid_values[local]
            prediction = selected[local, mask]
            target = target_values[local, mask]
            weight = float(weights[int(index)])
            cross_entropy += weight * float(
                -np.sum(target * np.log(np.maximum(prediction, 1.0e-12)))
            )
            conditional_prediction = prediction / max(
                float(prediction.sum()), 1.0e-12
            )
            conditional_cross_entropy += weight * float(
                -np.sum(
                    target
                    * np.log(np.maximum(conditional_prediction, 1.0e-12))
                )
            )
            entropy += weight * float(
                -np.sum(target * np.log(np.maximum(target, 1.0e-12)))
            )
            support_mass += weight * float(prediction.sum())
            top1_correct += weight * float(
                int(np.argmax(prediction) == np.argmax(target))
            )
            weight_total += weight
    mean_cross_entropy = cross_entropy / weight_total
    mean_conditional_cross_entropy = conditional_cross_entropy / weight_total
    mean_entropy = entropy / weight_total
    return {
        "weighted_cross_entropy": mean_cross_entropy,
        "weighted_target_entropy": mean_entropy,
        "weighted_policy_kl": max(mean_cross_entropy - mean_entropy, 0.0),
        "weighted_conditional_cross_entropy": mean_conditional_cross_entropy,
        "weighted_conditional_policy_kl": max(
            mean_conditional_cross_entropy - mean_entropy, 0.0
        ),
        "weighted_support_mass": support_mass / weight_total,
        "weighted_top1_accuracy": top1_correct / weight_total,
        "rows": len(rows),
    }


def fit_average_strategy_network(
    network: RNaDPolicyValueNet,
    samples: Sequence[DeepCFRStrategySample],
    cfg: GameConfig,
    *,
    chance_enumerated: bool,
    steps: int,
    batch_size: int,
    learning_rate: float,
    gradient_clip: float,
    rng: np.random.Generator,
    validation_samples: Sequence[DeepCFRStrategySample] = (),
    evaluation_interval: int = 0,
    patience: int = 0,
    weight_decay: float = 0.0,
    condition_on_support: bool = False,
) -> dict[str, float | int]:
    rows = tuple(samples)
    if not rows or steps <= 0 or batch_size <= 0:
        raise ValueError("strategy fitting needs samples and positive dimensions")
    if learning_rate <= 0.0 or gradient_clip <= 0.0 or weight_decay < 0.0:
        raise ValueError("strategy optimizer settings must be positive")
    validation_rows = tuple(validation_samples)
    if validation_rows and evaluation_interval <= 0:
        raise ValueError("strategy validation requires an evaluation interval")
    if patience < 0:
        raise ValueError("strategy patience cannot be negative")
    weights = deep_cfr_loss_weights(
        rows, chance_enumerated=chance_enumerated
    )
    device = next(network.parameters()).device
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    best_state = None
    best_validation_kl = float("inf")
    best_step = 0
    stale_evaluations = 0
    completed_steps = 0
    network.train()
    for step in range(1, steps + 1):
        indices = rng.integers(0, len(rows), size=batch_size)
        observations, legal, actions, valid, targets = _collate_strategy_rows(
            rows, indices, cfg, device
        )
        _source, _destination, joint = factorized_policy_components(
            network(observations), legal
        )
        selected = joint.gather(1, actions)
        if condition_on_support:
            selected = selected * valid
            selected = selected / selected.sum(dim=1, keepdim=True).clamp_min(
                1.0e-12
            )
        per_row = -(
            targets * selected.clamp_min(1.0e-12).log() * valid
        ).sum(dim=1)
        batch_weights = torch.as_tensor(
            weights[indices], dtype=torch.float32, device=device
        )
        loss = (batch_weights * per_row).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("non-finite Deep CFR strategy loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            network.parameters(), float(gradient_clip)
        )
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError("non-finite Deep CFR strategy gradient")
        optimizer.step()
        completed_steps = step
        if validation_rows and (
            step % evaluation_interval == 0 or step == steps
        ):
            validation = evaluate_strategy_network(
                network,
                validation_rows,
                cfg,
                chance_enumerated=chance_enumerated,
                batch_size=max(batch_size, 256),
            )
            validation_kl = float(
                validation[
                    "weighted_conditional_policy_kl"
                    if condition_on_support
                    else "weighted_policy_kl"
                ]
            )
            if validation_kl < best_validation_kl:
                best_validation_kl = validation_kl
                best_step = step
                best_state = copy.deepcopy(network.state_dict())
                stale_evaluations = 0
            else:
                stale_evaluations += 1
            network.train()
            if patience and stale_evaluations >= patience:
                break
    if best_state is not None:
        network.load_state_dict(best_state)
    training = evaluate_strategy_network(
        network,
        rows,
        cfg,
        chance_enumerated=chance_enumerated,
        batch_size=max(batch_size, 256),
    )
    result: dict[str, float | int] = {
        "completed_steps": completed_steps,
        "best_step": best_step if validation_rows else completed_steps,
        "condition_on_support": int(condition_on_support),
        **training,
    }
    if validation_rows:
        validation = evaluate_strategy_network(
            network,
            validation_rows,
            cfg,
            chance_enumerated=chance_enumerated,
            batch_size=max(batch_size, 256),
        )
        result.update(
            {f"validation_{key}": value for key, value in validation.items()}
        )
    return result


def save_deep_cfr_replay(replay: DeepCFRReplay, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(replay.state_dict(), destination)


def load_deep_cfr_replay(path: str | Path) -> DeepCFRReplay:
    state = torch.load(Path(path), map_location="cpu", weights_only=False)
    return DeepCFRReplay.from_state_dict(state)
