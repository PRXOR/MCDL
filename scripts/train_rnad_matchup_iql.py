"""Cross-fitted offline IQL critic for model-vs-recovered trajectories."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.rnad_matchup_iql import (
    IQLFeatureCritic,
    expectile_loss,
    game_balanced_weights,
    game_folds,
    load_matchup_dataset,
)


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(values * weights) / max(float(np.sum(weights)), 1.0e-12))


def _weighted_correlation(
    left: np.ndarray, right: np.ndarray, weights: np.ndarray
) -> float:
    left_mean = _weighted_mean(left, weights)
    right_mean = _weighted_mean(right, weights)
    centered_left = left - left_mean
    centered_right = right - right_mean
    covariance = _weighted_mean(centered_left * centered_right, weights)
    left_var = _weighted_mean(np.square(centered_left), weights)
    right_var = _weighted_mean(np.square(centered_right), weights)
    denominator = float(np.sqrt(max(left_var * right_var, 0.0)))
    return 0.0 if denominator <= 1.0e-12 else covariance / denominator


def _weighted_explained_variance(
    targets: np.ndarray, predictions: np.ndarray, weights: np.ndarray
) -> float:
    target_mean = _weighted_mean(targets, weights)
    target_variance = _weighted_mean((targets - target_mean) ** 2, weights)
    if target_variance <= 1.0e-12:
        return 0.0
    residuals = targets - predictions
    residual_mean = _weighted_mean(residuals, weights)
    residual_variance = _weighted_mean((residuals - residual_mean) ** 2, weights)
    return 1.0 - residual_variance / target_variance


def _ema_update(target: torch.nn.Module, source: torch.nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_parameter, source_parameter in zip(
            target.parameters(), source.parameters(), strict=True
        ):
            target_parameter.lerp_(source_parameter, tau)


def _tensor_features(
    cache: np.ndarray, indices: np.ndarray, device: torch.device
) -> torch.Tensor:
    values = np.asarray(cache[indices], dtype=np.float32)
    return torch.as_tensor(values, device=device)


@torch.no_grad()
def _predict(
    critic: IQLFeatureCritic,
    cache: np.ndarray,
    actions: np.ndarray,
    indices: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    critic.eval()
    q1_values = []
    q2_values = []
    state_values = []
    for start in range(0, len(indices), batch_size):
        rows = indices[start : start + batch_size]
        features = _tensor_features(cache, rows, device)
        action_tensor = torch.as_tensor(actions[rows], dtype=torch.long, device=device)
        q1, q2, values = critic(features, action_tensor)
        q1_values.append(q1.cpu().numpy())
        q2_values.append(q2.cpu().numpy())
        state_values.append(values.cpu().numpy())
    return (
        np.concatenate(q1_values).astype(np.float32),
        np.concatenate(q2_values).astype(np.float32),
        np.concatenate(state_values).astype(np.float32),
    )


def _fold_metrics(
    dataset,
    indices: np.ndarray,
    q_values: np.ndarray,
    values: np.ndarray,
    baseline_values: np.ndarray,
    gamma: float,
) -> dict[str, float]:
    row_to_local = {int(row): local for local, row in enumerate(indices)}
    next_values = np.zeros(len(indices), dtype=np.float32)
    for local, row in enumerate(indices):
        next_index = int(dataset.next_indices[row])
        if next_index >= 0:
            if next_index not in row_to_local:
                raise ValueError("validation next state crossed a game fold")
            next_values[local] = values[row_to_local[next_index]]
    targets = dataset.rewards[indices] + gamma * (~dataset.dones[indices]) * next_values
    weights = game_balanced_weights(dataset.game_ids[indices]).astype(np.float64)
    outcomes = dataset.outcomes[indices].astype(np.float64)
    first = dataset.timesteps[indices] == 0
    first_weights = weights[first]
    return {
        "games": float(len(np.unique(dataset.game_ids[indices]))),
        "rows": float(len(indices)),
        "bellman_mae": _weighted_mean(np.abs(q_values - targets), weights),
        "q_outcome_correlation": _weighted_correlation(q_values, outcomes, weights),
        "q_outcome_explained_variance": _weighted_explained_variance(
            outcomes, q_values, weights
        ),
        "v_outcome_correlation": _weighted_correlation(values, outcomes, weights),
        "first_q_outcome_correlation": _weighted_correlation(
            q_values[first], outcomes[first], first_weights
        ),
        "first_q_outcome_explained_variance": _weighted_explained_variance(
            outcomes[first], q_values[first], first_weights
        ),
        "first_v_outcome_correlation": _weighted_correlation(
            values[first], outcomes[first], first_weights
        ),
        "first_baseline_outcome_correlation": _weighted_correlation(
            baseline_values[indices][first], outcomes[first], first_weights
        ),
        "first_baseline_outcome_explained_variance": _weighted_explained_variance(
            outcomes[first], baseline_values[indices][first], first_weights
        ),
    }


def _aggregate_metrics(
    dataset,
    q_values: np.ndarray,
    values: np.ndarray,
    baseline_values: np.ndarray,
    fold_records: list[dict[str, Any]],
    gamma: float,
) -> dict[str, Any]:
    indices = np.arange(len(dataset), dtype=np.int64)
    metrics: dict[str, Any] = _fold_metrics(
        dataset, indices, q_values, values, baseline_values, gamma
    )
    weights = game_balanced_weights(dataset.game_ids).astype(np.float64)
    advantages = q_values - values
    outcomes = dataset.outcomes.astype(np.float64)
    metrics["advantage_outcome_correlation"] = _weighted_correlation(
        advantages, outcomes, weights
    )
    order = np.argsort(advantages, kind="stable")
    bins = []
    for bin_index, rows in enumerate(np.array_split(order, 5)):
        bin_weights = weights[rows]
        bins.append(
            {
                "bin": bin_index,
                "rows": int(len(rows)),
                "mean_advantage": _weighted_mean(advantages[rows], bin_weights),
                "mean_outcome": _weighted_mean(outcomes[rows], bin_weights),
            }
        )
    metrics["advantage_bins"] = bins
    metrics["advantage_top_bottom_outcome_gap"] = float(
        bins[-1]["mean_outcome"] - bins[0]["mean_outcome"]
    )
    positive = advantages > 0.0
    metrics["positive_advantage_fraction"] = _weighted_mean(
        positive.astype(np.float64), weights
    )
    metrics["mean_advantage"] = _weighted_mean(advantages, weights)
    metrics["mean_abs_advantage"] = _weighted_mean(np.abs(advantages), weights)
    eligible = dataset.action_in_deployment_support
    metrics["actor_eligible_fraction"] = _weighted_mean(
        eligible.astype(np.float64), weights
    )
    if np.any(dataset.teacher_overrides):
        override = dataset.teacher_overrides
        metrics["override_mean_advantage"] = _weighted_mean(
            advantages[override], weights[override]
        )
        metrics["override_positive_fraction"] = _weighted_mean(
            positive[override].astype(np.float64), weights[override]
        )
    positive_folds = sum(
        record["metrics"]["first_q_outcome_correlation"] > 0.0
        for record in fold_records
    )
    metrics["positive_first_q_correlation_folds"] = int(positive_folds)
    required_games = 100
    readiness_checks = {
        "at_least_100_oof_games": metrics["games"] >= required_games,
        "first_q_correlation_at_least_0_10": (
            metrics["first_q_outcome_correlation"] >= 0.10
        ),
        "first_q_beats_frozen_value_by_0_02": (
            metrics["first_q_outcome_correlation"]
            >= metrics["first_baseline_outcome_correlation"] + 0.02
        ),
        "first_q_positive_explained_variance": (
            metrics["first_q_outcome_explained_variance"] > 0.0
        ),
        "advantage_correlation_at_least_0_05": (
            metrics["advantage_outcome_correlation"] >= 0.05
        ),
        "advantage_top_bottom_gap_at_least_0_10": (
            metrics["advantage_top_bottom_outcome_gap"] >= 0.10
        ),
        "at_least_four_positive_folds": positive_folds >= 4,
    }
    metrics["actor_readiness_checks"] = readiness_checks
    metrics["actor_ready"] = bool(all(readiness_checks.values()))
    return metrics


def _extract_feature_cache(
    dataset,
    network,
    output_dir: Path,
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    feature_path = output_dir / "frozen_features.npy"
    value_path = output_dir / "frozen_values.npy"
    channels = int(network.torso.stem[0].out_channels)
    feature_cache = np.lib.format.open_memmap(
        feature_path,
        mode="w+",
        dtype=np.float16,
        shape=(len(dataset), channels, network.cfg.height, network.cfg.width),
    )
    baseline_values = np.lib.format.open_memmap(
        value_path, mode="w+", dtype=np.float32, shape=(len(dataset),)
    )
    network.to(device).eval().requires_grad_(False)
    with torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            stop = min(start + batch_size, len(dataset))
            observations = torch.as_tensor(
                dataset.observations[start:stop], dtype=torch.float32, device=device
            )
            features = network.encode(observations)
            values = network.heads_from_features(features).value
            feature_cache[start:stop] = features.cpu().numpy().astype(np.float16)
            baseline_values[start:stop] = values.cpu().numpy().astype(np.float32)
    feature_cache.flush()
    baseline_values.flush()
    return np.load(feature_path, mmap_mode="r"), np.load(value_path, mmap_mode="r")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-fitted offline matchup IQL")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--feature-cache-dir")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--feature-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--monte-carlo-coefficient", type=float, default=0.0)
    parser.add_argument("--target-tau", type=float, default=0.005)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.feature_batch_size <= 0:
        raise ValueError("epochs and batch sizes must be positive")
    if not 0.0 < args.target_tau <= 1.0:
        raise ValueError("target tau must be in (0, 1]")
    if not 0.0 < args.gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1]")
    if not 0.0 <= args.monte_carlo_coefficient <= 1.0:
        raise ValueError("Monte Carlo coefficient must be in [0, 1]")

    output_dir = Path(args.out_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    dataset = load_matchup_dataset(args.dataset, cfg)
    backbone = load_rnad_network_checkpoint(
        args.backbone_checkpoint, cfg, device="cpu"
    )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.feature_cache_dir is None:
        feature_cache, baseline_values = _extract_feature_cache(
            dataset,
            backbone,
            output_dir,
            device=device,
            batch_size=args.feature_batch_size,
        )
        feature_cache_dir = output_dir
    else:
        feature_cache_dir = Path(args.feature_cache_dir)
        source_summary_path = feature_cache_dir / "summary.json"
        if not source_summary_path.exists():
            raise ValueError("reused feature cache requires its completed summary.json")
        source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
        if Path(source_summary["dataset"]).resolve() != Path(args.dataset).resolve():
            raise ValueError("reused feature cache belongs to a different dataset")
        if Path(source_summary["backbone_checkpoint"]).resolve() != Path(
            args.backbone_checkpoint
        ).resolve():
            raise ValueError("reused feature cache belongs to a different backbone")
        feature_cache = np.load(
            feature_cache_dir / "frozen_features.npy", mmap_mode="r"
        )
        baseline_values = np.load(
            feature_cache_dir / "frozen_values.npy", mmap_mode="r"
        )
        expected_channels = int(backbone.torso.stem[0].out_channels)
        expected_shape = (
            len(dataset),
            expected_channels,
            cfg.height,
            cfg.width,
        )
        if feature_cache.shape != expected_shape:
            raise ValueError("reused frozen feature cache shape mismatch")
        if baseline_values.shape != (len(dataset),):
            raise ValueError("reused frozen value cache shape mismatch")
    input_channels = int(feature_cache.shape[1])
    fold_games = game_folds(dataset.game_ids, args.folds, args.seed)
    all_indices = np.arange(len(dataset), dtype=np.int64)
    oof_q = np.full(len(dataset), np.nan, dtype=np.float32)
    oof_v = np.full(len(dataset), np.nan, dtype=np.float32)
    fold_records: list[dict[str, Any]] = []
    metrics_path = output_dir / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for fold_index, validation_games in enumerate(fold_games):
            validation_mask = np.isin(dataset.game_ids, validation_games)
            validation_indices = all_indices[validation_mask]
            training_indices = all_indices[~validation_mask]
            if not len(training_indices) or not len(validation_indices):
                raise ValueError("every IQL fold requires train and validation rows")
            torch.manual_seed(args.seed + fold_index * 10_007)
            critic = IQLFeatureCritic(
                cfg,
                input_channels=input_channels,
                hidden_channels=args.hidden_channels,
                blocks=args.blocks,
            ).to(device)
            target = copy.deepcopy(critic).eval().requires_grad_(False)
            optimizer = torch.optim.AdamW(
                critic.parameters(),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
            )
            row_weights = game_balanced_weights(dataset.game_ids[training_indices])
            rng = np.random.default_rng(args.seed + fold_index * 1009)
            epoch_records = []
            for epoch in range(1, args.epochs + 1):
                order = rng.permutation(len(training_indices))
                sums = {"loss": 0.0, "q_loss": 0.0, "v_loss": 0.0, "weight": 0.0}
                critic.train()
                for start in range(0, len(order), args.batch_size):
                    positions = order[start : start + args.batch_size]
                    rows = training_indices[positions]
                    weights = torch.as_tensor(
                        row_weights[positions], dtype=torch.float32, device=device
                    )
                    features = _tensor_features(feature_cache, rows, device)
                    actions = torch.as_tensor(
                        dataset.actions[rows], dtype=torch.long, device=device
                    )
                    rewards = torch.as_tensor(
                        dataset.rewards[rows], dtype=torch.float32, device=device
                    )
                    outcomes = torch.as_tensor(
                        dataset.outcomes[rows], dtype=torch.float32, device=device
                    )
                    dones = torch.as_tensor(
                        dataset.dones[rows], dtype=torch.bool, device=device
                    )
                    q1, q2, values = critic(features, actions)
                    with torch.no_grad():
                        target_q1, target_q2, _unused = target(features, actions)
                        minimum_target_q = torch.minimum(target_q1, target_q2)
                        next_values = torch.zeros(len(rows), device=device)
                        live = ~dones
                        if torch.any(live):
                            next_rows = dataset.next_indices[rows[live.cpu().numpy()]]
                            next_features = _tensor_features(
                                feature_cache, next_rows, device
                            )
                            next_values[live] = critic.values(next_features)
                        td_targets = rewards + args.gamma * live.float() * next_values
                        q_targets = (
                            (1.0 - args.monte_carlo_coefficient) * td_targets
                            + args.monte_carlo_coefficient * outcomes
                        )
                    per_q = 0.5 * (
                        (q1 - q_targets).square() + (q2 - q_targets).square()
                    )
                    per_v = expectile_loss(minimum_target_q - values, args.expectile)
                    denominator = weights.sum().clamp_min(1.0e-12)
                    q_loss = (per_q * weights).sum() / denominator
                    v_loss = (per_v * weights).sum() / denominator
                    loss = q_loss + v_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), args.gradient_clip)
                    optimizer.step()
                    _ema_update(target, critic, args.target_tau)
                    batch_weight = float(denominator.detach().cpu())
                    sums["loss"] += float(loss.detach().cpu()) * batch_weight
                    sums["q_loss"] += float(q_loss.detach().cpu()) * batch_weight
                    sums["v_loss"] += float(v_loss.detach().cpu()) * batch_weight
                    sums["weight"] += batch_weight
                record = {
                    "fold": fold_index,
                    "epoch": epoch,
                    "loss": sums["loss"] / sums["weight"],
                    "q_loss": sums["q_loss"] / sums["weight"],
                    "v_loss": sums["v_loss"] / sums["weight"],
                }
                epoch_records.append(record)
                metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
                metrics_file.flush()
                print(json.dumps(record, sort_keys=True), flush=True)

            q1, q2, values = _predict(
                critic,
                feature_cache,
                dataset.actions,
                validation_indices,
                device=device,
                batch_size=args.feature_batch_size,
            )
            q_values = np.minimum(q1, q2)
            oof_q[validation_indices] = q_values
            oof_v[validation_indices] = values
            metrics = _fold_metrics(
                dataset,
                validation_indices,
                q_values,
                values,
                baseline_values,
                args.gamma,
            )
            fold_record = {
                "fold": fold_index,
                "validation_games": validation_games.tolist(),
                "training_games": int(len(np.unique(dataset.game_ids[training_indices]))),
                "metrics": metrics,
                "final_training": epoch_records[-1],
            }
            fold_records.append(fold_record)
            torch.save(
                {
                    "format": "rnad-v4-matchup-iql-critic-v1",
                    "critic": critic.state_dict(),
                    "target": target.state_dict(),
                    "critic_kwargs": {
                        "input_channels": input_channels,
                        "hidden_channels": args.hidden_channels,
                        "blocks": args.blocks,
                    },
                    "config": str(Path(args.config).resolve()),
                    "dataset": str(Path(args.dataset).resolve()),
                    "backbone_checkpoint": str(Path(args.backbone_checkpoint).resolve()),
                    "fold": fold_index,
                    "validation_games": validation_games.tolist(),
                    "metrics": metrics,
                    "monte_carlo_coefficient": args.monte_carlo_coefficient,
                },
                output_dir / f"fold_{fold_index}.pt",
            )
            fold_message = {"fold_complete": fold_index, **metrics}
            metrics_file.write(json.dumps(fold_message, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(fold_message, sort_keys=True), flush=True)

    if not np.all(np.isfinite(oof_q)) or not np.all(np.isfinite(oof_v)):
        raise RuntimeError("cross-fitting did not produce every OOF prediction")
    aggregate = _aggregate_metrics(
        dataset,
        oof_q,
        oof_v,
        np.asarray(baseline_values),
        fold_records,
        args.gamma,
    )
    np.savez_compressed(
        output_dir / "oof_predictions.npz",
        q_values=oof_q,
        v_values=oof_v,
        advantages=oof_q - oof_v,
        game_ids=dataset.game_ids,
        timesteps=dataset.timesteps,
        actions=dataset.actions,
        outcomes=dataset.outcomes,
        action_in_deployment_support=dataset.action_in_deployment_support,
        teacher_overrides=dataset.teacher_overrides,
    )
    run_record = {
        "format": "rnad-v4-matchup-iql-crossfit-v1",
        "config": str(Path(args.config).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "backbone_checkpoint": str(Path(args.backbone_checkpoint).resolve()),
        "feature_cache_dir": str(feature_cache_dir.resolve()),
        "rows": len(dataset),
        "games": int(len(np.unique(dataset.game_ids))),
        "folds": args.folds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "expectile": args.expectile,
        "gamma": args.gamma,
        "monte_carlo_coefficient": args.monte_carlo_coefficient,
        "target_tau": args.target_tau,
        "gradient_clip": args.gradient_clip,
        "hidden_channels": args.hidden_channels,
        "blocks": args.blocks,
        "seed": args.seed,
        "fold_records": fold_records,
        "aggregate": aggregate,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(run_record, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"summary": aggregate}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
