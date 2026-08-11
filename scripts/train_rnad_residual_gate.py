"""Train a bootstrapped residual gate on paired counterfactual utilities."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from junqi.agents.residual_gate import (
    ResidualGateMember,
    extract_residual_gate_features,
    residual_gate_feature_dim,
)
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import load_rnad_network_checkpoint


def _load_counterfactual_data(paths, weights, cfg):
    required = {
        "obs",
        "action_mask",
        "player",
        "teacher_action",
        "student_action",
        "teacher_advantage",
        "sample_weight",
        "game_id",
        "leaky",
    }
    chunks = []
    next_game_id = 0
    for path, dataset_weight in zip(paths, weights, strict=True):
        data = dict(np.load(path, allow_pickle=False))
        missing = sorted(required - data.keys())
        if missing:
            raise ValueError(f"counterfactual dataset missing arrays: {missing}")
        if np.any(np.asarray(data["leaky"], dtype=bool)):
            raise ValueError(f"counterfactual dataset is marked leaky: {path}")
        rows = len(data["teacher_action"])
        targets = np.asarray(data["teacher_advantage"], dtype=np.float32)
        row_weights = (
            np.asarray(data["sample_weight"], dtype=np.float32)
            * float(dataset_weight)
        )
        if rows == 0:
            raise ValueError(f"counterfactual dataset has no retained rows: {path}")
        if not np.all(np.isfinite(targets)):
            raise ValueError(f"counterfactual dataset has non-finite targets: {path}")
        if not np.all(np.isfinite(row_weights)) or np.any(row_weights < 0.0):
            raise ValueError(f"counterfactual dataset has invalid weights: {path}")
        if not np.any(row_weights > 0.0):
            raise ValueError(f"counterfactual dataset has no positive weights: {path}")
        unique_games, local_ids = np.unique(data["game_id"], return_inverse=True)
        canonical_obs = np.empty_like(data["obs"], dtype=np.float32)
        canonical_masks = np.empty_like(data["action_mask"], dtype=bool)
        teacher_actions = np.empty(rows, dtype=np.int64)
        student_actions = np.empty(rows, dtype=np.int64)
        for row in range(rows):
            player = int(data["player"][row])
            canonical_obs[row] = encoding.canonicalize_observation(
                np.asarray(data["obs"][row], dtype=np.float32), cfg, player
            )
            canonical_masks[row] = encoding.canonicalize_mask(
                np.asarray(data["action_mask"][row], dtype=bool), cfg, player
            )
            teacher_actions[row] = encoding.canonicalize_action(
                int(data["teacher_action"][row]), cfg, player
            )
            student_actions[row] = encoding.canonicalize_action(
                int(data["student_action"][row]), cfg, player
            )
            if not canonical_masks[row, teacher_actions[row]]:
                raise ValueError("counterfactual teacher action is illegal")
            if not canonical_masks[row, student_actions[row]]:
                raise ValueError("counterfactual student action is illegal")
        chunks.append(
            {
                "observations": canonical_obs,
                "legal_masks": canonical_masks,
                "teacher_actions": teacher_actions,
                "student_actions": student_actions,
                "targets": targets,
                "weights": row_weights,
                "game_ids": local_ids.astype(np.int64) + next_game_id,
            }
        )
        next_game_id += len(unique_games)
    return {
        key: np.concatenate([chunk[key] for chunk in chunks], axis=0)
        for key in chunks[0]
    }


@torch.no_grad()
def _extract_all_features(network, arrays, cfg, device, batch_size):
    output = []
    for start in range(0, len(arrays["targets"]), batch_size):
        end = start + batch_size
        observations = torch.as_tensor(
            arrays["observations"][start:end], device=device
        )
        masks = torch.as_tensor(
            arrays["legal_masks"][start:end].reshape(
                -1, cfg.num_cells, cfg.num_cells
            ),
            dtype=torch.bool,
            device=device,
        )
        output.append(
            extract_residual_gate_features(
                network,
                observations,
                masks,
                torch.as_tensor(
                    arrays["teacher_actions"][start:end],
                    dtype=torch.long,
                    device=device,
                ),
                torch.as_tensor(
                    arrays["student_actions"][start:end],
                    dtype=torch.long,
                    device=device,
                ),
            ).cpu()
        )
    return torch.cat(output, dim=0)


def _weighted_huber(prediction, target, weight):
    per_row = F.smooth_l1_loss(prediction, target, reduction="none", beta=0.25)
    return (per_row * weight).sum() / weight.sum().clamp_min(1.0e-12)


def _evaluate_predictions(predictions, targets, weights):
    mean = predictions.mean(axis=0)
    std = predictions.std(axis=0)
    normalizer = max(float(weights.sum()), 1.0e-12)
    mae = float((weights * np.abs(mean - targets)).sum() / normalizer)
    sign_accuracy = float(
        (weights * ((mean > 0.0) == (targets > 0.0))).sum() / normalizer
    )
    target_mean = float((weights * targets).sum() / normalizer)
    prediction_mean = float((weights * mean).sum() / normalizer)
    centered_target = targets - target_mean
    centered_prediction = mean - prediction_mean
    target_variance = float(
        (weights * centered_target**2).sum() / normalizer
    )
    prediction_variance = float(
        (weights * centered_prediction**2).sum() / normalizer
    )
    covariance = float(
        (weights * centered_target * centered_prediction).sum() / normalizer
    )
    correlation = covariance / max(
        np.sqrt(target_variance * prediction_variance), 1.0e-12
    )
    decisive = np.abs(targets) > 1.0e-6
    decisive_weight = float(weights[decisive].sum())
    decisive_sign_accuracy = float(
        (
            weights[decisive]
            * ((mean[decisive] > 0.0) == (targets[decisive] > 0.0))
        ).sum()
        / max(decisive_weight, 1.0e-12)
    )
    return mean, std, {
        "mae": mae,
        "sign_accuracy": sign_accuracy,
        "decisive_sign_accuracy": decisive_sign_accuracy,
        "weighted_correlation": float(correlation),
        "effective_sample_size": float(
            normalizer**2 / max(float((weights**2).sum()), 1.0e-12)
        ),
        "mean_uncertainty": float(std.mean()),
    }


def _calibrate_thresholds(
    predictions,
    targets,
    weights,
    *,
    minimum_precision,
    minimum_decisions,
    min_positive_fraction,
):
    means = predictions.mean(axis=0)
    uncertainties = predictions.std(axis=0)
    positive_fraction = (predictions > 0.0).mean(axis=0)
    positive_means = means[means > 0.0]
    if not len(positive_means):
        return float("inf"), 0.0, {"precision": 1.0, "coverage": 0.0, "decisions": 0}
    margins = np.unique(
        np.concatenate(
            ([0.0], np.quantile(positive_means, [0.2, 0.4, 0.6, 0.8]))
        )
    )
    uncertainty_limits = np.unique(
        np.quantile(uncertainties, [0.2, 0.4, 0.6, 0.8, 1.0])
    )
    best = None
    for margin in margins:
        for uncertainty_limit in uncertainty_limits:
            selected = (
                (means >= margin)
                & (uncertainties <= uncertainty_limit + 1.0e-12)
                & (positive_fraction >= min_positive_fraction)
            )
            decisions = int(selected.sum())
            if decisions < minimum_decisions:
                continue
            selected_weight = weights[selected]
            precision = float(
                (
                    selected_weight * (targets[selected] > 0.0)
                ).sum()
                / max(float(selected_weight.sum()), 1.0e-12)
            )
            if precision + 1.0e-9 < minimum_precision:
                continue
            coverage = decisions / len(targets)
            candidate = (coverage, precision, -float(margin), float(uncertainty_limit))
            if best is None or candidate > best[0]:
                best = (
                    candidate,
                    float(margin),
                    float(uncertainty_limit),
                    {
                        "precision": precision,
                        "coverage": coverage,
                        "decisions": decisions,
                    },
                )
    if best is None:
        return float("inf"), 0.0, {"precision": 1.0, "coverage": 0.0, "decisions": 0}
    return best[1], best[2], best[3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train R-NaD residual gate ensemble")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--active-checkpoint", required=True)
    parser.add_argument("--dataset", nargs="+", required=True)
    parser.add_argument("--dataset-weights", type=float, nargs="+", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--minimum-precision", type=float, default=0.75)
    parser.add_argument("--minimum-decisions", type=int, default=3)
    parser.add_argument("--min-positive-fraction", type=float, default=0.8)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=860)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.members < 2 or args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("members, epochs, and batch size must be positive")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation fraction must be in (0, 1)")
    weights = (
        [1.0] * len(args.dataset)
        if args.dataset_weights is None
        else [float(weight) for weight in args.dataset_weights]
    )
    if len(weights) != len(args.dataset) or any(weight <= 0.0 for weight in weights):
        raise ValueError("dataset weights must be positive and match datasets")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    arrays = _load_counterfactual_data(args.dataset, weights, cfg)
    rng = np.random.default_rng(args.seed)
    game_ids = np.unique(arrays["game_ids"])
    rng.shuffle(game_ids)
    validation_count = max(1, int(round(len(game_ids) * args.validation_fraction)))
    validation_games = set(game_ids[:validation_count].tolist())
    validation_indices = np.asarray(
        [i for i, game in enumerate(arrays["game_ids"]) if game in validation_games],
        dtype=np.int64,
    )
    training_indices = np.asarray(
        [i for i, game in enumerate(arrays["game_ids"]) if game not in validation_games],
        dtype=np.int64,
    )
    if not len(training_indices) or not len(validation_indices):
        raise ValueError("residual gate dataset needs at least two games")

    network = load_rnad_network_checkpoint(
        args.active_checkpoint, cfg, device=args.device
    )
    network.requires_grad_(False)
    all_features = _extract_all_features(
        network, arrays, cfg, args.device, args.batch_size
    )
    feature_mean = all_features[training_indices].mean(dim=0)
    feature_std = all_features[training_indices].std(dim=0, unbiased=False).clamp_min(1.0e-6)
    normalized = (all_features - feature_mean) / feature_std
    targets = torch.as_tensor(arrays["targets"], dtype=torch.float32)
    sample_weights = torch.as_tensor(arrays["weights"], dtype=torch.float32)
    training_games = np.unique(arrays["game_ids"][training_indices])
    member_states = []
    member_validation_predictions = []
    member_records = []
    for member_index in range(args.members):
        member_seed = args.seed + member_index * 10_007
        member_rng = np.random.default_rng(member_seed)
        torch.manual_seed(member_seed)
        sampled_games = member_rng.choice(
            training_games, size=len(training_games), replace=True
        )
        bootstrap_indices = np.concatenate(
            [np.flatnonzero(arrays["game_ids"] == game) for game in sampled_games]
        )
        model = ResidualGateMember(
            residual_gate_feature_dim(network), args.hidden_dim
        ).to(args.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        best_loss = float("inf")
        best_state = None
        stale = 0
        for epoch in range(1, args.epochs + 1):
            member_rng.shuffle(bootstrap_indices)
            model.train()
            for start in range(0, len(bootstrap_indices), args.batch_size):
                indices = bootstrap_indices[start : start + args.batch_size]
                prediction = model(normalized[indices].to(args.device))
                loss = _weighted_huber(
                    prediction,
                    targets[indices].to(args.device),
                    sample_weights[indices].to(args.device),
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                validation_prediction = model(
                    normalized[validation_indices].to(args.device)
                )
                validation_loss = float(
                    _weighted_huber(
                        validation_prediction,
                        targets[validation_indices].to(args.device),
                        sample_weights[validation_indices].to(args.device),
                    )
                )
            if validation_loss + 1.0e-7 < best_loss:
                best_loss = validation_loss
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    break
        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            validation_prediction = model(
                normalized[validation_indices].to(args.device)
            ).cpu().numpy()
        member_states.append({key: value.cpu() for key, value in best_state.items()})
        member_validation_predictions.append(validation_prediction)
        member_records.append(
            {
                "member": member_index,
                "best_validation_loss": best_loss,
                "epochs": epoch,
                "bootstrap_rows": len(bootstrap_indices),
            }
        )

    predictions = np.stack(member_validation_predictions)
    validation_targets = arrays["targets"][validation_indices]
    validation_weights = arrays["weights"][validation_indices]
    _mean, _std, prediction_metrics = _evaluate_predictions(
        predictions, validation_targets, validation_weights
    )
    decision_margin, max_uncertainty, calibration = _calibrate_thresholds(
        predictions,
        validation_targets,
        validation_weights,
        minimum_precision=args.minimum_precision,
        minimum_decisions=args.minimum_decisions,
        min_positive_fraction=args.min_positive_fraction,
    )
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format": "rnad-v4-residual-gate-v1",
        "active_checkpoint": str(Path(args.active_checkpoint).resolve()),
        "config": str(Path(args.config).resolve()),
        "datasets": [str(Path(path).resolve()) for path in args.dataset],
        "dataset_weights": weights,
        "feature_dim": residual_gate_feature_dim(network),
        "hidden_dim": args.hidden_dim,
        "members": member_states,
        "feature_mean": feature_mean.cpu(),
        "feature_std": feature_std.cpu(),
        "decision_margin": decision_margin,
        "max_uncertainty": max_uncertainty,
        "min_positive_fraction": args.min_positive_fraction,
        "training_rows": len(training_indices),
        "validation_rows": len(validation_indices),
        "validation_metrics": prediction_metrics,
        "calibration": calibration,
        "member_records": member_records,
        "seed": args.seed,
    }
    torch.save(checkpoint, output_dir / "gate.pt")
    (output_dir / "metrics.json").write_text(
        json.dumps(
            {
                **prediction_metrics,
                **{f"gate_{key}": value for key, value in calibration.items()},
                "decision_margin": decision_margin,
                "max_uncertainty": max_uncertainty,
                "training_rows": len(training_indices),
                "validation_rows": len(validation_indices),
                "members": member_records,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({**prediction_metrics, **calibration, "decision_margin": decision_margin, "max_uncertainty": max_uncertainty}, sort_keys=True))


if __name__ == "__main__":
    main()
