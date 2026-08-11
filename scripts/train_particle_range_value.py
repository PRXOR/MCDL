"""Train particle-range values against a public-observation-only control."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.particle_range_dataset import (
    audit_particle_range_dataset,
    canonicalize_particle_range_dataset,
    game_disjoint_split,
)
from junqi.train.particle_range_value import (
    ParticleRangeValueHead,
    PublicScalarValueHead,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint


def _weighted_mse(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    return (weights * (predictions - targets).square()).sum(dim=1).mean()


def _numpy_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float | None]:
    errors = predictions - targets
    mse = float(np.mean(np.sum(weights * errors**2, axis=1)))
    mae = float(np.mean(np.sum(weights * np.abs(errors), axis=1)))
    decisive = np.abs(targets) > 1.0e-7
    sign_accuracy = (
        float(np.mean(np.sign(predictions[decisive]) == np.sign(targets[decisive])))
        if np.any(decisive)
        else None
    )
    flat_prediction = predictions.reshape(-1)
    flat_target = targets.reshape(-1)
    correlation = None
    if np.std(flat_prediction) > 1.0e-8 and np.std(flat_target) > 1.0e-8:
        correlation = float(np.corrcoef(flat_prediction, flat_target)[0, 1])
    return {
        "mse": mse,
        "mae": mae,
        "sign_accuracy": sign_accuracy,
        "correlation": correlation,
    }


def _game_errors(
    predictions: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    game_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    root_errors = np.sum(weights * (predictions - targets) ** 2, axis=1)
    games = np.unique(game_ids)
    return games, np.asarray(
        [np.mean(root_errors[game_ids == game]) for game in games],
        dtype=np.float64,
    )


def _bootstrap_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    seed: int,
    samples: int = 2_000,
) -> dict[str, float]:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    if numerator.shape != denominator.shape or numerator.ndim != 1:
        raise ValueError("bootstrap ratio arrays must align by game")
    point = float(np.mean(numerator) / max(np.mean(denominator), 1.0e-12))
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(numerator), size=(samples, len(numerator)))
    ratios = np.mean(numerator[sampled], axis=1) / np.maximum(
        np.mean(denominator[sampled], axis=1), 1.0e-12
    )
    return {
        "point": point,
        "ci_low": float(np.quantile(ratios, 0.025)),
        "ci_high": float(np.quantile(ratios, 0.975)),
        "bootstrap_samples": samples,
    }


def _precompute_features(
    network: nn.Module,
    observations: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    features = []
    with torch.no_grad():
        for start in range(0, len(observations), batch_size):
            batch = torch.as_tensor(
                observations[start : start + batch_size],
                dtype=torch.float32,
                device=device,
            )
            features.append(network.encode(batch).cpu())
    return torch.cat(features, dim=0)


def _evaluate(
    particle_head: ParticleRangeValueHead,
    scalar_head: PublicScalarValueHead,
    *,
    features: torch.Tensor,
    particles: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    root_ids: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict[str, np.ndarray]:
    particle_head.eval()
    scalar_head.eval()
    particle_predictions = []
    range_predictions = []
    scalar_predictions = []
    shuffled_predictions = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            public = features[selected].to(device)
            truth = particles[selected].to(device)
            batch_weights = weights[selected].to(device)
            output = particle_head(public, truth, batch_weights)
            particle_predictions.append(output.particle_values.cpu().numpy())
            range_predictions.append(output.range_value.cpu().numpy())
            scalar = scalar_head(public)
            scalar_predictions.append(scalar.cpu().numpy())

            shuffled = truth.clone()
            particle_count = truth.shape[1]
            for row, root_id in enumerate(root_ids[selected]):
                shift = 1 + int(root_id) % (particle_count - 1)
                shuffled[row] = torch.roll(truth[row], shifts=shift, dims=0)
            shuffled_predictions.append(
                particle_head(public, shuffled, batch_weights)
                .particle_values.cpu()
                .numpy()
            )
    return {
        "particle": np.concatenate(particle_predictions),
        "range": np.concatenate(range_predictions),
        "scalar": np.concatenate(scalar_predictions),
        "shuffled": np.concatenate(shuffled_predictions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Particle-range value training")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--range-loss-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(
        args.hidden_channels,
        args.blocks,
        args.epochs,
        args.patience,
        args.batch_size,
    ) <= 0:
        raise ValueError("particle-range training dimensions must be positive")
    if args.learning_rate <= 0.0 or args.weight_decay < 0.0:
        raise ValueError("particle-range optimizer settings are invalid")
    if args.range_loss_weight < 0.0:
        raise ValueError("particle-range range loss weight cannot be negative")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device_name = (
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    with np.load(args.data, allow_pickle=False) as loaded:
        raw_data = {key: loaded[key] for key in loaded.files}
    audit = audit_particle_range_dataset(raw_data, cfg)
    arrays = canonicalize_particle_range_dataset(raw_data, cfg)
    train_indices, validation_indices = game_disjoint_split(
        arrays["game_ids"],
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )

    checkpoint = str(Path(args.checkpoint).resolve())
    expected_checkpoint = str(np.asarray(raw_data["continuation_checkpoint"]).item())
    if Path(expected_checkpoint).resolve() != Path(checkpoint):
        raise ValueError("training checkpoint differs from data continuation checkpoint")
    network = load_rnad_network_checkpoint(checkpoint, cfg, device=str(device))
    if not hasattr(network, "encode"):
        raise ValueError("particle-range training requires an encodable R-NaD backbone")
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    network.eval()
    features = _precompute_features(
        network,
        arrays["observations"],
        device=device,
        batch_size=max(args.batch_size, 32),
    )
    del network
    if device.type == "cuda":
        torch.cuda.empty_cache()

    truth_particles = torch.as_tensor(arrays["truth_particles"], dtype=torch.float32)
    targets = torch.as_tensor(arrays["particle_targets"], dtype=torch.float32)
    weights = torch.as_tensor(arrays["particle_weights"], dtype=torch.float32)
    public_channels = int(features.shape[1])
    torch.manual_seed(args.seed + 1)
    particle_head = ParticleRangeValueHead(
        public_channels=public_channels,
        hidden_channels=args.hidden_channels,
        blocks=args.blocks,
    ).to(device)
    torch.manual_seed(args.seed + 2)
    scalar_head = PublicScalarValueHead(
        public_channels=public_channels,
        hidden_channels=args.hidden_channels,
        blocks=args.blocks,
    ).to(device)
    particle_optimizer = torch.optim.AdamW(
        particle_head.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scalar_optimizer = torch.optim.AdamW(
        scalar_head.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    rng = np.random.default_rng(args.seed + 3)
    history = []
    best_particle_loss = float("inf")
    best_scalar_loss = float("inf")
    best_particle_state = None
    best_scalar_state = None
    particle_stale = 0
    scalar_stale = 0
    for epoch in range(1, args.epochs + 1):
        particle_head.train()
        scalar_head.train()
        shuffled_train = rng.permutation(train_indices)
        for start in range(0, len(shuffled_train), args.batch_size):
            selected = shuffled_train[start : start + args.batch_size]
            public = features[selected].to(device)
            truth = truth_particles[selected].to(device)
            target = targets[selected].to(device)
            batch_weights = weights[selected].to(device)
            range_target = (batch_weights * target).sum(dim=1)

            particle_optimizer.zero_grad(set_to_none=True)
            output = particle_head(public, truth, batch_weights)
            particle_loss = _weighted_mse(
                output.particle_values, target, batch_weights
            ) + args.range_loss_weight * torch.mean(
                (output.range_value - range_target).square()
            )
            particle_loss.backward()
            torch.nn.utils.clip_grad_norm_(particle_head.parameters(), 5.0)
            particle_optimizer.step()

            scalar_optimizer.zero_grad(set_to_none=True)
            scalar = scalar_head(public)
            scalar_loss = _weighted_mse(
                scalar[:, None].expand_as(target), target, batch_weights
            )
            scalar_loss.backward()
            torch.nn.utils.clip_grad_norm_(scalar_head.parameters(), 5.0)
            scalar_optimizer.step()

        validation = _evaluate(
            particle_head,
            scalar_head,
            features=features,
            particles=truth_particles,
            targets=targets,
            weights=weights,
            root_ids=arrays["root_ids"],
            indices=validation_indices,
            device=device,
            batch_size=args.batch_size,
        )
        validation_targets = arrays["particle_targets"][validation_indices]
        validation_weights = arrays["particle_weights"][validation_indices]
        particle_loss_value = _numpy_metrics(
            validation["particle"], validation_targets, validation_weights
        )["mse"]
        scalar_matrix = np.repeat(
            validation["scalar"][:, None], validation_targets.shape[1], axis=1
        )
        scalar_loss_value = _numpy_metrics(
            scalar_matrix, validation_targets, validation_weights
        )["mse"]
        assert isinstance(particle_loss_value, float)
        assert isinstance(scalar_loss_value, float)
        history.append(
            {
                "epoch": epoch,
                "validation_particle_mse": particle_loss_value,
                "validation_scalar_mse": scalar_loss_value,
            }
        )
        if particle_loss_value < best_particle_loss - 1.0e-7:
            best_particle_loss = particle_loss_value
            best_particle_state = copy.deepcopy(particle_head.state_dict())
            particle_stale = 0
        else:
            particle_stale += 1
        if scalar_loss_value < best_scalar_loss - 1.0e-7:
            best_scalar_loss = scalar_loss_value
            best_scalar_state = copy.deepcopy(scalar_head.state_dict())
            scalar_stale = 0
        else:
            scalar_stale += 1
        if epoch == 1 or epoch % 20 == 0:
            print(
                f"epoch={epoch} particle_val_mse={particle_loss_value:.6f} "
                f"scalar_val_mse={scalar_loss_value:.6f}",
                flush=True,
            )
        if particle_stale >= args.patience and scalar_stale >= args.patience:
            break

    if best_particle_state is None or best_scalar_state is None:
        raise RuntimeError("particle-range training did not produce a checkpoint")
    particle_head.load_state_dict(best_particle_state)
    scalar_head.load_state_dict(best_scalar_state)
    validation = _evaluate(
        particle_head,
        scalar_head,
        features=features,
        particles=truth_particles,
        targets=targets,
        weights=weights,
        root_ids=arrays["root_ids"],
        indices=validation_indices,
        device=device,
        batch_size=args.batch_size,
    )
    validation_targets = arrays["particle_targets"][validation_indices]
    validation_weights = arrays["particle_weights"][validation_indices]
    scalar_matrix = np.repeat(
        validation["scalar"][:, None], validation_targets.shape[1], axis=1
    )
    particle_metrics = _numpy_metrics(
        validation["particle"], validation_targets, validation_weights
    )
    scalar_metrics = _numpy_metrics(
        scalar_matrix, validation_targets, validation_weights
    )
    shuffled_metrics = _numpy_metrics(
        validation["shuffled"], validation_targets, validation_weights
    )
    range_targets = np.sum(validation_weights * validation_targets, axis=1)
    range_particle_mse = float(np.mean((validation["range"] - range_targets) ** 2))
    range_scalar_mse = float(np.mean((validation["scalar"] - range_targets) ** 2))

    validation_games = arrays["game_ids"][validation_indices]
    games, particle_game_error = _game_errors(
        validation["particle"],
        validation_targets,
        validation_weights,
        validation_games,
    )
    scalar_games, scalar_game_error = _game_errors(
        scalar_matrix, validation_targets, validation_weights, validation_games
    )
    shuffled_games, shuffled_game_error = _game_errors(
        validation["shuffled"],
        validation_targets,
        validation_weights,
        validation_games,
    )
    if not np.array_equal(games, scalar_games) or not np.array_equal(
        games, shuffled_games
    ):
        raise RuntimeError("game-balanced metrics lost provenance alignment")
    particle_vs_scalar = _bootstrap_ratio(
        particle_game_error, scalar_game_error, seed=args.seed + 101
    )
    shuffled_vs_particle = _bootstrap_ratio(
        shuffled_game_error, particle_game_error, seed=args.seed + 103
    )
    range_ratio = range_particle_mse / max(range_scalar_mse, 1.0e-12)
    gate_checks = {
        "validation_games_at_least_8": len(games) >= 8,
        "unique_particle_fraction_at_least_0_70": (
            float(audit["mean_unique_particle_fraction"]) >= 0.70
        ),
        "nonzero_within_root_fraction_at_least_0_25": (
            float(audit["nonzero_within_root_fraction"]) >= 0.25
        ),
        "particle_scalar_ratio_at_most_0_85": particle_vs_scalar["point"] <= 0.85,
        "particle_scalar_ci_high_at_most_1": particle_vs_scalar["ci_high"] <= 1.0,
        "shuffle_ratio_at_least_1_10": shuffled_vs_particle["point"] >= 1.10,
        "shuffle_ci_low_at_least_1": shuffled_vs_particle["ci_low"] >= 1.0,
        "range_ratio_at_most_1": range_ratio <= 1.0,
    }
    status = "accepted" if all(gate_checks.values()) else "rejected"
    report = {
        "format": "particle-range-value-training-v1",
        "experiment": "H-RV-01",
        "status": status,
        "data": str(Path(args.data).resolve()),
        "base_checkpoint": checkpoint,
        "device": str(device),
        "seed": args.seed,
        "train_rows": int(len(train_indices)),
        "validation_rows": int(len(validation_indices)),
        "train_games": int(len(np.unique(arrays["game_ids"][train_indices]))),
        "validation_games": int(len(games)),
        "epochs_completed": int(len(history)),
        "best_particle_validation_mse": best_particle_loss,
        "best_scalar_validation_mse": best_scalar_loss,
        "particle_metrics": particle_metrics,
        "scalar_metrics": scalar_metrics,
        "shuffled_particle_metrics": shuffled_metrics,
        "range_particle_mse": range_particle_mse,
        "range_scalar_mse": range_scalar_mse,
        "range_mse_ratio": range_ratio,
        "particle_vs_scalar_game_bootstrap": particle_vs_scalar,
        "shuffled_vs_particle_game_bootstrap": shuffled_vs_particle,
        "gate_checks": gate_checks,
        "data_audit": audit,
        "particle_parameters": int(
            sum(parameter.numel() for parameter in particle_head.parameters())
        ),
        "scalar_parameters": int(
            sum(parameter.numel() for parameter in scalar_head.parameters())
        ),
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(
        {
            "format": "particle-range-value-head-v1",
            "particle_head": {
                key: value.detach().cpu() for key, value in particle_head.state_dict().items()
            },
            "scalar_head": {
                key: value.detach().cpu() for key, value in scalar_head.state_dict().items()
            },
            "head_kwargs": {
                "public_channels": public_channels,
                "hidden_channels": args.hidden_channels,
                "blocks": args.blocks,
            },
            "base_checkpoint": checkpoint,
            "data": str(Path(args.data).resolve()),
            "train_game_ids": np.unique(arrays["game_ids"][train_indices]),
            "validation_game_ids": games,
            "metrics": report,
        },
        output_dir / "best.pt",
    )
    print(
        f"status={status} particle_scalar_ratio={particle_vs_scalar['point']:.4f} "
        f"ci=[{particle_vs_scalar['ci_low']:.4f},"
        f"{particle_vs_scalar['ci_high']:.4f}] "
        f"shuffle_ratio={shuffled_vs_particle['point']:.4f} "
        f"range_ratio={range_ratio:.4f} output={output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
