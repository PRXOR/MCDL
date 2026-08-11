"""Train a residual gate with game-level out-of-fold calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.residual_gate import ResidualGateMember, residual_gate_feature_dim
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from scripts.train_rnad_residual_gate import (
    _calibrate_thresholds,
    _evaluate_predictions,
    _extract_all_features,
    _load_counterfactual_data,
    _weighted_huber,
)


def _train_member_fixed(
    normalized,
    targets,
    weights,
    game_ids,
    training_indices,
    *,
    feature_dim,
    hidden_dim,
    epochs,
    batch_size,
    learning_rate,
    weight_decay,
    seed,
    device,
):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    training_games = np.unique(game_ids[training_indices])
    sampled_games = rng.choice(
        training_games, size=len(training_games), replace=True
    )
    bootstrap_indices = np.concatenate(
        [
            np.intersect1d(
                training_indices,
                np.flatnonzero(game_ids == game),
                assume_unique=False,
            )
            for game in sampled_games
        ]
    )
    model = ResidualGateMember(feature_dim, hidden_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    for _epoch in range(epochs):
        rng.shuffle(bootstrap_indices)
        model.train()
        for start in range(0, len(bootstrap_indices), batch_size):
            indices = bootstrap_indices[start : start + batch_size]
            prediction = model(normalized[indices].to(device))
            loss = _weighted_huber(
                prediction,
                targets[indices].to(device),
                weights[indices].to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return model.eval(), len(bootstrap_indices)


def main() -> None:
    parser = argparse.ArgumentParser(description="OOF-calibrated R-NaD residual gate")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--active-checkpoint", required=True)
    parser.add_argument("--dataset", nargs="+", required=True)
    parser.add_argument("--dataset-weights", type=float, nargs="+", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--minimum-precision", type=float, default=0.75)
    parser.add_argument("--minimum-decisions", type=int, default=8)
    parser.add_argument("--min-positive-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=864)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.folds < 2 or args.members < 2 or args.epochs <= 0:
        raise ValueError("folds, members, and epochs must be at least two/two/one")
    dataset_weights = (
        [1.0] * len(args.dataset)
        if args.dataset_weights is None
        else [float(value) for value in args.dataset_weights]
    )
    if len(dataset_weights) != len(args.dataset) or any(
        value <= 0.0 for value in dataset_weights
    ):
        raise ValueError("dataset weights must be positive and match datasets")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    arrays = _load_counterfactual_data(
        args.dataset, dataset_weights, cfg
    )
    network = load_rnad_network_checkpoint(
        args.active_checkpoint, cfg, device=args.device
    )
    network.requires_grad_(False)
    features = _extract_all_features(
        network, arrays, cfg, args.device, args.batch_size
    )
    targets = torch.as_tensor(arrays["targets"], dtype=torch.float32)
    weights = torch.as_tensor(arrays["weights"], dtype=torch.float32)
    game_ids = arrays["game_ids"]
    unique_games = np.unique(game_ids)
    if len(unique_games) < args.folds:
        raise ValueError("residual gate dataset has fewer games than folds")
    rng = np.random.default_rng(args.seed)
    rng.shuffle(unique_games)
    fold_games = [set(unique_games[index:: args.folds].tolist()) for index in range(args.folds)]
    feature_dim = residual_gate_feature_dim(network)
    oof_predictions = np.zeros((args.members, len(targets)), dtype=np.float32)
    fold_records = []
    all_indices = np.arange(len(targets), dtype=np.int64)
    for fold, held_out_games in enumerate(fold_games):
        validation_indices = np.asarray(
            [index for index, game in enumerate(game_ids) if game in held_out_games],
            dtype=np.int64,
        )
        training_indices = np.setdiff1d(
            all_indices, validation_indices, assume_unique=True
        )
        feature_mean = features[training_indices].mean(dim=0)
        feature_std = features[training_indices].std(
            dim=0, unbiased=False
        ).clamp_min(1.0e-6)
        normalized = (features - feature_mean) / feature_std
        for member_index in range(args.members):
            member_seed = (
                args.seed + fold * 100_003 + member_index * 10_007
            )
            model, bootstrap_rows = _train_member_fixed(
                normalized,
                targets,
                weights,
                game_ids,
                training_indices,
                feature_dim=feature_dim,
                hidden_dim=args.hidden_dim,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                seed=member_seed,
                device=args.device,
            )
            with torch.no_grad():
                oof_predictions[member_index, validation_indices] = (
                    model(normalized[validation_indices].to(args.device))
                    .cpu()
                    .numpy()
                )
            fold_records.append(
                {
                    "fold": fold,
                    "member": member_index,
                    "training_rows": len(training_indices),
                    "validation_rows": len(validation_indices),
                    "bootstrap_rows": bootstrap_rows,
                }
            )

    target_np = targets.numpy()
    weight_np = weights.numpy()
    _mean, _std, oof_metrics = _evaluate_predictions(
        oof_predictions, target_np, weight_np
    )
    decision_margin, max_uncertainty, calibration = _calibrate_thresholds(
        oof_predictions,
        target_np,
        weight_np,
        minimum_precision=args.minimum_precision,
        minimum_decisions=args.minimum_decisions,
        min_positive_fraction=args.min_positive_fraction,
    )

    final_mean = features.mean(dim=0)
    final_std = features.std(dim=0, unbiased=False).clamp_min(1.0e-6)
    final_normalized = (features - final_mean) / final_std
    final_states = []
    final_records = []
    for member_index in range(args.members):
        member_seed = args.seed + 900_001 + member_index * 10_007
        model, bootstrap_rows = _train_member_fixed(
            final_normalized,
            targets,
            weights,
            game_ids,
            all_indices,
            feature_dim=feature_dim,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            seed=member_seed,
            device=args.device,
        )
        final_states.append(
            {key: value.cpu() for key, value in model.state_dict().items()}
        )
        final_records.append(
            {"member": member_index, "bootstrap_rows": bootstrap_rows}
        )

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format": "rnad-v4-residual-gate-v1",
        "calibration_method": "game-level-k-fold-oof",
        "active_checkpoint": str(Path(args.active_checkpoint).resolve()),
        "config": str(Path(args.config).resolve()),
        "datasets": [str(Path(path).resolve()) for path in args.dataset],
        "dataset_weights": dataset_weights,
        "feature_dim": feature_dim,
        "hidden_dim": args.hidden_dim,
        "members": final_states,
        "feature_mean": final_mean.cpu(),
        "feature_std": final_std.cpu(),
        "decision_margin": decision_margin,
        "max_uncertainty": max_uncertainty,
        "min_positive_fraction": args.min_positive_fraction,
        "training_rows": len(targets),
        "validation_rows": len(targets),
        "validation_metrics": oof_metrics,
        "calibration": calibration,
        "folds": args.folds,
        "fold_records": fold_records,
        "member_records": final_records,
        "epochs": args.epochs,
        "seed": args.seed,
    }
    torch.save(checkpoint, output_dir / "gate.pt")
    metrics = {
        **oof_metrics,
        **{f"gate_{key}": value for key, value in calibration.items()},
        "decision_margin": decision_margin,
        "max_uncertainty": max_uncertainty,
        "folds": args.folds,
        "members": args.members,
        "epochs": args.epochs,
        "rows": len(targets),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
