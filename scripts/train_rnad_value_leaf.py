"""Train a dedicated R-NaD value leaf on complete search-policy games."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.rnad_network import RNaDPolicyValueNet
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.value_leaf import (
    canonicalize_value_leaf_dataset,
    game_balanced_value_weights,
    split_value_games,
    weighted_value_metrics,
)


@torch.no_grad()
def _evaluate(network, arrays, indices, weights, *, device, batch_size):
    network.eval()
    predictions = []
    for start in range(0, len(indices), batch_size):
        rows = indices[start : start + batch_size]
        observations = torch.as_tensor(arrays["observations"][rows], device=device)
        predictions.append(torch.tanh(network(observations).value).cpu().numpy())
    return weighted_value_metrics(
        np.concatenate(predictions),
        arrays["targets"][indices],
        weights[indices],
    )


def _cpu_state_dict(network) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in network.state_dict().items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Outcome-supervised R-NaD value leaf")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--eagerness-alpha", type=float, default=None)
    parser.add_argument(
        "--train-torso",
        action="store_true",
        help="Also update the shared torso; the default trains only the state-value head",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        raise ValueError("epochs, patience, and batch size must be positive")
    if args.learning_rate <= 0.0 or args.weight_decay < 0.0:
        raise ValueError("optimizer settings are invalid")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment_cfg = config_dict.get("deployment", {})
    eagerness_alpha = float(
        args.eagerness_alpha
        if args.eagerness_alpha is not None
        else deployment_cfg.get("eagerness_alpha", 1.0)
    )

    with np.load(args.dataset, allow_pickle=False) as source:
        arrays = canonicalize_value_leaf_dataset(
            {
                name: source[name]
                for name in ("obs", "player", "winner", "game_id", "move_id", "leaky")
                if name in source
            },
            cfg,
            eagerness_alpha=eagerness_alpha,
        )
    training_indices, validation_indices = split_value_games(
        arrays["game_ids"],
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    weights = game_balanced_value_weights(arrays["game_ids"])

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    network = load_rnad_network_checkpoint(
        args.base_checkpoint, cfg, device=args.device
    )
    if not isinstance(network, RNaDPolicyValueNet):
        raise ValueError("value-leaf training requires a plain R-NaD checkpoint")
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    for parameter in network.value_head.parameters():
        parameter.requires_grad_(True)
    if args.train_torso:
        for parameter in network.torso.parameters():
            parameter.requires_grad_(True)
    trainable = [parameter for parameter in network.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    baseline_train = _evaluate(
        network,
        arrays,
        training_indices,
        weights,
        device=args.device,
        batch_size=args.batch_size,
    )
    baseline_validation = _evaluate(
        network,
        arrays,
        validation_indices,
        weights,
        device=args.device,
        batch_size=args.batch_size,
    )
    best_validation_mse = baseline_validation["mse"]
    best_epoch = 0
    best_state = _cpu_state_dict(network)
    epochs_without_improvement = 0

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        baseline_record = {
            "epoch": 0,
            **{f"train_{key}": value for key, value in baseline_train.items()},
            **{
                f"validation_{key}": value
                for key, value in baseline_validation.items()
            },
        }
        metrics_file.write(json.dumps(baseline_record, sort_keys=True) + "\n")
        metrics_file.flush()
        print(json.dumps(baseline_record, sort_keys=True), flush=True)

        for epoch in range(1, args.epochs + 1):
            shuffled = training_indices.copy()
            rng.shuffle(shuffled)
            network.train()
            for start in range(0, len(shuffled), args.batch_size):
                rows = shuffled[start : start + args.batch_size]
                observations = torch.as_tensor(
                    arrays["observations"][rows], device=args.device
                )
                targets = torch.as_tensor(arrays["targets"][rows], device=args.device)
                batch_weights = torch.as_tensor(weights[rows], device=args.device)
                predictions = torch.tanh(network(observations).value)
                loss = (
                    batch_weights * (predictions - targets).square()
                ).sum() / batch_weights.sum().clamp_min(1.0e-12)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                optimizer.step()

            train_metrics = _evaluate(
                network,
                arrays,
                training_indices,
                weights,
                device=args.device,
                batch_size=args.batch_size,
            )
            validation_metrics = _evaluate(
                network,
                arrays,
                validation_indices,
                weights,
                device=args.device,
                batch_size=args.batch_size,
            )
            record = {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{
                    f"validation_{key}": value
                    for key, value in validation_metrics.items()
                },
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            if validation_metrics["mse"] < best_validation_mse - 1.0e-8:
                best_validation_mse = validation_metrics["mse"]
                best_epoch = epoch
                best_state = _cpu_state_dict(network)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    break

    network.load_state_dict(best_state)
    with torch.no_grad():
        final_validation = _evaluate(
            network,
            arrays,
            validation_indices,
            weights,
            device=args.device,
            batch_size=args.batch_size,
        )
    base_payload = torch.load(
        Path(args.base_checkpoint), map_location="cpu", weights_only=False
    )
    network_kwargs = dict(base_payload.get("network_kwargs", {}))
    torch.save(
        {
            "format": "rnad-v4-value-leaf-v1",
            "network_kwargs": network_kwargs,
            "network": best_state,
            "base_checkpoint": str(Path(args.base_checkpoint).resolve()),
            "training": {
                "dataset": str(Path(args.dataset).resolve()),
                "seed": args.seed,
                "eagerness_alpha": eagerness_alpha,
                "training_games": int(
                    len(np.unique(arrays["game_ids"][training_indices]))
                ),
                "validation_games": int(
                    len(np.unique(arrays["game_ids"][validation_indices]))
                ),
                "training_rows": len(training_indices),
                "validation_rows": len(validation_indices),
                "train_torso": bool(args.train_torso),
                "best_epoch": best_epoch,
                "best_validation_mse": best_validation_mse,
            },
        },
        output_dir / "best.pt",
    )
    summary = {
        "format": "rnad-v4-value-leaf-training",
        "base_checkpoint": str(Path(args.base_checkpoint).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "rows": len(arrays["observations"]),
        "games": int(len(np.unique(arrays["game_ids"]))),
        "training_rows": len(training_indices),
        "validation_rows": len(validation_indices),
        "best_epoch": best_epoch,
        "train_torso": bool(args.train_torso),
        "trainable_parameters": int(sum(parameter.numel() for parameter in trainable)),
        "baseline_validation": baseline_validation,
        "best_validation": final_validation,
        "eagerness_alpha": eagerness_alpha,
        "seed": args.seed,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
