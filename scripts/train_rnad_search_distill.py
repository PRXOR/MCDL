"""Distill belief-consistent search policies into the R-NaD v4 network."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.rnad_distill import (
    canonicalize_search_dataset,
    factorized_distillation_loss,
    merge_search_datasets,
)
from junqi.train.rnad_learner import RNADHyperparameters, RNADLearner


def _evaluate(network, arrays, indices, cfg, device, batch_size, value_coefficient):
    totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "top1_accuracy": 0.0}
    network.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            observation = torch.as_tensor(
                arrays["observations"][batch_indices], device=device
            )
            mask = torch.as_tensor(
                arrays["legal_masks"][batch_indices].reshape(
                    -1, cfg.num_cells, cfg.num_cells
                ),
                dtype=torch.bool,
                device=device,
            )
            targets = torch.as_tensor(
                arrays["policy_targets"][batch_indices], device=device
            )
            values = torch.as_tensor(
                arrays["value_targets"][batch_indices], device=device
            )
            weights = torch.as_tensor(
                arrays["sample_weights"][batch_indices], device=device
            )
            loss, stats = factorized_distillation_loss(
                network(observation),
                mask,
                targets,
                values,
                weights,
                value_coefficient=value_coefficient,
            )
            count = len(batch_indices)
            totals["loss"] += float(loss) * count
            for key in stats:
                totals[key] += float(stats[key]) * count
    return {key: value / len(indices) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD search-policy distillation")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", nargs="+", required=True)
    parser.add_argument(
        "--dataset-weights",
        type=float,
        nargs="+",
        default=None,
        help="Per-dataset replay weights; defaults to 1 for every dataset",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3.0e-5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--eagerness-alpha",
        type=float,
        default=None,
        help="Training transform for the stored raw no-combat progress plane",
    )
    parser.add_argument("--value-coefficient", type=float, default=0.25)
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--blocks-per-level", type=int, default=None)
    parser.add_argument("--policy-embedding", type=int, default=None)
    parser.add_argument(
        "--torso-type", choices=("pyramid", "transformer"), default=None
    )
    parser.add_argument("--transformer-layers", type=int, default=None)
    parser.add_argument("--transformer-heads", type=int, default=None)
    parser.add_argument("--transformer-ff-multiplier", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Save a deployable R-NaD checkpoint every N distillation epochs",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch size must be positive")
    if args.checkpoint_every < 0:
        raise ValueError("checkpoint every cannot be negative")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation fraction must be in (0, 1)")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    rnad_cfg = config_dict.get("rnad", {})
    deployment_cfg = config_dict.get("deployment", {})
    eagerness_alpha = float(
        args.eagerness_alpha
        if args.eagerness_alpha is not None
        else deployment_cfg.get("eagerness_alpha", 1.0)
    )
    channels = int(args.channels or rnad_cfg.get("channels", 128))
    blocks = int(args.blocks_per_level or rnad_cfg.get("blocks_per_level", 2))
    embedding = int(args.policy_embedding or rnad_cfg.get("policy_embedding", 64))
    torso_type = args.torso_type or rnad_cfg.get("torso_type")
    transformer_layers = int(
        args.transformer_layers or rnad_cfg.get("transformer_layers", 4)
    )
    transformer_heads = int(
        args.transformer_heads or rnad_cfg.get("transformer_heads", 8)
    )
    transformer_ff_multiplier = int(
        args.transformer_ff_multiplier
        or rnad_cfg.get("transformer_ff_multiplier", 4)
    )
    dataset_weights = (
        [1.0] * len(args.dataset)
        if args.dataset_weights is None
        else [float(weight) for weight in args.dataset_weights]
    )
    if len(dataset_weights) != len(args.dataset):
        raise ValueError("dataset weights must match the number of datasets")
    if any(weight <= 0.0 for weight in dataset_weights):
        raise ValueError("dataset weights must be positive")
    loaded = [dict(np.load(path, allow_pickle=False)) for path in args.dataset]
    for data, weight in zip(loaded, dataset_weights, strict=True):
        rows = len(data["action"])
        confidence = np.asarray(
            data.get("sample_weight", np.ones(rows, dtype=np.float32)),
            dtype=np.float32,
        )
        if confidence.shape != (rows,):
            raise ValueError("dataset sample_weight shape mismatch")
        data["sample_weight"] = confidence * weight
    merged = merge_search_datasets(loaded)
    arrays = canonicalize_search_dataset(
        merged,
        cfg,
        temperature=args.temperature,
        eagerness_alpha=eagerness_alpha,
    )
    game_ids = np.unique(arrays["game_ids"])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(game_ids)
    validation_games = set(
        game_ids[: max(1, int(round(len(game_ids) * args.validation_fraction)))].tolist()
    )
    validation_indices = np.asarray(
        [index for index, game in enumerate(arrays["game_ids"]) if game in validation_games],
        dtype=np.int64,
    )
    training_indices = np.asarray(
        [index for index, game in enumerate(arrays["game_ids"]) if game not in validation_games],
        dtype=np.int64,
    )
    if len(training_indices) == 0 or len(validation_indices) == 0:
        raise ValueError("dataset needs at least two games for a game-level split")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    learner = RNADLearner(
        cfg,
        channels=channels,
        blocks_per_level=blocks,
        policy_embedding=embedding,
        torso_type=torso_type,
        transformer_layers=transformer_layers,
        transformer_heads=transformer_heads,
        transformer_ff_multiplier=transformer_ff_multiplier,
        hyperparameters=RNADHyperparameters(
            learning_rate=float(rnad_cfg.get("learning_rate", 7.0e-6)),
            target_tau=float(rnad_cfg.get("target_tau", 1.0)),
            neurd_clip=float(rnad_cfg.get("neurd_clip", 200.0)),
        ),
        device=args.device,
    )
    network = learner.network
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=args.learning_rate, weight_decay=1.0e-5
    )
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    best_validation = float("inf")
    best_state = None
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(training_indices)
            network.train()
            for start in range(0, len(training_indices), args.batch_size):
                indices = training_indices[start : start + args.batch_size]
                observation = torch.as_tensor(
                    arrays["observations"][indices], device=args.device
                )
                mask = torch.as_tensor(
                    arrays["legal_masks"][indices].reshape(
                        -1, cfg.num_cells, cfg.num_cells
                    ),
                    dtype=torch.bool,
                    device=args.device,
                )
                targets = torch.as_tensor(
                    arrays["policy_targets"][indices], device=args.device
                )
                values = torch.as_tensor(
                    arrays["value_targets"][indices], device=args.device
                )
                weights = torch.as_tensor(
                    arrays["sample_weights"][indices], device=args.device
                )
                loss, _stats = factorized_distillation_loss(
                    network(observation),
                    mask,
                    targets,
                    values,
                    weights,
                    value_coefficient=args.value_coefficient,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0)
                optimizer.step()
            train_stats = _evaluate(
                network,
                arrays,
                training_indices,
                cfg,
                args.device,
                args.batch_size,
                args.value_coefficient,
            )
            validation_stats = _evaluate(
                network,
                arrays,
                validation_indices,
                cfg,
                args.device,
                args.batch_size,
                args.value_coefficient,
            )
            record = {
                "epoch": epoch,
                "training_rows": len(training_indices),
                "validation_rows": len(validation_indices),
                **{f"train_{key}": value for key, value in train_stats.items()},
                **{f"validation_{key}": value for key, value in validation_stats.items()},
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            if validation_stats["policy_loss"] < best_validation:
                best_validation = validation_stats["policy_loss"]
                best_state = copy.deepcopy(network.state_dict())
            if args.checkpoint_every and epoch % args.checkpoint_every == 0:
                for frozen in (
                    learner.target_network,
                    learner.reference_network,
                    learner.previous_reference_network,
                ):
                    frozen.load_state_dict(network.state_dict())
                learner.save(output_dir / f"epoch_{epoch:04d}.pt")

    assert best_state is not None
    network.load_state_dict(best_state)
    for frozen in (
        learner.target_network,
        learner.reference_network,
        learner.previous_reference_network,
    ):
        frozen.load_state_dict(best_state)
    learner.optimizer = torch.optim.Adam(
        learner.network.parameters(),
        lr=learner.hyperparameters.learning_rate,
        betas=(0.0, 0.999),
    )
    learner.save(output_dir / "best.pt")
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "format": "rnad-v4-search-distill",
                "config": str(Path(args.config).resolve()),
                "datasets": [str(Path(path).resolve()) for path in args.dataset],
                "dataset_weights": dataset_weights,
                "seed": args.seed,
                "rows": len(arrays["observations"]),
                "training_rows": len(training_indices),
                "validation_rows": len(validation_indices),
                "network": {
                    "channels": channels,
                    "blocks_per_level": blocks,
                    "policy_embedding": embedding,
                    "torso_type": torso_type or "pyramid",
                    "transformer_layers": transformer_layers,
                    "transformer_heads": transformer_heads,
                    "transformer_ff_multiplier": transformer_ff_multiplier,
                    "parameters": sum(
                        parameter.numel() for parameter in learner.network.parameters()
                    ),
                },
                "best_validation_policy_loss": best_validation,
                "eagerness_alpha": eagerness_alpha,
                "checkpoint_every": args.checkpoint_every,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
