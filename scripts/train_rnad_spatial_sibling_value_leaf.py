"""Train a spatial residual value leaf on terminal self-play siblings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, ".")

from junqi.agents.rnad_network import RNaDPolicyValueNet
from junqi.agents.spatial_value_leaf import SpatialResidualValueLeaf
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sibling_value import (
    audit_terminal_selfplay_sibling_dataset,
    build_sibling_pairs,
    canonicalize_sibling_value_dataset,
    sibling_pair_metrics,
)
from junqi.train.value_leaf import split_value_games


def _cpu_state_dict(module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


@torch.no_grad()
def _predict(model, arrays, *, device: str, batch_size: int) -> np.ndarray:
    model.eval()
    predictions = []
    for start in range(0, len(arrays["observations"]), batch_size):
        stop = min(start + batch_size, len(arrays["observations"]))
        observations = torch.as_tensor(
            arrays["observations"][start:stop], device=device
        )
        signs = torch.as_tensor(arrays["root_signs"][start:stop], device=device)
        predictions.append((torch.tanh(model(observations)) * signs).cpu().numpy())
    return np.concatenate(predictions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spatial sibling value ranking")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--mlp-hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--scalar-coefficient", type=float, default=0.1)
    parser.add_argument("--minimum-difference", type=float, default=1.0e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--min-validation-pair-accuracy", type=float, default=0.55)
    parser.add_argument(
        "--min-validation-pair-accuracy-gain", type=float, default=0.02
    )
    parser.add_argument("--min-validation-pair-loss-gain", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=2960)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(
        args.hidden_channels,
        args.mlp_hidden,
        args.epochs,
        args.patience,
        args.batch_size,
    ) <= 0:
        raise ValueError("spatial value training dimensions must be positive")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("dropout must be in [0, 1)")
    if args.learning_rate <= 0.0 or args.weight_decay < 0.0:
        raise ValueError("optimizer settings are invalid")
    if args.temperature <= 0.0 or args.scalar_coefficient < 0.0:
        raise ValueError("ranking loss settings are invalid")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    eagerness_alpha = float(
        config_dict.get("deployment", {}).get("eagerness_alpha", 2.0)
    )
    with np.load(args.dataset, allow_pickle=False) as source:
        source_data = {name: source[name] for name in source.files}
    target_schema = str(np.asarray(source_data["target_schema"]).item())
    if target_schema != "terminal_selfplay_policy_evaluation_v2":
        raise ValueError("spatial leaf requires audited terminal self-play v2 data")
    dataset_audit = audit_terminal_selfplay_sibling_dataset(
        source_data, cfg, eagerness_alpha=eagerness_alpha
    )
    dataset_provenance = {
        "continuation_checkpoint": str(
            np.asarray(source_data["continuation_checkpoint"]).item()
        ),
        "continuation_policy_mode": str(
            np.asarray(source_data["continuation_policy_mode"]).item()
        ),
        "proposal_source": str(np.asarray(source_data["proposal_source"]).item()),
        "generation_seed": int(np.asarray(source_data["seed"]).item()),
    }
    arrays = canonicalize_sibling_value_dataset(
        source_data, cfg, eagerness_alpha=eagerness_alpha
    )
    pairs = build_sibling_pairs(
        arrays["group_ids"],
        arrays["target_utilities"],
        minimum_difference=args.minimum_difference,
    )
    training_rows, validation_rows = split_value_games(
        arrays["game_ids"],
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    training_games = np.unique(arrays["game_ids"][training_rows])
    validation_games = np.unique(arrays["game_ids"][validation_rows])
    pair_games = arrays["game_ids"][pairs["preferred"]]
    training_pairs = np.flatnonzero(np.isin(pair_games, training_games))
    validation_pairs = np.flatnonzero(np.isin(pair_games, validation_games))
    if len(training_pairs) == 0 or len(validation_pairs) == 0:
        raise ValueError("sibling split has no decisive pairs in one partition")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    base_network = load_rnad_network_checkpoint(
        args.base_checkpoint, cfg, device=args.device
    )
    if not isinstance(base_network, RNaDPolicyValueNet):
        raise ValueError("spatial value training requires a plain R-NaD checkpoint")
    model = SpatialResidualValueLeaf(
        base_network,
        hidden_channels=args.hidden_channels,
        mlp_hidden=args.mlp_hidden,
        dropout=args.dropout,
    ).to(args.device)
    trainable = list(model.spatial_head.parameters())
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    baseline_predictions = _predict(
        model, arrays, device=args.device, batch_size=args.batch_size
    )
    baseline_validation = sibling_pair_metrics(
        baseline_predictions,
        pairs,
        validation_pairs,
        temperature=args.temperature,
    )
    best_loss = baseline_validation["pair_loss"]
    best_epoch = 0
    best_state = _cpu_state_dict(model.spatial_head)
    stale_epochs = 0
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for epoch in range(args.epochs + 1):
            if epoch > 0:
                shuffled = training_pairs.copy()
                rng.shuffle(shuffled)
                model.train()
                for start in range(0, len(shuffled), args.batch_size):
                    selected_pairs = shuffled[start : start + args.batch_size]
                    preferred = pairs["preferred"][selected_pairs]
                    rejected = pairs["rejected"][selected_pairs]
                    rows = np.concatenate([preferred, rejected])
                    observations = torch.as_tensor(
                        arrays["observations"][rows], device=args.device
                    )
                    signs = torch.as_tensor(
                        arrays["root_signs"][rows], device=args.device
                    )
                    utilities = torch.as_tensor(
                        arrays["target_utilities"][rows], device=args.device
                    )
                    values = torch.tanh(model(observations)) * signs
                    count = len(preferred)
                    margins = values[:count] - values[count:]
                    pair_weights = torch.as_tensor(
                        pairs["weights"][selected_pairs], device=args.device
                    )
                    normalizer = pair_weights.sum().clamp_min(1.0e-12)
                    ranking = (
                        pair_weights * F.softplus(-margins / args.temperature)
                    ).sum() / normalizer
                    scalar = (
                        pair_weights
                        * 0.5
                        * (
                            (values[:count] - utilities[:count]).square()
                            + (values[count:] - utilities[count:]).square()
                        )
                    ).sum() / normalizer
                    loss = ranking + args.scalar_coefficient * scalar
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                    optimizer.step()

            predictions = _predict(
                model, arrays, device=args.device, batch_size=args.batch_size
            )
            training_metrics = sibling_pair_metrics(
                predictions, pairs, training_pairs, temperature=args.temperature
            )
            validation_metrics = sibling_pair_metrics(
                predictions, pairs, validation_pairs, temperature=args.temperature
            )
            record = {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in training_metrics.items()},
                **{
                    f"validation_{key}": value
                    for key, value in validation_metrics.items()
                },
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            if epoch == 0:
                continue
            if validation_metrics["pair_loss"] < best_loss - 1.0e-8:
                best_loss = validation_metrics["pair_loss"]
                best_epoch = epoch
                best_state = _cpu_state_dict(model.spatial_head)
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    break

    model.spatial_head.load_state_dict(best_state)
    best_predictions = _predict(
        model, arrays, device=args.device, batch_size=args.batch_size
    )
    best_validation = sibling_pair_metrics(
        best_predictions, pairs, validation_pairs, temperature=args.temperature
    )
    pair_accuracy_gain = (
        best_validation["pair_accuracy"] - baseline_validation["pair_accuracy"]
    )
    pair_loss_gain = baseline_validation["pair_loss"] - best_validation["pair_loss"]
    development_accepted = bool(
        best_validation["pair_accuracy"] >= args.min_validation_pair_accuracy
        and pair_accuracy_gain >= args.min_validation_pair_accuracy_gain
        and pair_loss_gain >= args.min_validation_pair_loss_gain
    )
    checkpoint_name = "best.pt" if development_accepted else "rejected.pt"
    checkpoint_path = output_dir / checkpoint_name
    checkpoint_payload = {
        "format": "rnad-v4-spatial-value-leaf-v1",
        "status": (
            "development_accepted" if development_accepted else "rejected_development"
        ),
        "base_checkpoint": str(Path(args.base_checkpoint).resolve()),
        "architecture": {
            "hidden_channels": args.hidden_channels,
            "mlp_hidden": args.mlp_hidden,
            "dropout": args.dropout,
        },
        "spatial_head": best_state,
        "training": {
            "kind": "terminal-selfplay-spatial-sibling-ranking",
            "target_schema": target_schema,
            "dataset_provenance": dataset_provenance,
            "dataset": str(Path(args.dataset).resolve()),
            "best_epoch": best_epoch,
            "best_validation_pair_loss": best_loss,
            "temperature": args.temperature,
            "scalar_coefficient": args.scalar_coefficient,
            "seed": args.seed,
        },
    }
    torch.save(checkpoint_payload, checkpoint_path)
    summary = {
        "format": "rnad-v4-spatial-sibling-value-training",
        "target_schema": target_schema,
        "dataset_audit": dataset_audit,
        "dataset_provenance": dataset_provenance,
        "dataset": str(Path(args.dataset).resolve()),
        "base_checkpoint": str(Path(args.base_checkpoint).resolve()),
        "architecture": checkpoint_payload["architecture"],
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "rows": len(arrays["observations"]),
        "groups": int(len(np.unique(arrays["group_ids"]))),
        "pairs": len(pairs["preferred"]),
        "training_games": len(training_games),
        "validation_games": len(validation_games),
        "training_pairs": len(training_pairs),
        "validation_pairs": len(validation_pairs),
        "best_epoch": best_epoch,
        "baseline_validation": baseline_validation,
        "best_validation": best_validation,
        "pair_accuracy_gain": pair_accuracy_gain,
        "pair_loss_gain": pair_loss_gain,
        "development_accepted": development_accepted,
        "checkpoint": str(checkpoint_path.resolve()),
        "gates": {
            "min_validation_pair_accuracy": args.min_validation_pair_accuracy,
            "min_validation_pair_accuracy_gain": args.min_validation_pair_accuracy_gain,
            "min_validation_pair_loss_gain": args.min_validation_pair_loss_gain,
        },
        "seed": args.seed,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

