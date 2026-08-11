"""Distill revealed-identity tactics into only the inserted belief-v5 stem."""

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

from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_distill import (
    canonicalize_search_dataset,
    factorized_distillation_loss,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint


ADDED_WEIGHT = "torso.stem.0.added.weight"


def _evaluate(network, arrays, indices, cfg, device, batch_size):
    totals = {"policy_loss": 0.0, "top1_accuracy": 0.0}
    total_weight = 0.0
    network.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            observations = torch.as_tensor(
                arrays["observations"][selected], device=device
            )
            masks = torch.as_tensor(
                arrays["legal_masks"][selected].reshape(
                    -1, cfg.num_cells, cfg.num_cells
                ),
                dtype=torch.bool,
                device=device,
            )
            targets = torch.as_tensor(
                arrays["policy_targets"][selected], device=device
            )
            values = torch.as_tensor(
                arrays["value_targets"][selected], device=device
            )
            weights = torch.as_tensor(
                arrays["sample_weights"][selected], device=device
            )
            _loss, stats = factorized_distillation_loss(
                network(observations),
                masks,
                targets,
                values,
                weights,
                value_coefficient=0.0,
            )
            batch_weight = float(weights.clamp_min(0.0).sum())
            totals["policy_loss"] += float(stats["policy_loss"]) * batch_weight
            totals["top1_accuracy"] += float(stats["top1_accuracy"]) * batch_weight
            total_weight += batch_weight
    if total_weight <= 0.0:
        raise ValueError("reveal adapter evaluation has no positive sample weight")
    return {name: value / total_weight for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD v5 reveal-channel adapter")
    parser.add_argument("--config", default="configs/junqi_full_belief_v5_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--eagerness-alpha", type=float, default=2.0)
    parser.add_argument("--min-validation-rows", type=int, default=100)
    parser.add_argument("--min-validation-games", type=int, default=20)
    parser.add_argument("--min-policy-loss-gain", type=float, default=0.01)
    parser.add_argument("--min-top1-gain", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) <= 0:
        raise ValueError("reveal-adapter training dimensions must be positive")
    if args.learning_rate <= 0.0 or args.weight_decay < 0.0:
        raise ValueError("reveal-adapter optimizer settings are invalid")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    if cfg.belief_version != 5:
        raise ValueError("reveal adapter requires belief version 5")
    with np.load(args.dataset, allow_pickle=False) as loaded:
        data = {name: loaded[name] for name in loaded.files}
    if str(np.asarray(data.get("required_revealed_opponent_piece", "")).item()) != "COMMANDER":
        raise ValueError("reveal adapter dataset is not COMMANDER-filtered")
    if bool(np.asarray(data.get("leaky", np.ones(1)), dtype=bool).any()):
        raise ValueError("reveal adapter refuses leaky labels")
    raw_observations = np.asarray(data["obs"], dtype=np.float32)
    planes = raw_observations.reshape(len(raw_observations), *encoding.obs_shape(cfg))
    commander_plane = 2 * encoding.NUM_PIECE_TYPES
    commander_mass = planes[:, commander_plane].sum(axis=(1, 2))
    if not np.allclose(commander_mass, 1.0, atol=1.0e-7):
        raise ValueError("reveal adapter dataset lacks exactly one revealed commander")
    arrays = canonicalize_search_dataset(
        data,
        cfg,
        temperature=args.temperature,
        eagerness_alpha=args.eagerness_alpha,
    )
    games = np.unique(arrays["game_ids"])
    if len(games) < 2:
        raise ValueError("reveal adapter needs multiple provenance games")
    balanced_weights = np.zeros_like(arrays["sample_weights"], dtype=np.float32)
    for game in games:
        selected = arrays["game_ids"] == game
        confidence = np.asarray(
            arrays["sample_weights"][selected], dtype=np.float64
        ).clip(min=0.0)
        if confidence.sum() <= 0.0:
            raise ValueError("reveal adapter game has no positive label confidence")
        balanced_weights[selected] = (confidence / confidence.sum()).astype(
            np.float32
        )
    arrays["sample_weights"] = balanced_weights
    rng = np.random.default_rng(args.seed)
    shuffled_games = rng.permutation(games)
    validation_game_count = max(
        1, int(round(len(games) * args.validation_fraction))
    )
    validation_game_count = min(validation_game_count, len(games) - 1)
    validation_games = shuffled_games[:validation_game_count]
    validation_indices = np.flatnonzero(
        np.isin(arrays["game_ids"], validation_games)
    )
    training_indices = np.flatnonzero(
        ~np.isin(arrays["game_ids"], validation_games)
    )

    base_path = Path(args.base_checkpoint).resolve()
    base_checkpoint = torch.load(base_path, map_location="cpu", weights_only=False)
    if base_checkpoint.get("format") != "rnad-v5-stage2":
        raise ValueError("reveal adapter base is not an R-NaD v5 checkpoint")
    network = load_rnad_network_checkpoint(base_path, cfg, device=args.device)
    if ADDED_WEIGHT not in network.state_dict():
        raise ValueError("reveal adapter base has no split inserted-channel stem")
    base_state = {
        name: value.detach().cpu().clone()
        for name, value in network.state_dict().items()
    }
    if bool((base_state[ADDED_WEIGHT] != 0.0).any()):
        raise ValueError("reveal adapter base inserted channel must start at zero")
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    added_parameter = dict(network.named_parameters())[ADDED_WEIGHT]
    added_parameter.requires_grad_(True)
    trainable_parameters = added_parameter.numel()
    optimizer = torch.optim.AdamW(
        [added_parameter],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    baseline = _evaluate(
        network,
        arrays,
        validation_indices,
        cfg,
        args.device,
        args.batch_size,
    )
    torch.manual_seed(args.seed)
    history = []
    best_loss = float("inf")
    best_added = None
    stale = 0
    for epoch in range(1, args.epochs + 1):
        network.train()
        shuffled_rows = rng.permutation(training_indices)
        for start in range(0, len(shuffled_rows), args.batch_size):
            selected = shuffled_rows[start : start + args.batch_size]
            observations = torch.as_tensor(
                arrays["observations"][selected], device=args.device
            )
            masks = torch.as_tensor(
                arrays["legal_masks"][selected].reshape(
                    -1, cfg.num_cells, cfg.num_cells
                ),
                dtype=torch.bool,
                device=args.device,
            )
            targets = torch.as_tensor(
                arrays["policy_targets"][selected], device=args.device
            )
            values = torch.as_tensor(
                arrays["value_targets"][selected], device=args.device
            )
            weights = torch.as_tensor(
                arrays["sample_weights"][selected], device=args.device
            )
            loss, _stats = factorized_distillation_loss(
                network(observations),
                masks,
                targets,
                values,
                weights,
                value_coefficient=0.0,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([added_parameter], 10.0)
            optimizer.step()
        validation = _evaluate(
            network,
            arrays,
            validation_indices,
            cfg,
            args.device,
            args.batch_size,
        )
        record = {"epoch": epoch, **validation}
        history.append(record)
        if validation["policy_loss"] < best_loss - 1.0e-7:
            best_loss = validation["policy_loss"]
            best_added = added_parameter.detach().cpu().clone()
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps(record, sort_keys=True), flush=True)
        if stale >= args.patience:
            break
    if best_added is None:
        raise RuntimeError("reveal adapter did not produce a checkpoint")
    with torch.no_grad():
        added_parameter.copy_(best_added.to(args.device))
    final_validation = _evaluate(
        network,
        arrays,
        validation_indices,
        cfg,
        args.device,
        args.batch_size,
    )
    final_state = {
        name: value.detach().cpu().clone()
        for name, value in network.state_dict().items()
    }
    changed_keys = [
        name
        for name in base_state
        if not torch.equal(base_state[name], final_state[name])
    ]
    policy_loss_gain = baseline["policy_loss"] - final_validation["policy_loss"]
    top1_gain = final_validation["top1_accuracy"] - baseline["top1_accuracy"]
    gate_checks = {
        "validation_rows": len(validation_indices) >= args.min_validation_rows,
        "validation_games": len(validation_games) >= args.min_validation_games,
        "policy_loss_gain": policy_loss_gain >= args.min_policy_loss_gain,
        "top1_gain": top1_gain >= args.min_top1_gain,
        "only_inserted_weight_changed": changed_keys == [ADDED_WEIGHT],
        "inserted_weight_nonzero": bool((final_state[ADDED_WEIGHT] != 0.0).any()),
    }
    status = "accepted" if all(gate_checks.values()) else "rejected"
    report = {
        "format": "rnad-v5-reveal-adapter-training-v1",
        "experiment": "H-V5-03",
        "status": status,
        "base_checkpoint": str(base_path),
        "dataset": str(Path(args.dataset).resolve()),
        "rows": len(arrays["observations"]),
        "games": len(games),
        "training_rows": len(training_indices),
        "validation_rows": len(validation_indices),
        "training_games": len(games) - len(validation_games),
        "validation_games": len(validation_games),
        "weighting": "equal_total_mass_per_source_game_v1",
        "epochs_completed": len(history),
        "best_epoch": int(np.argmin([row["policy_loss"] for row in history]) + 1),
        "baseline_validation": baseline,
        "final_validation": final_validation,
        "policy_loss_gain": policy_loss_gain,
        "top1_gain": top1_gain,
        "trainable_parameters": trainable_parameters,
        "changed_keys": changed_keys,
        "added_weight_l2": float(torch.linalg.vector_norm(final_state[ADDED_WEIGHT])),
        "gate_checks": gate_checks,
        "seed": args.seed,
    }
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    candidate = dict(base_checkpoint)
    for state_name in (
        "network",
        "target_network",
        "reference_network",
        "previous_reference_network",
    ):
        candidate[state_name] = copy.deepcopy(final_state)
    candidate.pop("optimizer", None)
    candidate.update(
        {
            "initialization_only": False,
            "training_resume_supported": False,
            "reference_alpha": 1.0,
            "distilled_from": str(Path(args.dataset).resolve()),
            "base_checkpoint": str(base_path),
            "adapter_contract": "revealed_commander_inserted_stem_only_v1",
            "adapter_metrics": report,
        }
    )
    checkpoint_name = "best.pt" if status == "accepted" else "rejected.pt"
    torch.save(candidate, output_dir / checkpoint_name)
    print(
        f"status={status} policy_loss_gain={policy_loss_gain:.6f} "
        f"top1_gain={top1_gain:.4f} changed_keys={changed_keys} "
        f"output={output_dir / checkpoint_name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
