"""Train a standalone nonlinear residual adapter from gate behavior targets."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.rnad_network import RNaDPolicyValueNet, RNaDResidualPolicyAdapter
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_distill import (
    canonicalize_gate_behavior_dataset,
    gate_behavior_distillation_loss,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint


def _batch_loss(network, arrays, indices, *, cfg, device, anchor_kl):
    observation = torch.as_tensor(arrays["observations"][indices], device=device)
    mask = torch.as_tensor(
        arrays["legal_masks"][indices].reshape(
            -1, cfg.num_cells, cfg.num_cells
        ),
        dtype=torch.bool,
        device=device,
    )
    output, reference_output = network.outputs_with_reference(observation)
    return gate_behavior_distillation_loss(
        output,
        reference_output,
        mask,
        torch.as_tensor(
            arrays["behavior_actions"][indices], dtype=torch.long, device=device
        ),
        torch.as_tensor(
            arrays["behavior_probabilities"][indices], device=device
        ),
        torch.as_tensor(arrays["state_weights"][indices], device=device),
        anchor_kl_coefficient=anchor_kl,
    )


def _evaluate(network, arrays, indices, *, cfg, device, batch_size, anchor_kl):
    totals: dict[str, float] = {}
    total_weight = 0.0
    network.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            loss, stats = _batch_loss(
                network,
                arrays,
                batch_indices,
                cfg=cfg,
                device=device,
                anchor_kl=anchor_kl,
            )
            batch_weight = float(arrays["state_weights"][batch_indices].sum())
            total_weight += batch_weight
            for key, value in {"loss": loss, **stats}.items():
                totals[key] = totals.get(key, 0.0) + float(value) * batch_weight
    return {key: value / total_weight for key, value in totals.items()}


def _save_adapter(path, network, base_checkpoint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "rnad-v4-residual-policy-adapter-v1",
            "base_checkpoint": str(Path(base_checkpoint).resolve()),
            "adapter_kwargs": network.adapter_kwargs,
            "adapter": network.adapter_state_dict(),
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Nonlinear R-NaD policy adapter")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", nargs="+", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--anchor-kl-coefficient", type=float, default=1.0)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=890)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0.0:
        raise ValueError("epochs, batch size, and learning rate must be positive")
    if args.anchor_kl_coefficient < 0.0:
        raise ValueError("anchor KL coefficient must be non-negative")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation fraction must be in (0, 1)")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    base = load_rnad_network_checkpoint(
        args.base_checkpoint, cfg, device=args.device
    )
    if not isinstance(base, RNaDPolicyValueNet):
        raise ValueError("policy adapter requires a plain R-NaD backbone")
    network = RNaDResidualPolicyAdapter(
        base, hidden_channels=args.hidden_channels, blocks=args.blocks
    ).to(args.device)

    required = {
        "obs",
        "action_mask",
        "player",
        "teacher_action",
        "student_action",
        "gate_override",
        "sample_weight",
        "game_id",
        "leaky",
        "behavior_top_actions",
        "behavior_top_probabilities",
        "sampling_probability",
    }
    loaded = [dict(np.load(path, allow_pickle=False)) for path in args.dataset]
    next_game_id = 0
    for path, data in zip(args.dataset, loaded, strict=True):
        missing = required.difference(data)
        if missing:
            raise ValueError(f"{path} missing arrays: {sorted(missing)}")
        if not len(data["obs"]) or np.asarray(data["leaky"], dtype=bool).any():
            raise ValueError(f"{path} is empty or marked leaky")
        unique_games, local_ids = np.unique(
            np.asarray(data["game_id"]), return_inverse=True
        )
        data["game_id"] = local_ids.astype(np.int64) + next_game_id
        next_game_id += len(unique_games)
    merged = {
        key: np.concatenate([np.asarray(data[key]) for data in loaded], axis=0)
        for key in required.difference({"leaky"})
    }
    arrays = canonicalize_gate_behavior_dataset(merged, cfg)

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
        raise ValueError("adapter dataset needs at least two games")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW(
        network.residual.parameters(), lr=args.learning_rate, weight_decay=1.0e-5
    )
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "format": "rnad-v4-residual-policy-adapter-run-v1",
        "datasets": [str(Path(path).resolve()) for path in args.dataset],
        "base_checkpoint": str(Path(args.base_checkpoint).resolve()),
        "rows": len(arrays["observations"]),
        "training_rows": len(training_indices),
        "validation_rows": len(validation_indices),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "anchor_kl_coefficient": args.anchor_kl_coefficient,
        "adapter_kwargs": network.adapter_kwargs,
        "trainable_parameters": sum(p.numel() for p in network.residual.parameters()),
        "seed": args.seed,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True), encoding="utf-8"
    )

    best_validation = float("inf")
    best_state = None
    with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(training_indices)
            network.train()
            for start in range(0, len(training_indices), args.batch_size):
                indices = training_indices[start : start + args.batch_size]
                loss, _stats = _batch_loss(
                    network,
                    arrays,
                    indices,
                    cfg=cfg,
                    device=args.device,
                    anchor_kl=args.anchor_kl_coefficient,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    network.residual.parameters(), args.gradient_clip
                )
                optimizer.step()
            train_stats = _evaluate(
                network,
                arrays,
                training_indices,
                cfg=cfg,
                device=args.device,
                batch_size=args.batch_size,
                anchor_kl=args.anchor_kl_coefficient,
            )
            validation_stats = _evaluate(
                network,
                arrays,
                validation_indices,
                cfg=cfg,
                device=args.device,
                batch_size=args.batch_size,
                anchor_kl=args.anchor_kl_coefficient,
            )
            record = {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_stats.items()},
                **{f"validation_{key}": value for key, value in validation_stats.items()},
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            _save_adapter(
                output_dir / f"epoch_{epoch:04d}.pt", network, args.base_checkpoint
            )
            if validation_stats["loss"] < best_validation:
                best_validation = validation_stats["loss"]
                best_state = copy.deepcopy(network.adapter_state_dict())
    assert best_state is not None
    network.load_adapter_state_dict(best_state)
    _save_adapter(output_dir / "best.pt", network, args.base_checkpoint)


if __name__ == "__main__":
    main()
