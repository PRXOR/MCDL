"""Distill OOF-gate-approved search interventions into a standalone R-NaD policy."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.game.config import game_config_from_dict
from junqi.train.rnad_distill import (
    canonicalize_gate_distillation_dataset,
    gate_distillation_loss,
)
from junqi.train.rnad_learner import RNADHyperparameters, RNADLearner


def _sync_networks(learner: RNADLearner) -> None:
    for frozen in (
        learner.target_network,
        learner.reference_network,
        learner.previous_reference_network,
    ):
        frozen.load_state_dict(learner.network.state_dict())


def _evaluate(
    network,
    reference,
    arrays,
    indices,
    *,
    cfg,
    device,
    batch_size,
    beta,
    anchor_kl_coefficient,
) -> dict[str, float]:
    totals: dict[str, float] = {}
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
            values = gate_distillation_loss(
                network(observation),
                reference(observation),
                mask,
                torch.as_tensor(
                    arrays["teacher_actions"][batch_indices],
                    dtype=torch.long,
                    device=device,
                ),
                torch.as_tensor(
                    arrays["student_actions"][batch_indices],
                    dtype=torch.long,
                    device=device,
                ),
                torch.as_tensor(
                    arrays["gate_overrides"][batch_indices],
                    dtype=torch.bool,
                    device=device,
                ),
                torch.as_tensor(
                    arrays["sample_weights"][batch_indices], device=device
                ),
                beta=beta,
                anchor_kl_coefficient=anchor_kl_coefficient,
            )
            loss, stats = values
            count = len(batch_indices)
            for key, value in {"loss": loss, **stats}.items():
                totals[key] = totals.get(key, 0.0) + float(value) * count
    return {key: value / len(indices) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone gate intervention distillation")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", nargs="+", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5.0e-8)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--anchor-kl-coefficient", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=871)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0.0:
        raise ValueError("epochs, batch size, and learning rate must be positive")
    if args.beta <= 0.0 or args.anchor_kl_coefficient < 0.0:
        raise ValueError("invalid distillation coefficients")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation fraction must be in (0, 1)")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    checkpoint = torch.load(
        args.init_checkpoint, map_location="cpu", weights_only=False
    )
    network_kwargs = dict(checkpoint["network_kwargs"])
    rnad_cfg = config_dict.get("rnad", {})
    learner = RNADLearner(
        cfg,
        **network_kwargs,
        hyperparameters=RNADHyperparameters(
            learning_rate=float(rnad_cfg.get("learning_rate", 7.0e-6)),
            target_tau=float(rnad_cfg.get("target_tau", 1.0)),
            neurd_clip=float(rnad_cfg.get("neurd_clip", 200.0)),
        ),
        device=args.device,
    )
    learner.network.load_state_dict(checkpoint["network"])
    _sync_networks(learner)
    reference = copy.deepcopy(learner.network).eval().requires_grad_(False)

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
    }
    loaded = [dict(np.load(path, allow_pickle=False)) for path in args.dataset]
    next_game_id = 0
    for path, data in zip(args.dataset, loaded, strict=True):
        missing = required.difference(data)
        if missing:
            raise ValueError(f"{path} missing arrays: {sorted(missing)}")
        rows = len(data["obs"])
        if rows == 0 or np.asarray(data["leaky"], dtype=bool).any():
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
    arrays = canonicalize_gate_distillation_dataset(merged, cfg)
    if len(arrays["observations"]) < 2 or arrays["gate_overrides"].sum() < 2:
        raise ValueError("gate dataset needs at least two rows and two overrides")

    rng = np.random.default_rng(args.seed)
    game_ids = np.unique(arrays["game_ids"])
    rng.shuffle(game_ids)
    validation_count = max(
        1, int(round(len(game_ids) * args.validation_fraction))
    )
    validation_games = set(game_ids[:validation_count].tolist())
    validation_indices = np.asarray(
        [
            index
            for index, game in enumerate(arrays["game_ids"])
            if game in validation_games
        ],
        dtype=np.int64,
    )
    training_indices = np.asarray(
        [
            index
            for index, game in enumerate(arrays["game_ids"])
            if game not in validation_games
        ],
        dtype=np.int64,
    )
    if not len(training_indices) or not len(validation_indices):
        raise ValueError("gate dataset needs at least two games")
    if not arrays["gate_overrides"][training_indices].any():
        raise ValueError("training split contains no gate overrides")
    if not arrays["gate_overrides"][validation_indices].any():
        raise ValueError("validation split contains no gate overrides")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW(
        learner.network.parameters(), lr=args.learning_rate, weight_decay=1.0e-5
    )
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "format": "rnad-v4-gate-distill-v1",
        "config": str(Path(args.config).resolve()),
        "datasets": [str(Path(path).resolve()) for path in args.dataset],
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()),
        "network": network_kwargs,
        "rows": len(arrays["observations"]),
        "override_rows": int(arrays["gate_overrides"].sum()),
        "training_rows": len(training_indices),
        "validation_rows": len(validation_indices),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "anchor_kl_coefficient": args.anchor_kl_coefficient,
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
            learner.network.train()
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
                with torch.no_grad():
                    reference_output = reference(observation)
                loss, _stats = gate_distillation_loss(
                    learner.network(observation),
                    reference_output,
                    mask,
                    torch.as_tensor(
                        arrays["teacher_actions"][indices],
                        dtype=torch.long,
                        device=args.device,
                    ),
                    torch.as_tensor(
                        arrays["student_actions"][indices],
                        dtype=torch.long,
                        device=args.device,
                    ),
                    torch.as_tensor(
                        arrays["gate_overrides"][indices],
                        dtype=torch.bool,
                        device=args.device,
                    ),
                    torch.as_tensor(
                        arrays["sample_weights"][indices], device=args.device
                    ),
                    beta=args.beta,
                    anchor_kl_coefficient=args.anchor_kl_coefficient,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    learner.network.parameters(), args.gradient_clip
                )
                optimizer.step()
            train_stats = _evaluate(
                learner.network,
                reference,
                arrays,
                training_indices,
                cfg=cfg,
                device=args.device,
                batch_size=args.batch_size,
                beta=args.beta,
                anchor_kl_coefficient=args.anchor_kl_coefficient,
            )
            validation_stats = _evaluate(
                learner.network,
                reference,
                arrays,
                validation_indices,
                cfg=cfg,
                device=args.device,
                batch_size=args.batch_size,
                beta=args.beta,
                anchor_kl_coefficient=args.anchor_kl_coefficient,
            )
            record = {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_stats.items()},
                **{
                    f"validation_{key}": value
                    for key, value in validation_stats.items()
                },
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            _sync_networks(learner)
            learner.save(output_dir / f"epoch_{epoch:04d}.pt")
            if validation_stats["loss"] < best_validation:
                best_validation = validation_stats["loss"]
                best_state = copy.deepcopy(learner.network.state_dict())

    assert best_state is not None
    learner.network.load_state_dict(best_state)
    _sync_networks(learner)
    learner.save(output_dir / "best.pt")


if __name__ == "__main__":
    main()
