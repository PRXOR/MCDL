"""Distill a sparse deployed R-NaD policy into its continuous policy heads."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.rnad_network import factorized_policy_components
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_distill import continuous_deployment_distillation_loss
from junqi.train.rnad_learner import RNADHyperparameters, RNADLearner
from junqi.train.rnad_teacher_ppo import _runtime_policy_straight_through
from junqi.train.value_leaf import (
    canonicalize_leaf_observations,
    game_balanced_value_weights,
    split_value_games,
)


def _sync_networks(learner: RNADLearner) -> None:
    for frozen in (
        learner.target_network,
        learner.reference_network,
        learner.previous_reference_network,
    ):
        frozen.load_state_dict(learner.network.state_dict())


def _canonicalize_masks(masks, players, cfg) -> np.ndarray:
    masks = np.asarray(masks, dtype=bool)
    players = np.asarray(players, dtype=np.int64)
    if masks.shape != (len(players), cfg.num_actions):
        raise ValueError("continuous distillation action-mask shape mismatch")
    canonical = masks.copy()
    for row in np.flatnonzero(players == 1):
        canonical[row] = encoding.canonicalize_mask(masks[row], cfg, 1)
    return canonical


def _batch_loss(
    network,
    reference,
    arrays,
    indices,
    *,
    cfg,
    device,
    threshold,
    bins,
    tail_mass_coefficient,
):
    observations = torch.as_tensor(arrays["observations"][indices], device=device)
    legal = torch.as_tensor(
        arrays["legal_masks"][indices], dtype=torch.bool, device=device
    )
    conditional = legal.reshape(-1, cfg.num_cells, cfg.num_cells)
    student_output = network(observations)
    _ss, _sd, student = factorized_policy_components(
        student_output, conditional
    )
    with torch.no_grad():
        reference_output = reference(observations)
        _rs, _rd, reference_raw = factorized_policy_components(
            reference_output, conditional
        )
        target = _runtime_policy_straight_through(
            reference_raw,
            conditional,
            arrays["players"][indices],
            cfg=cfg,
            mode="discrete",
            threshold=threshold,
            bins=bins,
        )
    return continuous_deployment_distillation_loss(
        student,
        target,
        torch.as_tensor(arrays["weights"][indices], device=device),
        tail_mass_coefficient=tail_mass_coefficient,
    )


@torch.no_grad()
def _evaluate(network, reference, arrays, indices, **kwargs) -> dict[str, float]:
    network.eval()
    totals: dict[str, float] = {}
    total_weight = 0.0
    batch_size = int(kwargs.pop("batch_size"))
    for start in range(0, len(indices), batch_size):
        rows = indices[start : start + batch_size]
        loss, metrics = _batch_loss(
            network, reference, arrays, rows, **kwargs
        )
        weight = float(arrays["weights"][rows].sum())
        total_weight += weight
        for key, value in {"loss": loss, **metrics}.items():
            totals[key] = totals.get(key, 0.0) + float(value) * weight
    return {key: value / total_weight for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous deployment distillation")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--tail-mass-coefficient", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--eagerness-alpha", type=float, default=None)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) <= 0:
        raise ValueError("training dimensions must be positive")
    if args.learning_rate <= 0.0 or args.tail_mass_coefficient < 0.0:
        raise ValueError("continuous distillation coefficients are invalid")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(
        args.eagerness_alpha
        if args.eagerness_alpha is not None
        else deployment.get("eagerness_alpha", 1.0)
    )
    with np.load(args.dataset, allow_pickle=False) as source:
        required = {"obs", "action_mask", "player", "game_id", "leaky"}
        missing = required.difference(source.files)
        if missing:
            raise ValueError(f"continuous distillation data is missing: {sorted(missing)}")
        if np.any(np.asarray(source["leaky"], dtype=bool)):
            raise ValueError("continuous distillation data is marked leaky")
        players = np.asarray(source["player"], dtype=np.int64)
        game_ids = np.asarray(source["game_id"], dtype=np.int64)
        observations = canonicalize_leaf_observations(
            source["obs"], players, cfg, eagerness_alpha=eagerness_alpha
        )
        legal_masks = _canonicalize_masks(source["action_mask"], players, cfg)
    arrays = {
        "observations": observations,
        "legal_masks": legal_masks,
        "players": players,
        "game_ids": game_ids,
        "weights": game_balanced_value_weights(game_ids),
    }
    training_indices, validation_indices = split_value_games(
        game_ids,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )

    checkpoint = torch.load(
        Path(args.init_checkpoint), map_location="cpu", weights_only=False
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
    learner.network.requires_grad_(False)
    policy_modules = (
        learner.network.source_head,
        learner.network.source_embedding,
        learner.network.destination_embedding,
        learner.network.destination_bias,
    )
    for module in policy_modules:
        module.requires_grad_(True)
    trainable = [p for p in learner.network.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=1.0e-5
    )
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "cfg": cfg,
        "device": args.device,
        "threshold": threshold,
        "bins": bins,
        "tail_mass_coefficient": args.tail_mass_coefficient,
    }
    baseline_validation = _evaluate(
        learner.network,
        reference,
        arrays,
        validation_indices,
        batch_size=args.batch_size,
        **common,
    )
    best_loss = baseline_validation["loss"]
    best_epoch = 0
    best_state = copy.deepcopy(learner.network.state_dict())
    stale = 0
    with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file:
        for epoch in range(args.epochs + 1):
            if epoch > 0:
                shuffled = training_indices.copy()
                rng.shuffle(shuffled)
                learner.network.train()
                for start in range(0, len(shuffled), args.batch_size):
                    rows = shuffled[start : start + args.batch_size]
                    loss, _metrics = _batch_loss(
                        learner.network, reference, arrays, rows, **common
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, args.gradient_clip)
                    optimizer.step()
            train_metrics = _evaluate(
                learner.network,
                reference,
                arrays,
                training_indices,
                batch_size=args.batch_size,
                **common,
            )
            validation_metrics = _evaluate(
                learner.network,
                reference,
                arrays,
                validation_indices,
                batch_size=args.batch_size,
                **common,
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
            if epoch == 0:
                continue
            if validation_metrics["loss"] < best_loss - 1.0e-8:
                best_loss = validation_metrics["loss"]
                best_epoch = epoch
                best_state = copy.deepcopy(learner.network.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    break

    learner.network.load_state_dict(best_state)
    _sync_networks(learner)
    learner.save(output_dir / "best.pt")
    summary = {
        "format": "rnad-v4-continuous-deployment-distill",
        "dataset": str(Path(args.dataset).resolve()),
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()),
        "rows": len(observations),
        "games": int(len(np.unique(game_ids))),
        "training_rows": len(training_indices),
        "validation_rows": len(validation_indices),
        "trainable_parameters": int(sum(p.numel() for p in trainable)),
        "best_epoch": best_epoch,
        "baseline_validation": baseline_validation,
        "best_validation_loss": best_loss,
        "threshold": threshold,
        "bins": bins,
        "tail_mass_coefficient": args.tail_mass_coefficient,
        "seed": args.seed,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
