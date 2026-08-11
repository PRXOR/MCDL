"""Train a conditional nonlinear adapter for publicly revealed enemy commanders."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.rnad_network import (
    RNaDPolicyValueNet,
    RNaDRevealedCommanderAdapter,
)
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_distill import (
    canonicalize_search_dataset,
    factorized_distillation_loss,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint


def _row_digests(observations: np.ndarray) -> set[bytes]:
    return {
        hashlib.blake2b(row.tobytes(), digest_size=16).digest()
        for row in np.ascontiguousarray(observations)
    }


def _load_dataset(path: Path, cfg, args) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as loaded:
        data = {name: loaded[name] for name in loaded.files}
    required_piece = str(
        np.asarray(data.get("required_revealed_opponent_piece", "")).item()
    )
    if required_piece != "COMMANDER":
        raise ValueError(f"{path} is not COMMANDER-filtered")
    if bool(np.asarray(data.get("leaky", np.ones(1)), dtype=bool).any()):
        raise ValueError(f"{path} contains leaky labels")
    raw_observations = np.asarray(data["obs"], dtype=np.float32)
    planes = raw_observations.reshape(len(raw_observations), *encoding.obs_shape(cfg))
    commander_channel = 2 * encoding.NUM_PIECE_TYPES
    commander_mass = planes[:, commander_channel].sum(axis=(1, 2))
    if not np.allclose(commander_mass, 1.0, atol=1.0e-7):
        raise ValueError(f"{path} has rows without exactly one revealed commander")
    arrays = canonicalize_search_dataset(
        data,
        cfg,
        temperature=args.temperature,
        eagerness_alpha=args.eagerness_alpha,
    )
    games = np.unique(arrays["game_ids"])
    if len(games) < 2:
        raise ValueError(f"{path} has fewer than two source games")
    balanced_weights = np.zeros_like(arrays["sample_weights"], dtype=np.float32)
    for game in games:
        selected = arrays["game_ids"] == game
        confidence = np.asarray(
            arrays["sample_weights"][selected], dtype=np.float64
        ).clip(min=0.0)
        if confidence.sum() <= 0.0:
            raise ValueError(f"{path} game {game} has no positive label confidence")
        balanced_weights[selected] = (confidence / confidence.sum()).astype(
            np.float32
        )
    arrays["sample_weights"] = balanced_weights
    audit = {
        "path": str(path.resolve()),
        "rows": int(len(raw_observations)),
        "games": int(len(games)),
        "players": {
            str(int(player)): int((np.asarray(data["player"]) == player).sum())
            for player in np.unique(data["player"])
        },
        "commander_mass_min": float(commander_mass.min()),
        "commander_mass_max": float(commander_mass.max()),
        "leaky_rows": int(np.asarray(data["leaky"], dtype=bool).sum()),
        "weighting": "equal_total_mass_per_source_game_v1",
    }
    return arrays, audit


def _evaluate(network, arrays, cfg, device, batch_size) -> dict[str, float]:
    totals = {"policy_loss": 0.0, "top1_accuracy": 0.0}
    total_weight = 0.0
    network.eval()
    with torch.no_grad():
        for start in range(0, len(arrays["observations"]), batch_size):
            selected = slice(start, start + batch_size)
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
            totals["top1_accuracy"] += (
                float(stats["top1_accuracy"]) * batch_weight
            )
            total_weight += batch_weight
    if total_weight <= 0.0:
        raise ValueError("adapter evaluation has no positive sample weight")
    return {name: value / total_weight for name, value in totals.items()}


def _invariance_audit(network, arrays, cfg, device, batch_size) -> dict[str, float]:
    count = min(batch_size, len(arrays["observations"]))
    target_observations = torch.as_tensor(
        arrays["observations"][:count], device=device
    )
    non_target_planes = target_observations.reshape(
        count, *encoding.obs_shape(cfg)
    ).clone()
    non_target_planes[:, network.commander_channel].zero_()
    non_target_observations = non_target_planes.reshape(count, -1)

    def differences(observations) -> dict[str, float]:
        with torch.no_grad():
            output, reference = network.outputs_with_reference(observations)
        return {
            "source_logits": float(
                (output.source_logits - reference.source_logits).abs().max()
            ),
            "destination_logits": float(
                (output.destination_logits - reference.destination_logits).abs().max()
            ),
            "value": float((output.value - reference.value).abs().max()),
            "destination_values": float(
                (output.destination_values - reference.destination_values).abs().max()
            ),
        }

    return {
        **{f"non_target_{name}_max_abs": value for name, value in differences(non_target_observations).items()},
        **{f"target_{name}_max_abs": value for name, value in differences(target_observations).items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="R-NaD v5 conditional revealed-commander feature adapter"
    )
    parser.add_argument("--config", default="configs/junqi_full_belief_v5_rnad.yaml")
    parser.add_argument("--training-dataset", required=True)
    parser.add_argument("--validation-dataset", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--eagerness-alpha", type=float, default=2.0)
    parser.add_argument("--min-validation-rows", type=int, default=100)
    parser.add_argument("--min-validation-games", type=int, default=20)
    parser.add_argument("--min-policy-loss-gain", type=float, default=0.02)
    parser.add_argument("--min-top1-gain", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(
        args.hidden_channels,
        args.blocks,
        args.epochs,
        args.patience,
        args.batch_size,
    ) <= 0:
        raise ValueError("adapter dimensions and training lengths must be positive")
    if args.learning_rate <= 0.0 or args.weight_decay < 0.0:
        raise ValueError("adapter optimizer settings are invalid")

    training_path = Path(args.training_dataset).resolve()
    validation_path = Path(args.validation_dataset).resolve()
    if training_path == validation_path:
        raise ValueError("training and validation datasets must be separate files")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    if cfg.belief_version != 5:
        raise ValueError("commander feature adapter requires belief version 5")
    training, training_audit = _load_dataset(training_path, cfg, args)
    validation, validation_audit = _load_dataset(validation_path, cfg, args)
    training_digests = _row_digests(training["observations"])
    validation_digests = _row_digests(validation["observations"])
    exact_overlap = len(training_digests & validation_digests)
    if exact_overlap:
        raise ValueError(
            f"training and validation contain {exact_overlap} identical observations"
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    base_path = Path(args.base_checkpoint).resolve()
    base_checkpoint = torch.load(base_path, map_location="cpu", weights_only=False)
    if base_checkpoint.get("format") != "rnad-v5-stage2":
        raise ValueError("commander feature adapter base is not R-NaD v5")
    base = load_rnad_network_checkpoint(base_path, cfg, device=args.device)
    if not isinstance(base, RNaDPolicyValueNet):
        raise ValueError("commander feature adapter requires a plain R-NaD base")
    base_state = {
        name: value.detach().cpu().clone()
        for name, value in base.state_dict().items()
    }
    network = RNaDRevealedCommanderAdapter(
        base,
        hidden_channels=args.hidden_channels,
        blocks=args.blocks,
    ).to(args.device)
    trainable_names = [
        name for name, parameter in network.named_parameters() if parameter.requires_grad
    ]
    if not trainable_names or any(
        not name.startswith("residual.") for name in trainable_names
    ):
        raise RuntimeError(f"unexpected trainable parameters: {trainable_names}")
    trainable_parameters = sum(
        parameter.numel()
        for parameter in network.parameters()
        if parameter.requires_grad
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in network.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    baseline = _evaluate(
        network, validation, cfg, args.device, args.batch_size
    )

    rng = np.random.default_rng(args.seed)
    history = []
    best_loss = float("inf")
    best_state = None
    stale = 0
    for epoch in range(1, args.epochs + 1):
        network.train()
        network.base_network.eval()
        order = rng.permutation(len(training["observations"]))
        for start in range(0, len(order), args.batch_size):
            selected = order[start : start + args.batch_size]
            observations = torch.as_tensor(
                training["observations"][selected], device=args.device
            )
            masks = torch.as_tensor(
                training["legal_masks"][selected].reshape(
                    -1, cfg.num_cells, cfg.num_cells
                ),
                dtype=torch.bool,
                device=args.device,
            )
            targets = torch.as_tensor(
                training["policy_targets"][selected], device=args.device
            )
            values = torch.as_tensor(
                training["value_targets"][selected], device=args.device
            )
            weights = torch.as_tensor(
                training["sample_weights"][selected], device=args.device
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
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in network.parameters() if parameter.requires_grad],
                10.0,
            )
            optimizer.step()
        validation_metrics = _evaluate(
            network, validation, cfg, args.device, args.batch_size
        )
        record = {"epoch": epoch, **validation_metrics}
        history.append(record)
        if validation_metrics["policy_loss"] < best_loss - 1.0e-7:
            best_loss = validation_metrics["policy_loss"]
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in network.adapter_state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps(record, sort_keys=True), flush=True)
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("commander feature adapter produced no checkpoint")
    network.load_adapter_state_dict(best_state)
    final_validation = _evaluate(
        network, validation, cfg, args.device, args.batch_size
    )
    invariance = _invariance_audit(
        network, validation, cfg, args.device, args.batch_size
    )
    final_base_state = {
        name: value.detach().cpu()
        for name, value in network.base_network.state_dict().items()
    }
    changed_base_keys = [
        name
        for name in base_state
        if not torch.equal(base_state[name], final_base_state[name])
    ]
    adapter_nonzero = any(
        bool((value != 0.0).any()) for value in best_state.values()
    )
    policy_loss_gain = baseline["policy_loss"] - final_validation["policy_loss"]
    top1_gain = final_validation["top1_accuracy"] - baseline["top1_accuracy"]
    non_target_keys = [
        name for name in invariance if name.startswith("non_target_")
    ]
    gate_checks = {
        "validation_rows": validation_audit["rows"] >= args.min_validation_rows,
        "validation_games": validation_audit["games"] >= args.min_validation_games,
        "policy_loss_gain": policy_loss_gain >= args.min_policy_loss_gain,
        "top1_gain": top1_gain >= args.min_top1_gain,
        "adapter_nonzero": adapter_nonzero,
        "only_adapter_trainable": all(
            name.startswith("residual.") for name in trainable_names
        ),
        "base_unchanged": not changed_base_keys,
        "non_target_exact_invariance": all(
            invariance[name] == 0.0 for name in non_target_keys
        ),
        "target_policy_changed": (
            invariance["target_source_logits_max_abs"] > 0.0
            or invariance["target_destination_logits_max_abs"] > 0.0
        ),
        "no_cross_dataset_observation_overlap": exact_overlap == 0,
    }
    status = "accepted" if all(gate_checks.values()) else "rejected"
    report = {
        "format": "rnad-v5-commander-feature-adapter-training-v1",
        "experiment": "H-V5-04",
        "status": status,
        "base_checkpoint": str(base_path),
        "training_dataset": training_audit,
        "validation_dataset": validation_audit,
        "exact_cross_dataset_observation_overlap": exact_overlap,
        "baseline_validation": baseline,
        "final_validation": final_validation,
        "policy_loss_gain": policy_loss_gain,
        "top1_gain": top1_gain,
        "epochs_completed": len(history),
        "best_epoch": int(np.argmin([row["policy_loss"] for row in history]) + 1),
        "trainable_parameters": trainable_parameters,
        "trainable_names": trainable_names,
        "changed_base_keys": changed_base_keys,
        "invariance_audit": invariance,
        "gate_checks": gate_checks,
        "adapter_kwargs": network.adapter_kwargs,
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
    checkpoint = {
        "format": "rnad-v5-revealed-commander-adapter-v1",
        "belief_version": 5,
        "base_checkpoint": str(base_path),
        "adapter_kwargs": network.adapter_kwargs,
        "adapter": best_state,
        "metrics": report,
    }
    checkpoint_name = "best.pt" if status == "accepted" else "rejected.pt"
    torch.save(checkpoint, output_dir / checkpoint_name)
    print(
        f"status={status} policy_loss_gain={policy_loss_gain:.6f} "
        f"top1_gain={top1_gain:.4f} output={output_dir / checkpoint_name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
