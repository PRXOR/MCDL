"""Train a conservative hard-label adapter on revealed-commander states."""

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

from junqi.agents.rnad_network import (
    RNaDPolicyValueNet,
    RNaDRevealedCommanderAdapter,
    factorized_policy_components,
)
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from scripts.train_rnad_v5_commander_feature_adapter import (
    _invariance_audit,
    _load_dataset,
    _row_digests,
)


def _merge(arrays: list[dict]) -> dict:
    keys = arrays[0].keys()
    if any(item.keys() != keys for item in arrays[1:]):
        raise ValueError("commander datasets have incompatible canonical fields")
    return {name: np.concatenate([item[name] for item in arrays]) for name in keys}


def _hard_loss(output, reference, masks, targets, weights, kl_coefficient):
    conditional = masks.to(dtype=torch.bool)
    source_mask = conditional.any(dim=-1)
    target_action = targets.argmax(dim=-1)
    cells = conditional.shape[-1]
    target_source = torch.div(target_action, cells, rounding_mode="floor")
    target_destination = target_action.remainder(cells)
    source_logits = output.source_logits.masked_fill(
        ~source_mask, torch.finfo(output.source_logits.dtype).min
    )
    destination_rows = output.destination_logits[
        torch.arange(len(target_action), device=target_action.device), target_source
    ]
    destination_masks = conditional[
        torch.arange(len(target_action), device=target_action.device), target_source
    ]
    destination_rows = destination_rows.masked_fill(
        ~destination_masks, torch.finfo(destination_rows.dtype).min
    )
    hard_nll = F.cross_entropy(
        source_logits, target_source, reduction="none"
    ) + F.cross_entropy(destination_rows, target_destination, reduction="none")
    _os, _od, policy = factorized_policy_components(output, conditional)
    with torch.no_grad():
        _rs, _rd, base_policy = factorized_policy_components(reference, conditional)
    joint_kl = (
        base_policy
        * (
            base_policy.clamp_min(1.0e-12).log()
            - policy.clamp_min(1.0e-12).log()
        )
    ).sum(dim=-1)
    denominator = weights.clamp_min(0.0).sum().clamp_min(1.0e-12)
    hard_nll_mean = (hard_nll * weights).sum() / denominator
    kl_mean = (joint_kl * weights).sum() / denominator
    loss = hard_nll_mean + kl_coefficient * kl_mean
    return loss, hard_nll_mean, kl_mean, policy, base_policy, target_action


def _evaluate(network, arrays, cfg, device, batch_size, kl_coefficient):
    totals = {
        "hard_nll": 0.0,
        "joint_kl": 0.0,
        "top1_accuracy": 0.0,
        "source_accuracy": 0.0,
        "destination_accuracy": 0.0,
        "changed_action": 0.0,
        "repair_wrong_to_right": 0.0,
        "harm_right_to_wrong": 0.0,
    }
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
            weights = torch.as_tensor(
                arrays["sample_weights"][selected], device=device
            )
            output, reference = network.outputs_with_reference(observations)
            _loss, hard_nll, joint_kl, policy, base_policy, target = _hard_loss(
                output,
                reference,
                masks,
                targets,
                weights,
                kl_coefficient,
            )
            predicted = policy.argmax(dim=-1)
            base_predicted = base_policy.argmax(dim=-1)
            correct = predicted == target
            base_correct = base_predicted == target
            cells = cfg.num_cells
            measures = {
                "hard_nll": hard_nll,
                "joint_kl": joint_kl,
                "top1_accuracy": correct.float(),
                "source_accuracy": (
                    predicted.div(cells, rounding_mode="floor")
                    == target.div(cells, rounding_mode="floor")
                ).float(),
                "destination_accuracy": (
                    predicted.remainder(cells) == target.remainder(cells)
                ).float(),
                "changed_action": (predicted != base_predicted).float(),
                "repair_wrong_to_right": ((~base_correct) & correct).float(),
                "harm_right_to_wrong": (base_correct & (~correct)).float(),
            }
            batch_weight = float(weights.sum())
            for name, values in measures.items():
                if values.ndim == 0:
                    totals[name] += float(values) * batch_weight
                else:
                    totals[name] += float((values * weights).sum())
            total_weight += batch_weight
    if total_weight <= 0.0:
        raise ValueError("hard-adapter evaluation has no positive weight")
    return {name: value / total_weight for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard-label KL commander adapter")
    parser.add_argument("--config", default="configs/junqi_full_belief_v5_rnad.yaml")
    parser.add_argument("--training-dataset", nargs="+", required=True)
    parser.add_argument("--tuning-dataset", required=True)
    parser.add_argument("--test-dataset", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--kl-coefficient", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--eagerness-alpha", type=float, default=2.0)
    parser.add_argument("--min-test-rows", type=int, default=100)
    parser.add_argument("--min-test-games", type=int, default=20)
    parser.add_argument("--min-hard-nll-gain", type=float, default=0.05)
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
        raise ValueError("hard-adapter dimensions and lengths must be positive")
    if args.learning_rate <= 0.0 or args.weight_decay < 0.0 or args.kl_coefficient < 0.0:
        raise ValueError("hard-adapter optimizer settings are invalid")

    training_paths = [Path(path).resolve() for path in args.training_dataset]
    tuning_path = Path(args.tuning_dataset).resolve()
    test_path = Path(args.test_dataset).resolve()
    all_paths = [*training_paths, tuning_path, test_path]
    if len(set(all_paths)) != len(all_paths):
        raise ValueError("training, tuning, and test files must be distinct")
    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = game_config_from_dict(yaml.safe_load(handle)["game"])
    if cfg.belief_version != 5:
        raise ValueError("hard commander adapter requires belief version 5")
    loaded_training = [_load_dataset(path, cfg, args) for path in training_paths]
    training = _merge([item[0] for item in loaded_training])
    training_audits = [item[1] for item in loaded_training]
    tuning, tuning_audit = _load_dataset(tuning_path, cfg, args)
    training_digests = _row_digests(training["observations"])
    tuning_digests = _row_digests(tuning["observations"])
    overlaps = {
        "training_tuning": len(training_digests & tuning_digests),
    }
    if any(overlaps.values()):
        raise ValueError(f"cross-partition observation overlap: {overlaps}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    base_path = Path(args.base_checkpoint).resolve()
    checkpoint = torch.load(base_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "rnad-v5-stage2":
        raise ValueError("hard commander adapter base is not R-NaD v5")
    base = load_rnad_network_checkpoint(base_path, cfg, device=args.device)
    if not isinstance(base, RNaDPolicyValueNet):
        raise ValueError("hard commander adapter requires a plain R-NaD base")
    base_state = {
        name: value.detach().cpu().clone() for name, value in base.state_dict().items()
    }
    network = RNaDRevealedCommanderAdapter(
        base, hidden_channels=args.hidden_channels, blocks=args.blocks
    ).to(args.device)
    trainable_names = [
        name for name, value in network.named_parameters() if value.requires_grad
    ]
    trainable = [value for value in network.parameters() if value.requires_grad]
    if not trainable_names or any(
        not name.startswith("residual.") for name in trainable_names
    ):
        raise RuntimeError(f"unexpected trainable parameters: {trainable_names}")
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    baseline_tuning = _evaluate(
        network, tuning, cfg, args.device, args.batch_size, args.kl_coefficient
    )

    rng = np.random.default_rng(args.seed)
    history = []
    best_nll = float("inf")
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
            weights = torch.as_tensor(
                training["sample_weights"][selected], device=args.device
            )
            output, reference = network.outputs_with_reference(observations)
            loss, _nll, _kl, _policy, _base_policy, _target = _hard_loss(
                output,
                reference,
                masks,
                targets,
                weights,
                args.kl_coefficient,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 10.0)
            optimizer.step()
        tuning_metrics = _evaluate(
            network, tuning, cfg, args.device, args.batch_size, args.kl_coefficient
        )
        history.append({"epoch": epoch, **tuning_metrics})
        if tuning_metrics["hard_nll"] < best_nll - 1.0e-7:
            best_nll = tuning_metrics["hard_nll"]
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in network.adapter_state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(json.dumps(history[-1], sort_keys=True), flush=True)
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("hard commander adapter produced no checkpoint")
    network.load_adapter_state_dict(best_state)
    final_tuning = _evaluate(
        network, tuning, cfg, args.device, args.batch_size, args.kl_coefficient
    )
    # The sealed test file is not opened until optimization and epoch selection end.
    test, test_audit = _load_dataset(test_path, cfg, args)
    test_digests = _row_digests(test["observations"])
    overlaps.update(
        {
            "training_test": len(training_digests & test_digests),
            "tuning_test": len(tuning_digests & test_digests),
        }
    )
    if any(overlaps.values()):
        raise ValueError(f"cross-partition observation overlap: {overlaps}")
    baseline_test_network = RNaDRevealedCommanderAdapter(
        load_rnad_network_checkpoint(base_path, cfg, device=args.device),
        hidden_channels=args.hidden_channels,
        blocks=args.blocks,
    ).to(args.device)
    baseline_test = _evaluate(
        baseline_test_network,
        test,
        cfg,
        args.device,
        args.batch_size,
        args.kl_coefficient,
    )
    final_test = _evaluate(
        network, test, cfg, args.device, args.batch_size, args.kl_coefficient
    )
    invariance = _invariance_audit(
        network, test, cfg, args.device, args.batch_size
    )
    final_base_state = {
        name: value.detach().cpu()
        for name, value in network.base_network.state_dict().items()
    }
    changed_base_keys = [
        name for name in base_state if not torch.equal(base_state[name], final_base_state[name])
    ]
    hard_nll_gain = baseline_test["hard_nll"] - final_test["hard_nll"]
    top1_gain = final_test["top1_accuracy"] - baseline_test["top1_accuracy"]
    adapter_nonzero = any(bool((value != 0.0).any()) for value in best_state.values())
    non_target = [name for name in invariance if name.startswith("non_target_")]
    gate_checks = {
        "test_rows": test_audit["rows"] >= args.min_test_rows,
        "test_games": test_audit["games"] >= args.min_test_games,
        "hard_nll_gain": hard_nll_gain >= args.min_hard_nll_gain,
        "top1_gain": top1_gain >= args.min_top1_gain,
        "net_repairs_nonnegative": (
            final_test["repair_wrong_to_right"]
            >= final_test["harm_right_to_wrong"]
        ),
        "adapter_nonzero": adapter_nonzero,
        "only_adapter_trainable": all(
            name.startswith("residual.") for name in trainable_names
        ),
        "base_unchanged": not changed_base_keys,
        "non_target_exact_invariance": all(invariance[name] == 0.0 for name in non_target),
        "target_policy_changed": (
            invariance["target_source_logits_max_abs"] > 0.0
            or invariance["target_destination_logits_max_abs"] > 0.0
        ),
        "no_cross_partition_overlap": not any(overlaps.values()),
    }
    status = "accepted" if all(gate_checks.values()) else "rejected"
    report = {
        "format": "rnad-v5-commander-hard-kl-adapter-training-v1",
        "experiment": "H-V5-05",
        "status": status,
        "base_checkpoint": str(base_path),
        "training_datasets": training_audits,
        "training_rows": int(len(training["observations"])),
        "tuning_dataset": tuning_audit,
        "test_dataset": test_audit,
        "overlap_audit": overlaps,
        "baseline_tuning": baseline_tuning,
        "final_tuning": final_tuning,
        "baseline_test": baseline_test,
        "final_test": final_test,
        "hard_nll_gain": hard_nll_gain,
        "top1_gain": top1_gain,
        "epochs_completed": len(history),
        "best_epoch": int(np.argmin([row["hard_nll"] for row in history]) + 1),
        "kl_coefficient": args.kl_coefficient,
        "trainable_parameters": int(sum(value.numel() for value in trainable)),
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
    output_checkpoint = {
        "format": "rnad-v5-revealed-commander-adapter-v1",
        "belief_version": 5,
        "base_checkpoint": str(base_path),
        "adapter_kwargs": network.adapter_kwargs,
        "adapter": best_state,
        "metrics": report,
    }
    name = "best.pt" if status == "accepted" else "rejected.pt"
    torch.save(output_checkpoint, output_dir / name)
    print(
        f"status={status} hard_nll_gain={hard_nll_gain:.6f} "
        f"top1_gain={top1_gain:.4f} output={output_dir / name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
