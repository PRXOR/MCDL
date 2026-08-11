"""Preference-optimize an R-NaD policy from fixed recovered-search rankings."""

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
    anchored_deployment_preference_loss,
    augment_preferences_horizontal_mirror,
    canonicalize_search_preferences,
    evaluate_deployment_policy_shift,
    factorized_preference_loss,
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
    sft_coefficient,
    policy_mode,
    deployment_threshold,
    deployment_bins,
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
            ranked = torch.as_tensor(
                arrays["ranked_actions"][batch_indices],
                dtype=torch.long,
                device=device,
            )
            weights = torch.as_tensor(
                arrays["sample_weights"][batch_indices], device=device
            )
            output = network(observation)
            reference_output = reference(observation)
            if policy_mode == "anchored_budgeted":
                loss, stats = anchored_deployment_preference_loss(
                    output,
                    reference_output,
                    mask,
                    ranked,
                    weights,
                    np.asarray(arrays["players"])[batch_indices],
                    cfg=cfg,
                    threshold=deployment_threshold,
                    bins=deployment_bins,
                    beta=beta,
                    anchor_kl_coefficient=anchor_kl_coefficient,
                    sft_coefficient=sft_coefficient,
                )
            else:
                loss, stats = factorized_preference_loss(
                    output,
                    reference_output,
                    mask,
                    ranked,
                    weights,
                    beta=beta,
                    anchor_kl_coefficient=anchor_kl_coefficient,
                    sft_coefficient=sft_coefficient,
                )
            values = {"loss": loss, **stats}
            count = len(batch_indices)
            for key, value in values.items():
                totals[key] = totals.get(key, 0.0) + float(value) * count
    return {key: value / len(indices) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD recovered-search DPO")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", nargs="+", required=True)
    parser.add_argument("--dataset-weights", type=float, nargs="+", default=None)
    parser.add_argument(
        "--preferred-source",
        choices=["all", "teacher", "student"],
        default="all",
        help="Optionally keep only counterfactual rows preferred from one source",
    )
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.0e-6)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--anchor-kl-coefficient", type=float, default=0.1)
    parser.add_argument("--sft-coefficient", type=float, default=0.02)
    parser.add_argument(
        "--policy-mode",
        choices=("raw", "anchored_budgeted"),
        default="raw",
    )
    parser.add_argument("--horizontal-mirror-augmentation", action="store_true")
    parser.add_argument("--policy-heads-only", action="store_true")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--max-deployment-kl", type=float, default=0.005)
    parser.add_argument(
        "--max-deployment-support-change", type=float, default=0.005
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0.0:
        raise ValueError("epochs, batch size, and learning rate must be positive")
    if args.beta <= 0.0 or not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("beta must be positive and validation fraction must be in (0, 1)")
    if args.max_deployment_kl < 0.0 or args.max_deployment_support_change < 0.0:
        raise ValueError("deployment gate limits must be non-negative")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    checkpoint = torch.load(
        args.init_checkpoint, map_location="cpu", weights_only=False
    )
    network_kwargs = dict(checkpoint["network_kwargs"])
    rnad_cfg = config_dict.get("rnad", {})
    deployment_cfg = config_dict.get("deployment", {})
    deployment_threshold = float(deployment_cfg.get("probability_threshold", 0.03))
    deployment_bins = int(deployment_cfg.get("probability_bins", 16))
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
    if args.policy_heads_only:
        learner.network.requires_grad_(False)
        for module in (
            learner.network.source_head,
            learner.network.source_embedding,
            learner.network.destination_embedding,
            learner.network.destination_bias,
        ):
            module.requires_grad_(True)

    dataset_weights = (
        [1.0] * len(args.dataset)
        if args.dataset_weights is None
        else [float(weight) for weight in args.dataset_weights]
    )
    if len(dataset_weights) != len(args.dataset) or any(
        weight <= 0.0 for weight in dataset_weights
    ):
        raise ValueError("dataset weights must be positive and match datasets")
    loaded = [dict(np.load(path, allow_pickle=False)) for path in args.dataset]
    required = {
        "obs",
        "action_mask",
        "player",
        "topk_actions",
        "topk_scores",
        "winner",
        "sample_weight",
        "game_id",
    }
    missing = [key for key in required if any(key not in data for data in loaded)]
    if missing:
        raise ValueError(f"preference dataset missing arrays: {sorted(missing)}")
    next_game_id = 0
    for data, weight in zip(loaded, dataset_weights, strict=True):
        rows = len(data["action"])
        if args.preferred_source != "all":
            if "preferred_source" not in data:
                raise ValueError(
                    "preferred-source filtering requires counterfactual metadata"
                )
            source_code = 1 if args.preferred_source == "teacher" else 0
            keep = np.asarray(data["preferred_source"]) == source_code
            for key, value in list(data.items()):
                array = np.asarray(value)
                if array.ndim > 0 and array.shape[0] == rows:
                    data[key] = array[keep]
            rows = len(data["action"])
            if not rows:
                raise ValueError(
                    f"dataset has no {args.preferred_source}-preferred rows"
                )
        confidence = np.asarray(
            data.get("sample_weight", np.ones(rows)), dtype=np.float32
        )
        data["sample_weight"] = confidence * weight
        _unique_games, local_game_ids = np.unique(
            np.asarray(data["game_id"]), return_inverse=True
        )
        data["game_id"] = local_game_ids.astype(np.int64) + next_game_id
        next_game_id += len(_unique_games)
    merged = {
        key: np.concatenate([data[key] for data in loaded], axis=0)
        for key in required
    }
    eagerness_alpha = float(
        config_dict.get("deployment", {}).get("eagerness_alpha", 1.0)
    )
    arrays = canonicalize_search_preferences(
        merged, cfg, eagerness_alpha=eagerness_alpha
    )
    preference_rows = (arrays["ranked_actions"] >= 0).sum(axis=1) >= 2
    for key, value in list(arrays.items()):
        if np.asarray(value).ndim > 0 and len(value) == len(preference_rows):
            arrays[key] = value[preference_rows]
    if args.horizontal_mirror_augmentation:
        arrays = augment_preferences_horizontal_mirror(arrays, cfg)
    if len(arrays["observations"]) < 2:
        raise ValueError("preference dataset needs at least two ranked states")

    rng = np.random.default_rng(args.seed)
    game_ids = np.unique(arrays["game_ids"])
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
    if not len(training_indices) or not len(validation_indices):
        raise ValueError("preference dataset needs at least two games")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in learner.network.parameters()
            if parameter.requires_grad
        ],
        lr=args.learning_rate,
        weight_decay=1.0e-5,
    )
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "format": "rnad-v4-search-dpo",
        "config": str(Path(args.config).resolve()),
        "datasets": [str(Path(path).resolve()) for path in args.dataset],
        "dataset_weights": dataset_weights,
        "preferred_source": args.preferred_source,
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()),
        "network": network_kwargs,
        "rows": len(arrays["observations"]),
        "training_rows": len(training_indices),
        "validation_rows": len(validation_indices),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "anchor_kl_coefficient": args.anchor_kl_coefficient,
        "sft_coefficient": args.sft_coefficient,
        "policy_mode": args.policy_mode,
        "eagerness_alpha": eagerness_alpha,
        "horizontal_mirror_augmentation": args.horizontal_mirror_augmentation,
        "policy_heads_only": args.policy_heads_only,
        "seed": args.seed,
        "deployment_threshold": deployment_threshold,
        "deployment_bins": deployment_bins,
        "max_deployment_kl": args.max_deployment_kl,
        "max_deployment_support_change": args.max_deployment_support_change,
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
                ranked = torch.as_tensor(
                    arrays["ranked_actions"][indices],
                    dtype=torch.long,
                    device=args.device,
                )
                weights = torch.as_tensor(
                    arrays["sample_weights"][indices], device=args.device
                )
                output = learner.network(observation)
                with torch.no_grad():
                    reference_output = reference(observation)
                if args.policy_mode == "anchored_budgeted":
                    loss, _stats = anchored_deployment_preference_loss(
                        output,
                        reference_output,
                        mask,
                        ranked,
                        weights,
                        np.asarray(arrays["players"])[indices],
                        cfg=cfg,
                        threshold=deployment_threshold,
                        bins=deployment_bins,
                        beta=args.beta,
                        anchor_kl_coefficient=args.anchor_kl_coefficient,
                        sft_coefficient=args.sft_coefficient,
                    )
                else:
                    loss, _stats = factorized_preference_loss(
                        output,
                        reference_output,
                        mask,
                        ranked,
                        weights,
                        beta=args.beta,
                        anchor_kl_coefficient=args.anchor_kl_coefficient,
                        sft_coefficient=args.sft_coefficient,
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
                sft_coefficient=args.sft_coefficient,
                policy_mode=args.policy_mode,
                deployment_threshold=deployment_threshold,
                deployment_bins=deployment_bins,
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
                sft_coefficient=args.sft_coefficient,
                policy_mode=args.policy_mode,
                deployment_threshold=deployment_threshold,
                deployment_bins=deployment_bins,
            )
            deployment_stats = evaluate_deployment_policy_shift(
                learner.network,
                reference,
                arrays,
                validation_indices,
                cfg=cfg,
                device=args.device,
                batch_size=args.batch_size,
                threshold=deployment_threshold,
                bins=deployment_bins,
                deployment_mode=(
                    "anchored_budgeted"
                    if args.policy_mode == "anchored_budgeted"
                    else "discrete"
                ),
            )
            deployment_gate_passed = (
                deployment_stats["forward_kl"] <= args.max_deployment_kl
                and deployment_stats["support_change"]
                <= args.max_deployment_support_change
            )
            record = {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_stats.items()},
                **{f"validation_{key}": value for key, value in validation_stats.items()},
                **{
                    f"validation_deployment_{key}": value
                    for key, value in deployment_stats.items()
                },
                "deployment_gate_passed": deployment_gate_passed,
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            _sync_networks(learner)
            learner.save(output_dir / f"epoch_{epoch:04d}.pt")
            if (
                deployment_gate_passed
                and validation_stats["preference_loss"] < best_validation
            ):
                best_validation = validation_stats["preference_loss"]
                best_state = copy.deepcopy(learner.network.state_dict())

    if best_state is None:
        _sync_networks(learner)
        learner.save(output_dir / "rejected.pt")
        (output_dir / "REJECTED.txt").write_text(
            "No epoch passed the exact deployment drift gate.\n",
            encoding="utf-8",
        )
        return
    learner.network.load_state_dict(best_state)
    _sync_networks(learner)
    learner.save(output_dir / "best.pt")


if __name__ == "__main__":
    main()
