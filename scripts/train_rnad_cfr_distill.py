"""Trust-region distillation of public-belief CFR behavior strategies."""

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
    anchored_deployment_distillation_loss,
    canonicalize_search_dataset,
    evaluate_deployment_policy_shift,
)
from junqi.train.rnad_learner import RNADHyperparameters, RNADLearner


def _sync_networks(learner: RNADLearner) -> None:
    for frozen in (
        learner.target_network,
        learner.reference_network,
        learner.previous_reference_network,
    ):
        frozen.load_state_dict(learner.network.state_dict())


def _interpolate_state_dict(
    reference: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
    fraction: float,
) -> dict[str, torch.Tensor]:
    if not 0.0 <= fraction <= 1.0 or reference.keys() != candidate.keys():
        raise ValueError("invalid checkpoint interpolation")
    result = {}
    for key in reference:
        start = reference[key]
        end = candidate[key]
        if start.is_floating_point():
            result[key] = start + float(fraction) * (end - start)
        else:
            result[key] = end if fraction >= 1.0 else start
    return result


@torch.no_grad()
def _evaluate(
    network,
    reference,
    arrays,
    indices,
    *,
    cfg,
    device,
    batch_size,
    threshold,
    bins,
    anchor_kl_coefficient,
) -> dict[str, float]:
    totals: dict[str, float] = {}
    network.eval()
    for start in range(0, len(indices), batch_size):
        rows = indices[start : start + batch_size]
        observation = torch.as_tensor(arrays["observations"][rows], device=device)
        mask = torch.as_tensor(
            arrays["legal_masks"][rows].reshape(
                -1, cfg.num_cells, cfg.num_cells
            ),
            dtype=torch.bool,
            device=device,
        )
        targets = torch.as_tensor(arrays["policy_targets"][rows], device=device)
        weights = torch.as_tensor(arrays["sample_weights"][rows], device=device)
        loss, stats = anchored_deployment_distillation_loss(
            network(observation),
            reference(observation),
            mask,
            targets,
            weights,
            np.asarray(arrays["players"])[rows],
            cfg=cfg,
            threshold=threshold,
            bins=bins,
            anchor_kl_coefficient=anchor_kl_coefficient,
        )
        count = len(rows)
        for key, value in {"loss": loss, **stats}.items():
            totals[key] = totals.get(key, 0.0) + float(value) * count
    return {key: value / len(indices) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Anchored CFR behavior distillation")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--anchor-kl-coefficient", type=float, default=0.1)
    parser.add_argument("--target-deployment-kl", type=float, default=0.001)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--line-search-steps", type=int, default=16)
    parser.add_argument("--policy-heads-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.line_search_steps) <= 0:
        raise ValueError("training dimensions must be positive")
    if args.learning_rate <= 0.0 or args.anchor_kl_coefficient < 0.0:
        raise ValueError("learning rate and anchor coefficient are invalid")
    if args.target_deployment_kl <= 0.0:
        raise ValueError("target deployment KL must be positive")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation fraction must be in (0, 1)")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 1.0))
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
    reference_state = {
        key: value.detach().clone()
        for key, value in learner.network.state_dict().items()
    }
    if args.policy_heads_only:
        learner.network.requires_grad_(False)
        for module in (
            learner.network.source_head,
            learner.network.source_embedding,
            learner.network.destination_embedding,
            learner.network.destination_bias,
        ):
            module.requires_grad_(True)

    data = dict(np.load(args.dataset, allow_pickle=False))
    arrays = canonicalize_search_dataset(
        data, cfg, temperature=1.0, eagerness_alpha=eagerness_alpha
    )
    game_ids = np.unique(arrays["game_ids"])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(game_ids)
    validation_games = set(
        game_ids[: max(1, int(round(len(game_ids) * args.validation_fraction)))].tolist()
    )
    validation_indices = np.asarray(
        [
            index
            for index, game in enumerate(arrays["game_ids"])
            if int(game) in validation_games
        ],
        dtype=np.int64,
    )
    training_indices = np.asarray(
        [
            index
            for index, game in enumerate(arrays["game_ids"])
            if int(game) not in validation_games
        ],
        dtype=np.int64,
    )
    if not len(training_indices) or not len(validation_indices):
        raise ValueError("CFR dataset requires at least two games")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in learner.network.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=1.0e-5,
    )
    baseline_stats = _evaluate(
        learner.network,
        reference,
        arrays,
        validation_indices,
        cfg=cfg,
        device=args.device,
        batch_size=args.batch_size,
        threshold=threshold,
        bins=bins,
        anchor_kl_coefficient=args.anchor_kl_coefficient,
    )
    for _epoch in range(args.epochs):
        rng.shuffle(training_indices)
        learner.network.train()
        for start in range(0, len(training_indices), args.batch_size):
            rows = training_indices[start : start + args.batch_size]
            observation = torch.as_tensor(
                arrays["observations"][rows], device=args.device
            )
            mask = torch.as_tensor(
                arrays["legal_masks"][rows].reshape(
                    -1, cfg.num_cells, cfg.num_cells
                ),
                dtype=torch.bool,
                device=args.device,
            )
            targets = torch.as_tensor(
                arrays["policy_targets"][rows], device=args.device
            )
            weights = torch.as_tensor(
                arrays["sample_weights"][rows], device=args.device
            )
            with torch.no_grad():
                reference_output = reference(observation)
            loss, _stats = anchored_deployment_distillation_loss(
                learner.network(observation),
                reference_output,
                mask,
                targets,
                weights,
                np.asarray(arrays["players"])[rows],
                cfg=cfg,
                threshold=threshold,
                bins=bins,
                anchor_kl_coefficient=args.anchor_kl_coefficient,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                learner.network.parameters(), args.gradient_clip
            )
            optimizer.step()
    direction_state = {
        key: value.detach().clone()
        for key, value in learner.network.state_dict().items()
    }

    lower, upper = 0.0, 1.0
    selected_fraction = 0.0
    selected_deployment = None
    for _step in range(args.line_search_steps + 1):
        fraction = upper if _step == 0 else 0.5 * (lower + upper)
        learner.network.load_state_dict(
            _interpolate_state_dict(reference_state, direction_state, fraction)
        )
        deployment_stats = evaluate_deployment_policy_shift(
            learner.network,
            reference,
            arrays,
            validation_indices,
            cfg=cfg,
            device=args.device,
            batch_size=args.batch_size,
            threshold=threshold,
            bins=bins,
            deployment_mode="anchored_budgeted",
        )
        if deployment_stats["forward_kl"] <= args.target_deployment_kl:
            selected_fraction = fraction
            selected_deployment = deployment_stats
            lower = fraction
            if fraction == 1.0:
                break
        else:
            upper = fraction
    learner.network.load_state_dict(
        _interpolate_state_dict(reference_state, direction_state, selected_fraction)
    )
    candidate_stats = _evaluate(
        learner.network,
        reference,
        arrays,
        validation_indices,
        cfg=cfg,
        device=args.device,
        batch_size=args.batch_size,
        threshold=threshold,
        bins=bins,
        anchor_kl_coefficient=args.anchor_kl_coefficient,
    )
    if selected_deployment is None:
        selected_deployment = evaluate_deployment_policy_shift(
            learner.network,
            reference,
            arrays,
            validation_indices,
            cfg=cfg,
            device=args.device,
            batch_size=args.batch_size,
            threshold=threshold,
            bins=bins,
            deployment_mode="anchored_budgeted",
        )
    accepted = (
        selected_fraction > 0.0
        and candidate_stats["target_kl"] < baseline_stats["target_kl"]
        and selected_deployment["forward_kl"] <= args.target_deployment_kl
        and selected_deployment["support_change"] == 0.0
    )
    _sync_networks(learner)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = "best.pt" if accepted else "rejected.pt"
    learner.save(output_dir / checkpoint_name)
    summary = {
        "format": "rnad-v4-anchored-cfr-distill-v1",
        "config": str(Path(args.config).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()),
        "checkpoint": str((output_dir / checkpoint_name).resolve()),
        "accepted": accepted,
        "rows": len(arrays["observations"]),
        "training_rows": len(training_indices),
        "validation_rows": len(validation_indices),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "anchor_kl_coefficient": args.anchor_kl_coefficient,
        "target_deployment_kl": args.target_deployment_kl,
        "selected_fraction": selected_fraction,
        "policy_heads_only": args.policy_heads_only,
        "seed": args.seed,
        "baseline": baseline_stats,
        "candidate": candidate_stats,
        "deployment": selected_deployment,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
