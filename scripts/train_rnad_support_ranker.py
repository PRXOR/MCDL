"""Train a frozen-backbone reranker on dense belief-search action orderings."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.rnad_network import factorized_policy_components
from junqi.agents.support_action_ranker import (
    SupportActionRanker,
    rerank_support_probabilities,
    support_pairwise_ranking_loss,
)
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_distill import canonicalize_search_preferences
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.rnad_teacher_ppo import _runtime_policy_straight_through


@torch.no_grad()
def _prepare_frozen_arrays(
    network,
    arrays,
    *,
    cfg,
    device,
    batch_size,
    threshold,
    bins,
):
    rows = len(arrays["observations"])
    feature_chunks = []
    support_actions = np.full((rows, bins), -1, dtype=np.int64)
    support_probabilities = np.zeros((rows, bins), dtype=np.float32)
    support_mask = np.zeros((rows, bins), dtype=bool)
    target_ranks = np.full((rows, bins), -1, dtype=np.int16)
    network.eval()
    for start in range(0, rows, batch_size):
        end = min(start + batch_size, rows)
        observations = torch.as_tensor(
            arrays["observations"][start:end], dtype=torch.float32, device=device
        )
        legal = torch.as_tensor(
            arrays["legal_masks"][start:end].reshape(
                -1, cfg.num_cells, cfg.num_cells
            ),
            dtype=torch.bool,
            device=device,
        )
        features = network.encode(observations)
        output = network.heads_from_features(features)
        _source, _destination, raw_joint = factorized_policy_components(output, legal)
        deployed = _runtime_policy_straight_through(
            raw_joint,
            legal,
            np.asarray(arrays["players"])[start:end],
            cfg=cfg,
            mode="anchored_budgeted",
            threshold=threshold,
            bins=bins,
            support_raw_joint=raw_joint,
        ).cpu().numpy()
        feature_chunks.append(features.cpu().to(torch.float16).numpy())
        for local, row in enumerate(range(start, end)):
            candidates = np.flatnonzero(deployed[local] > 0.0)
            if len(candidates) == 0 or len(candidates) > bins:
                raise RuntimeError("unexpected exact deployment support size")
            count = len(candidates)
            support_actions[row, :count] = candidates
            support_probabilities[row, :count] = deployed[local, candidates]
            support_mask[row, :count] = True
            ranks = {
                int(action): rank
                for rank, action in enumerate(arrays["ranked_actions"][row])
                if int(action) >= 0
            }
            target_ranks[row, :count] = np.asarray(
                [ranks.get(int(action), -1) for action in candidates],
                dtype=np.int16,
            )
    features = np.concatenate(feature_chunks, axis=0)
    np.testing.assert_allclose(support_probabilities.sum(axis=1), 1.0, atol=1.0e-5)
    return {
        "features": features,
        "support_actions": support_actions,
        "support_probabilities": support_probabilities,
        "support_mask": support_mask,
        "target_ranks": target_ranks,
    }


def _batch_tensors(prepared, rows, device):
    return (
        torch.as_tensor(prepared["features"][rows], dtype=torch.float32, device=device),
        torch.as_tensor(prepared["support_actions"][rows], device=device),
        torch.as_tensor(
            prepared["support_probabilities"][rows],
            dtype=torch.float32,
            device=device,
        ),
        torch.as_tensor(prepared["support_mask"][rows], device=device),
        torch.as_tensor(prepared["target_ranks"][rows], device=device),
    )


@torch.no_grad()
def _evaluate(ranker, prepared, row_weights, rows, *, device, batch_size):
    ranker.eval()
    totals = {
        "loss": 0.0,
        "pair_accuracy": 0.0,
        "pairs_per_eligible_row": 0.0,
        "eligible_row_rate": 0.0,
        "weight": 0.0,
    }
    score_chunks = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        features, actions, probabilities, support, ranks = _batch_tensors(
            prepared, batch, device
        )
        scores = ranker(features, actions, probabilities, support)
        weights = torch.as_tensor(row_weights[batch], device=device)
        loss, stats = support_pairwise_ranking_loss(
            scores, ranks, support, weights
        )
        weight = float(weights.sum().cpu())
        totals["loss"] += float(loss.cpu()) * weight
        for key in (
            "pair_accuracy",
            "pairs_per_eligible_row",
            "eligible_row_rate",
        ):
            totals[key] += float(stats[key].cpu()) * weight
        totals["weight"] += weight
        score_chunks.append(scores.cpu())
    metrics = {
        key: value / totals["weight"]
        for key, value in totals.items()
        if key != "weight"
    }
    return metrics, torch.cat(score_chunks, dim=0)


def _shift_metrics(base, scores, support, weights, scale):
    adjusted = rerank_support_probabilities(
        base, scores, support, residual_scale=scale
    )
    per_kl = (
        base
        * (
            torch.log(base.clamp_min(1.0e-12))
            - torch.log(adjusted.clamp_min(1.0e-12))
        )
    ).sum(dim=-1)
    denominator = weights.sum().clamp_min(1.0e-12)
    return {
        "forward_kl": float((weights * per_kl).sum() / denominator),
        "total_variation": float(
            (weights * (0.5 * (base - adjusted).abs().sum(dim=-1))).sum()
            / denominator
        ),
        "top1_change": float(
            (
                weights
                * (base.argmax(dim=-1) != adjusted.argmax(dim=-1)).to(weights.dtype)
            ).sum()
            / denominator
        ),
    }


def _calibrate_scale(base, scores, support, weights, target_kl):
    low = 0.0
    high = 1.0
    while _shift_metrics(base, scores, support, weights, high)["forward_kl"] < target_kl:
        high *= 2.0
        if high >= 1024.0:
            break
    for _ in range(50):
        middle = 0.5 * (low + high)
        if _shift_metrics(base, scores, support, weights, middle)["forward_kl"] <= target_kl:
            low = middle
        else:
            high = middle
    return low, _shift_metrics(base, scores, support, weights, low)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train dense support action reranker")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--score-l2", type=float, default=1.0e-4)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--target-deployment-kl", type=float, default=0.001)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1470)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0.0:
        raise ValueError("support ranker training dimensions must be positive")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation fraction must be in (0, 1)")
    if args.target_deployment_kl <= 0.0 or args.score_l2 < 0.0:
        raise ValueError("support ranker regularization settings are invalid")

    output_dir = Path(args.out_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    device = torch.device(args.device)
    with np.load(args.dataset, allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    arrays = canonicalize_search_preferences(
        raw, cfg, eagerness_alpha=eagerness_alpha
    )
    backbone = load_rnad_network_checkpoint(
        args.backbone_checkpoint, cfg, device=str(device)
    )
    prepared = _prepare_frozen_arrays(
        backbone,
        arrays,
        cfg=cfg,
        device=device,
        batch_size=args.batch_size,
        threshold=threshold,
        bins=bins,
    )
    labelled_count = (
        (prepared["target_ranks"] >= 0) & prepared["support_mask"]
    ).sum(axis=1)
    eligible = labelled_count >= 2
    games = np.unique(arrays["game_ids"])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(games)
    validation_count = max(1, int(round(len(games) * args.validation_fraction)))
    validation_games = set(games[:validation_count].tolist())
    validation_rows = np.asarray(
        [
            index
            for index, game in enumerate(arrays["game_ids"])
            if eligible[index] and int(game) in validation_games
        ],
        dtype=np.int64,
    )
    training_rows = np.asarray(
        [
            index
            for index, game in enumerate(arrays["game_ids"])
            if eligible[index] and int(game) not in validation_games
        ],
        dtype=np.int64,
    )
    if not len(training_rows) or not len(validation_rows):
        raise ValueError("support ranker needs eligible rows in both game splits")
    row_weights = np.asarray(arrays["sample_weights"], dtype=np.float32)
    network_kwargs = {
        "input_channels": int(prepared["features"].shape[1]),
        "hidden_channels": args.hidden_channels,
        "blocks": args.blocks,
    }
    torch.manual_seed(args.seed)
    ranker = SupportActionRanker(cfg, **network_kwargs).to(device)
    optimizer = torch.optim.AdamW(
        ranker.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    run_config = {
        "format": "rnad-v4-support-action-ranker-run",
        "config": str(Path(args.config).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "backbone_checkpoint": str(Path(args.backbone_checkpoint).resolve()),
        "rows": len(arrays["observations"]),
        "eligible_rows": int(eligible.sum()),
        "training_rows": len(training_rows),
        "validation_rows": len(validation_rows),
        "training_games": len(games) - validation_count,
        "validation_games": validation_count,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "score_l2": args.score_l2,
        "target_deployment_kl": args.target_deployment_kl,
        "network_kwargs": network_kwargs,
        "deployment_threshold": threshold,
        "deployment_bins": bins,
        "eagerness_alpha": eagerness_alpha,
        "seed": args.seed,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True), encoding="utf-8"
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    metrics_path = output_dir / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for epoch in range(1, args.epochs + 1):
            ranker.train()
            order = rng.permutation(training_rows)
            for start in range(0, len(order), args.batch_size):
                rows = order[start : start + args.batch_size]
                features, actions, probabilities, support, ranks = _batch_tensors(
                    prepared, rows, device
                )
                scores = ranker(features, actions, probabilities, support)
                weights = torch.as_tensor(row_weights[rows], device=device)
                rank_loss, _stats = support_pairwise_ranking_loss(
                    scores, ranks, support, weights
                )
                score_l2 = (
                    scores.square() * support.to(scores.dtype)
                ).sum() / support.sum().clamp_min(1)
                loss = rank_loss + args.score_l2 * score_l2
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ranker.parameters(), args.gradient_clip)
                optimizer.step()
            train_metrics, _train_scores = _evaluate(
                ranker,
                prepared,
                row_weights,
                training_rows,
                device=device,
                batch_size=args.batch_size,
            )
            validation_metrics, _validation_scores = _evaluate(
                ranker,
                prepared,
                row_weights,
                validation_rows,
                device=device,
                batch_size=args.batch_size,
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
            if validation_metrics["loss"] < best_loss:
                best_loss = validation_metrics["loss"]
                best_epoch = epoch
                best_state = copy.deepcopy(ranker.state_dict())

    if best_state is None:
        raise RuntimeError("support ranker training produced no checkpoint")
    ranker.load_state_dict(best_state)
    validation_metrics, validation_scores = _evaluate(
        ranker,
        prepared,
        row_weights,
        validation_rows,
        device=device,
        batch_size=args.batch_size,
    )
    base = torch.as_tensor(
        prepared["support_probabilities"][validation_rows], device=device
    )
    support = torch.as_tensor(prepared["support_mask"][validation_rows], device=device)
    weights = torch.as_tensor(row_weights[validation_rows], device=device)
    residual_scale, shift = _calibrate_scale(
        base,
        validation_scores.to(device),
        support,
        weights,
        args.target_deployment_kl,
    )
    if validation_metrics["pair_accuracy"] <= 0.5 or residual_scale <= 0.0:
        raise RuntimeError("support ranker failed independent validation calibration")
    checkpoint = {
        "format": "rnad-v4-support-action-ranker-v1",
        "status": "validation_calibrated",
        "ranker": best_state,
        "network_kwargs": network_kwargs,
        "backbone_checkpoint": str(Path(args.backbone_checkpoint).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "best_epoch": best_epoch,
        "validation_metrics": validation_metrics,
        "residual_scale": residual_scale,
        "target_deployment_kl": args.target_deployment_kl,
        "validation_deployment_shift": shift,
        "deployment_threshold": threshold,
        "deployment_bins": bins,
        "eagerness_alpha": eagerness_alpha,
        "seed": args.seed,
    }
    torch.save(checkpoint, output_dir / "best.pt")
    summary = {
        "best_epoch": best_epoch,
        "residual_scale": residual_scale,
        **{f"validation_{key}": value for key, value in validation_metrics.items()},
        **{f"deployment_{key}": value for key, value in shift.items()},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
