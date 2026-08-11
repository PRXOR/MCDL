"""Fit an information-set action baseline for reduced outcome sampling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.rnad_network import RNaDPolicyValueNet
from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import REDUCED_ACTION_MODES, ReducedJunqiTree
from junqi.train.reduced_neural_cfr import (
    build_canonical_dataset,
    gather_action_scores,
)


@torch.no_grad()
def _predict(
    network,
    observations,
    action_indices,
    action_valid,
    *,
    batch_size: int,
) -> np.ndarray:
    network.eval()
    rows = []
    for start in range(0, len(observations), batch_size):
        stop = min(start + batch_size, len(observations))
        output = network(observations[start:stop])
        rows.append(
            gather_action_scores(
                output,
                action_indices[start:stop],
                action_valid[start:stop],
            ).cpu().numpy()
        )
    return np.concatenate(rows).astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reduced outcome baseline fit")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--action-mode", choices=REDUCED_ACTION_MODES, default=None)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=100.0)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks-per-level", type=int, default=1)
    parser.add_argument("--policy-embedding", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.gradient_clip) <= 0:
        raise ValueError("training dimensions must be positive")
    if args.learning_rate <= 0.0:
        raise ValueError("learning rate must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    action_mode = args.action_mode or config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    strategy = tree.uniform_strategy()
    dataset = build_canonical_dataset(tree)
    exact_by_player = {
        player: tree.exact_infoset_action_baselines(strategy, player)
        for player in (0, 1)
    }
    targets = np.zeros_like(dataset.action_indices, dtype=np.float32)
    for infoset_id, info in enumerate(tree.infosets):
        node_id = int(info.node_ids[0])
        count = int(dataset.action_counts[infoset_id])
        targets[infoset_id, :count] = exact_by_player[info.player][node_id]

    device = torch.device(args.device)
    observations = torch.as_tensor(dataset.observations, device=device)
    action_indices = torch.as_tensor(dataset.action_indices, device=device)
    action_valid = torch.as_tensor(dataset.action_valid, device=device)
    target_tensor = torch.as_tensor(targets, device=device)
    network = RNaDPolicyValueNet(
        cfg,
        channels=args.channels,
        blocks_per_level=args.blocks_per_level,
        policy_embedding=args.policy_embedding,
    ).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
    history = []
    for step in range(1, args.steps + 1):
        sampled = rng.integers(0, len(observations), size=args.batch_size)
        indices = torch.as_tensor(sampled, device=device)
        valid = action_valid[indices]
        predicted = gather_action_scores(
            network(observations[indices]), action_indices[indices], valid
        )
        squared = (predicted - target_tensor[indices]).square() * valid
        loss = (squared.sum(dim=1) / valid.sum(dim=1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), args.gradient_clip)
        optimizer.step()
        if step == 1 or step % 250 == 0 or step == args.steps:
            history.append({"step": step, "loss": float(loss.detach().cpu())})

    predictions = _predict(
        network,
        observations,
        action_indices,
        action_valid,
        batch_size=512,
    )
    selected = dataset.action_valid
    residual = predictions[selected] - targets[selected]
    actor_values = np.zeros(
        (len(tree.nodes), dataset.action_indices.shape[1]), dtype=np.float32
    )
    action_counts = np.zeros(len(tree.nodes), dtype=np.int16)
    for node_id, node in enumerate(tree.nodes):
        if node.terminal:
            continue
        count = int(dataset.action_counts[node.infoset])
        actor_values[node_id, :count] = predictions[node.infoset, :count]
        action_counts[node_id] = count

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": network.state_dict(),
            "config": vars(args),
            "action_mode": action_mode,
        },
        output_dir / "baseline.pt",
    )
    np.savez_compressed(
        output_dir / "baseline_predictions.npz",
        actor_action_values=actor_values,
        action_counts=action_counts,
        schema=np.asarray("reduced_infoset_actor_baseline_v1"),
        seed=np.asarray(args.seed, dtype=np.int64),
    )
    report = {
        "format": "reduced-outcome-baseline-fit-v1",
        "seed": args.seed,
        "tree": tree.stats(),
        "parameters": sum(parameter.numel() for parameter in network.parameters()),
        "steps": args.steps,
        "target_rms": float(np.sqrt(np.mean(np.square(targets[selected])))),
        "fit_rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "fit_mae": float(np.mean(np.abs(residual))),
        "fit_max_abs_error": float(np.max(np.abs(residual))),
        "history": history,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
