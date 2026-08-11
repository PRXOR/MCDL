"""Fit the R-NaD policy network to an exact reduced-game CFR strategy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.rnad_network import (
    RNaDPolicyValueNet,
    RNaDProbabilityProvider,
    factorized_policy_components,
)
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import REDUCED_ACTION_MODES, ReducedJunqiTree


def _canonical_dataset(tree, strategy):
    observations = []
    masks = []
    targets = []
    for infoset_id, info in enumerate(tree.infosets):
        observation = info.observation.copy()
        observations.append(
            encoding.canonicalize_observation(
                observation, tree.cfg, info.player
            )
        )
        masks.append(
            encoding.canonicalize_mask(
                info.legal_mask, tree.cfg, info.player
            )
        )
        target = np.zeros(tree.cfg.num_actions, dtype=np.float32)
        for action, probability in zip(
            info.actions, strategy[infoset_id], strict=True
        ):
            canonical_action = encoding.canonicalize_action(
                action, tree.cfg, info.player
            )
            target[canonical_action] = float(probability)
        targets.append(target)
    return (
        np.asarray(observations, dtype=np.float32),
        np.asarray(masks, dtype=bool),
        np.asarray(targets, dtype=np.float32),
    )


def _alias_report(observations, masks, targets):
    groups: dict[tuple[bytes, bytes], list[int]] = {}
    for index, (observation, mask) in enumerate(
        zip(observations, masks, strict=True)
    ):
        groups.setdefault((observation.tobytes(), mask.tobytes()), []).append(index)
    conflicts = []
    for indices in groups.values():
        if len(indices) < 2:
            continue
        rows = targets[indices]
        max_l1 = max(
            float(np.abs(rows[left] - rows[right]).sum())
            for left in range(len(rows))
            for right in range(left + 1, len(rows))
        )
        if max_l1 > 1.0e-6:
            conflicts.append(
                {"size": len(indices), "max_target_l1": max_l1, "indices": indices}
            )
    conflicts.sort(key=lambda record: record["max_target_l1"], reverse=True)
    return {
        "rows": len(observations),
        "unique_observation_masks": len(groups),
        "duplicate_groups": sum(len(indices) > 1 for indices in groups.values()),
        "conflicting_groups": len(conflicts),
        "max_conflicting_target_l1": (
            conflicts[0]["max_target_l1"] if conflicts else 0.0
        ),
        "top_conflicts": conflicts[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reduced CFR policy fit audit")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--action-mode", choices=REDUCED_ACTION_MODES, default=None)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--cfr-iterations", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks-per-level", type=int, default=1)
    parser.add_argument("--policy-embedding", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.eval_every <= 0:
        raise ValueError("training dimensions must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    action_mode = args.action_mode or config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    cfr = tree.solve_cfr_plus(args.cfr_iterations)
    observations, masks, targets = _canonical_dataset(tree, cfr.strategy)
    aliases = _alias_report(observations, masks, targets)

    device = torch.device(args.device)
    network_kwargs = {
        "channels": args.channels,
        "blocks_per_level": args.blocks_per_level,
        "policy_embedding": args.policy_embedding,
    }
    network = RNaDPolicyValueNet(cfg, **network_kwargs).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
    observation_tensor = torch.as_tensor(observations, device=device)
    mask_tensor = torch.as_tensor(
        masks.reshape(len(masks), cfg.num_cells, cfg.num_cells), device=device
    )
    target_tensor = torch.as_tensor(targets, device=device)
    target_entropy = float(
        -(
            target_tensor
            * target_tensor.clamp_min(1.0e-12).log()
        ).sum(dim=1).mean().cpu()
    )
    rng = np.random.default_rng(args.seed)
    history = []
    started = time.perf_counter()

    def evaluate(step: int) -> None:
        network.eval()
        with torch.no_grad():
            output = network(observation_tensor)
            _source, _destination, joint = factorized_policy_components(
                output, mask_tensor
            )
            cross_entropy = float(
                -(
                    target_tensor * joint.clamp_min(1.0e-12).log()
                ).sum(dim=1).mean().cpu()
            )
        provider = RNaDProbabilityProvider(network, cfg, device=str(device))
        fitted = tree.strategy_from_provider(provider)
        report = {
            "step": step,
            "cross_entropy": cross_entropy,
            "target_entropy": target_entropy,
            "policy_kl": max(cross_entropy - target_entropy, 0.0),
            **tree.exploitability(fitted).as_dict(),
            "outcomes": tree.outcome_probabilities(fitted),
        }
        history.append(report)
        print(json.dumps(report, sort_keys=True), flush=True)

    evaluate(0)
    for step in range(1, args.steps + 1):
        indices = rng.integers(0, len(observations), size=args.batch_size)
        index_tensor = torch.as_tensor(indices, device=device)
        output = network(observation_tensor[index_tensor])
        _source, _destination, joint = factorized_policy_components(
            output, mask_tensor[index_tensor]
        )
        target = target_tensor[index_tensor]
        loss = -(target * joint.clamp_min(1.0e-12).log()).sum(dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 100.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            evaluate(step)

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "policy.pt"
    torch.save(
        {
            "format": "rnad-v4-policy-distill-v1",
            "network_kwargs": network_kwargs,
            "network": network.state_dict(),
            "source": "exact reduced-game CFR+ diagnostic",
            "seed": args.seed,
        },
        checkpoint,
    )
    result = {
        "format": "reduced-cfr-policy-distill-v1",
        "config": str(Path(args.config).resolve()),
        "action_mode": action_mode,
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "cfr_iterations": args.cfr_iterations,
        "network_kwargs": network_kwargs,
        "parameters": sum(parameter.numel() for parameter in network.parameters()),
        "tree": tree.stats(),
        "aliases": aliases,
        "cfr": {
            **tree.exploitability(cfr.strategy).as_dict(),
            "outcomes": tree.outcome_probabilities(cfr.strategy),
        },
        "history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoint": str(checkpoint.resolve()),
    }
    (output_dir / "report.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
