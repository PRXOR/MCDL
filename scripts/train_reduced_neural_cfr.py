"""Train an auditable full-tree Neural CFR agent on the reduced Junqi game."""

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
from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import REDUCED_ACTION_MODES, ReducedJunqiTree
from junqi.train.reduced_neural_cfr import (
    LinearCFRMemory,
    build_canonical_dataset,
    gather_action_scores,
    regret_matching_rows,
    rows_to_strategy,
    strategy_to_rows,
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _network_kwargs(args: argparse.Namespace) -> dict[str, int]:
    return {
        "channels": args.channels,
        "blocks_per_level": args.blocks_per_level,
        "policy_embedding": args.policy_embedding,
    }


def _normalize_regret_targets(targets: np.ndarray, mode: str) -> np.ndarray:
    if mode == "raw":
        return targets.astype(np.float32)
    if mode != "per_infoset_max_abs":
        raise ValueError(f"unknown regret target normalization: {mode}")
    scale = np.max(np.abs(targets), axis=1, keepdims=True)
    return np.divide(
        targets,
        scale,
        out=np.zeros_like(targets),
        where=scale > 1.0e-12,
    ).astype(np.float32)


@torch.no_grad()
def _predict_advantages(
    network: RNaDPolicyValueNet,
    observations: torch.Tensor,
    action_indices: torch.Tensor,
    action_valid: torch.Tensor,
    *,
    batch_size: int,
) -> np.ndarray:
    network.eval()
    rows = []
    for start in range(0, len(observations), batch_size):
        stop = min(start + batch_size, len(observations))
        output = network(observations[start:stop])
        scores = gather_action_scores(
            output,
            action_indices[start:stop],
            action_valid[start:stop],
        )
        rows.append(scores.cpu().numpy())
    return np.concatenate(rows, axis=0).astype(np.float64)


def _fit_advantage_network(
    network: RNaDPolicyValueNet,
    optimizer: torch.optim.Optimizer,
    observations: torch.Tensor,
    action_indices: torch.Tensor,
    action_valid: torch.Tensor,
    targets: np.ndarray,
    *,
    steps: int,
    batch_size: int,
    rng: np.random.Generator,
    gradient_clip: float,
) -> None:
    target_tensor = torch.as_tensor(targets, device=observations.device)
    network.train()
    for _step in range(steps):
        if batch_size >= len(observations):
            index_tensor = torch.arange(
                len(observations), device=observations.device
            )
        else:
            indices = rng.integers(0, len(observations), size=batch_size)
            index_tensor = torch.as_tensor(indices, device=observations.device)
        valid = action_valid[index_tensor]
        output = network(observations[index_tensor])
        predicted = gather_action_scores(
            output, action_indices[index_tensor], valid
        )
        squared = (predicted - target_tensor[index_tensor]).square() * valid
        loss = (squared.sum(dim=1) / valid.sum(dim=1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), gradient_clip)
        optimizer.step()


def _advantage_fit_report(
    predicted: np.ndarray,
    targets: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    selected = valid.astype(bool)
    residual = predicted[selected] - targets[selected]
    active = selected & (np.abs(targets) > 1.0e-8)
    sign_accuracy = (
        float(np.mean(np.sign(predicted[active]) == np.sign(targets[active])))
        if np.any(active)
        else 1.0
    )
    return {
        "mse": float(np.mean(np.square(residual))),
        "mae": float(np.mean(np.abs(residual))),
        "max_abs_error": float(np.max(np.abs(residual))),
        "nonzero_sign_accuracy": sign_accuracy,
    }


def _policy_fit_report(
    network: RNaDPolicyValueNet,
    observations: torch.Tensor,
    conditional_masks: torch.Tensor,
    action_indices: torch.Tensor,
    action_valid: torch.Tensor,
    target_rows: torch.Tensor,
    row_weights: torch.Tensor,
) -> dict[str, float]:
    network.eval()
    with torch.no_grad():
        output = network(observations)
        _source, _destination, joint = factorized_policy_components(
            output, conditional_masks
        )
        selected = joint.gather(1, action_indices)
        cross_entropy_rows = -(
            target_rows * selected.clamp_min(1.0e-12).log() * action_valid
        ).sum(dim=1)
        entropy_rows = -(
            target_rows * target_rows.clamp_min(1.0e-12).log() * action_valid
        ).sum(dim=1)
        normalized_weights = row_weights / row_weights.sum().clamp_min(1.0e-12)
        weighted_cross_entropy = (normalized_weights * cross_entropy_rows).sum()
        weighted_entropy = (normalized_weights * entropy_rows).sum()
        unweighted_cross_entropy = cross_entropy_rows.mean()
        unweighted_entropy = entropy_rows.mean()
    return {
        "weighted_cross_entropy": float(weighted_cross_entropy.cpu()),
        "weighted_target_entropy": float(weighted_entropy.cpu()),
        "weighted_policy_kl": float(
            (weighted_cross_entropy - weighted_entropy).clamp_min(0.0).cpu()
        ),
        "unweighted_cross_entropy": float(unweighted_cross_entropy.cpu()),
        "unweighted_target_entropy": float(unweighted_entropy.cpu()),
        "unweighted_policy_kl": float(
            (unweighted_cross_entropy - unweighted_entropy).clamp_min(0.0).cpu()
        ),
    }


def _fit_average_policy(
    network: RNaDPolicyValueNet,
    optimizer: torch.optim.Optimizer,
    observations: torch.Tensor,
    conditional_masks: torch.Tensor,
    action_indices: torch.Tensor,
    action_valid: torch.Tensor,
    target_rows: np.ndarray,
    row_weights: np.ndarray,
    *,
    steps: int,
    batch_size: int,
    eval_every: int,
    rng: np.random.Generator,
    gradient_clip: float,
) -> list[dict[str, float]]:
    target_tensor = torch.as_tensor(
        target_rows.astype(np.float32), device=observations.device
    )
    weight_tensor = torch.as_tensor(
        row_weights.astype(np.float32), device=observations.device
    )
    probabilities = np.maximum(row_weights, 0.0)
    if probabilities.sum() <= 0.0:
        raise RuntimeError("average-strategy memory has no positive weight")
    probabilities /= probabilities.sum()
    history = []

    def evaluate(step: int) -> None:
        history.append(
            {
                "step": step,
                **_policy_fit_report(
                    network,
                    observations,
                    conditional_masks,
                    action_indices,
                    action_valid,
                    target_tensor,
                    weight_tensor,
                ),
            }
        )
        print(json.dumps({"phase": "policy_fit", **history[-1]}, sort_keys=True))

    evaluate(0)
    network.train()
    for step in range(1, steps + 1):
        indices = rng.choice(
            len(observations), size=batch_size, replace=True, p=probabilities
        )
        index_tensor = torch.as_tensor(indices, device=observations.device)
        output = network(observations[index_tensor])
        _source, _destination, joint = factorized_policy_components(
            output, conditional_masks[index_tensor]
        )
        selected = joint.gather(1, action_indices[index_tensor])
        target = target_tensor[index_tensor]
        valid = action_valid[index_tensor]
        loss = -(target * selected.clamp_min(1.0e-12).log() * valid).sum(
            dim=1
        ).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), gradient_clip)
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            evaluate(step)
            network.train()
    return history


def _strategy_report(tree: ReducedJunqiTree, strategy) -> dict:
    return {
        **tree.exploitability(strategy).as_dict(),
        "outcomes": tree.outcome_probabilities(strategy),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exact full-tree Neural CFR on reduced imperfect-information Junqi"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--action-mode", choices=REDUCED_ACTION_MODES, default=None)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--advantage-steps", type=int, default=25)
    parser.add_argument("--policy-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--advantage-batch-size", type=int, default=0)
    parser.add_argument("--advantage-learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--policy-learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=100.0)
    parser.add_argument("--regret-scale", type=float, default=0.0)
    parser.add_argument("--averaging-delay", type=int, default=0)
    parser.add_argument(
        "--regret-target-normalization",
        choices=("raw", "per_infoset_max_abs"),
        default="raw",
    )
    parser.add_argument(
        "--advantage-reinitialize-each-iteration", action="store_true"
    )
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--policy-eval-every", type=int, default=250)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks-per-level", type=int, default=1)
    parser.add_argument("--policy-embedding", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    positive = (
        args.iterations,
        args.advantage_steps,
        args.policy_steps,
        args.batch_size,
        args.eval_every,
        args.policy_eval_every,
        args.gradient_clip,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("training dimensions must be positive")
    if args.advantage_learning_rate <= 0.0 or args.policy_learning_rate <= 0.0:
        raise ValueError("learning rates must be positive")
    if args.regret_scale < 0.0:
        raise ValueError("regret scale cannot be negative")
    if args.advantage_batch_size < 0 or args.averaging_delay < 0:
        raise ValueError("batch size and averaging delay cannot be negative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    _seed_everything(args.seed)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.jsonl"
    progress_path.write_text("", encoding="utf-8")
    started = time.perf_counter()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    action_mode = args.action_mode or config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    dataset = build_canonical_dataset(tree)
    regret_scale = args.regret_scale or float(len(tree.root_nodes))
    device = torch.device(args.device)
    observations = torch.as_tensor(dataset.observations, device=device)
    conditional_masks = torch.as_tensor(
        dataset.legal_masks.reshape(
            len(dataset.legal_masks), cfg.num_cells, cfg.num_cells
        ),
        device=device,
    )
    action_indices = torch.as_tensor(dataset.action_indices, device=device)
    action_valid = torch.as_tensor(dataset.action_valid, device=device)

    network_kwargs = _network_kwargs(args)
    advantage_network = None
    advantage_optimizer = None
    memory = LinearCFRMemory(
        dataset.action_counts, averaging_delay=args.averaging_delay
    )
    advantage_batch_size = args.advantage_batch_size or args.batch_size
    current = tree.uniform_strategy()
    cfr_history = []

    def record_cfr(iteration: int, predicted, normalized_targets) -> None:
        exact_regret_rows = regret_matching_rows(
            normalized_targets, dataset.action_valid
        )
        exact_regret_strategy = rows_to_strategy(
            exact_regret_rows, dataset.action_counts
        )
        average_strategy = memory.average_strategy(current)
        entry = {
            "iteration": iteration,
            "advantage_fit": _advantage_fit_report(
                predicted, normalized_targets, dataset.action_valid
            ),
            "network_current": _strategy_report(tree, current),
            "exact_memory_regret_matching": _strategy_report(
                tree, exact_regret_strategy
            ),
            "memory_average": _strategy_report(tree, average_strategy),
            "advantage_samples": memory.advantage_samples,
            "strategy_samples": memory.strategy_samples,
        }
        cfr_history.append(entry)
        line = json.dumps({"phase": "neural_cfr", **entry}, sort_keys=True)
        print(line, flush=True)
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    for iteration in range(1, args.iterations + 1):
        counterfactual = tree.counterfactual_regret_deltas(current)
        memory.add(
            iteration,
            current,
            counterfactual,
            regret_scale=regret_scale,
        )
        raw_targets = memory.advantage_targets()
        normalized_targets = _normalize_regret_targets(
            raw_targets, args.regret_target_normalization
        )
        if advantage_network is None or args.advantage_reinitialize_each_iteration:
            advantage_network = RNaDPolicyValueNet(cfg, **network_kwargs).to(device)
            advantage_optimizer = torch.optim.Adam(
                advantage_network.parameters(), lr=args.advantage_learning_rate
            )
        assert advantage_optimizer is not None
        _fit_advantage_network(
            advantage_network,
            advantage_optimizer,
            observations,
            action_indices,
            action_valid,
            normalized_targets,
            steps=args.advantage_steps,
            batch_size=advantage_batch_size,
            rng=rng,
            gradient_clip=args.gradient_clip,
        )
        predicted = _predict_advantages(
            advantage_network,
            observations,
            action_indices,
            action_valid,
            batch_size=args.batch_size,
        )
        current_rows = regret_matching_rows(predicted, dataset.action_valid)
        current = rows_to_strategy(current_rows, dataset.action_counts)
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            record_cfr(iteration, predicted, normalized_targets)

    average_strategy = memory.average_strategy(current)
    average_rows = strategy_to_rows(average_strategy, dataset.action_counts)
    policy_network = RNaDPolicyValueNet(cfg, **network_kwargs).to(device)
    policy_optimizer = torch.optim.Adam(
        policy_network.parameters(), lr=args.policy_learning_rate
    )
    policy_history = _fit_average_policy(
        policy_network,
        policy_optimizer,
        observations,
        conditional_masks,
        action_indices,
        action_valid,
        average_rows,
        memory.average_strategy_weights,
        steps=args.policy_steps,
        batch_size=args.batch_size,
        eval_every=args.policy_eval_every,
        rng=rng,
        gradient_clip=args.gradient_clip,
    )
    provider = RNaDProbabilityProvider(policy_network, cfg, device=str(device))
    deployed_strategy = tree.strategy_from_provider(provider)

    policy_checkpoint = output_dir / "policy.pt"
    advantage_checkpoint = output_dir / "advantage.pt"
    torch.save(
        {
            "format": "rnad-v4-policy-distill-v1",
            "network_kwargs": network_kwargs,
            "network": policy_network.state_dict(),
            "source": "reduced full-tree Neural CFR average-strategy memory",
            "seed": args.seed,
            "algorithm": "linear-weighted exact-counterfactual Neural CFR",
        },
        policy_checkpoint,
    )
    torch.save(
        {
            "format": "reduced-neural-cfr-advantage-v1",
            "network_kwargs": network_kwargs,
            "network": advantage_network.state_dict(),
            "seed": args.seed,
            "iterations": args.iterations,
            "regret_scale": regret_scale,
            "regret_target_normalization": args.regret_target_normalization,
            "reinitialize_each_iteration": (
                args.advantage_reinitialize_each_iteration
            ),
        },
        advantage_checkpoint,
    )
    np.savez_compressed(
        output_dir / "memory_targets.npz",
        advantage_targets=memory.advantage_targets(),
        advantage_weights=memory.advantage_weights,
        average_strategy=average_rows,
        average_strategy_weights=memory.average_strategy_weights,
        action_indices=dataset.action_indices,
        action_valid=dataset.action_valid,
    )

    tabular_cfr = tree.solve_cfr_plus(args.iterations)
    result = {
        "format": "reduced-full-tree-neural-cfr-v1",
        "config": str(Path(args.config).resolve()),
        "action_mode": action_mode,
        "seed": args.seed,
        "device": str(device),
        "iterations": args.iterations,
        "advantage_steps_per_iteration": args.advantage_steps,
        "policy_steps": args.policy_steps,
        "batch_size": args.batch_size,
        "advantage_batch_size": advantage_batch_size,
        "advantage_learning_rate": args.advantage_learning_rate,
        "policy_learning_rate": args.policy_learning_rate,
        "regret_scale": regret_scale,
        "regret_target_normalization": args.regret_target_normalization,
        "advantage_reinitialize_each_iteration": (
            args.advantage_reinitialize_each_iteration
        ),
        "averaging_delay": args.averaging_delay,
        "network_kwargs": network_kwargs,
        "parameters_per_network": sum(
            parameter.numel() for parameter in policy_network.parameters()
        ),
        "tree": tree.stats(),
        "label_contract": {
            "counterfactual_source": "exact current-policy full-tree traversal",
            "uses_final_cfr_policy_labels": False,
            "advantage_network_update": (
                "reinitialize each iteration"
                if args.advantage_reinitialize_each_iteration
                else "warm start"
            ),
            "advantage_weight": "iteration",
            "average_strategy_weight": (
                "max(iteration - averaging_delay, 0) * acting-player reach"
            ),
        },
        "memory": {
            "advantage_samples": memory.advantage_samples,
            "strategy_samples": memory.strategy_samples,
            "positive_average_weight_infosets": int(
                np.count_nonzero(memory.average_strategy_weights > 0.0)
            ),
        },
        "cfr_history": cfr_history,
        "final": {
            "memory_average": _strategy_report(tree, average_strategy),
            "deployed_policy": _strategy_report(tree, deployed_strategy),
            "tabular_cfr_plus_same_iterations": _strategy_report(
                tree, tabular_cfr.strategy
            ),
            "policy_fit": policy_history[-1],
        },
        "policy_history": policy_history,
        "elapsed_seconds": time.perf_counter() - started,
        "policy_checkpoint": str(policy_checkpoint.resolve()),
        "advantage_checkpoint": str(advantage_checkpoint.resolve()),
    }
    (output_dir / "report.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"phase": "final", **result["final"]}, sort_keys=True))


if __name__ == "__main__":
    main()
