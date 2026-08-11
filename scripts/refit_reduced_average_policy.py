"""Fit a deployment policy to an immutable reduced-game strategy memory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.rnad_network import RNaDPolicyValueNet, RNaDProbabilityProvider
from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import ReducedJunqiTree
from junqi.train.reduced_neural_cfr import build_canonical_dataset, rows_to_strategy
from scripts.train_reduced_neural_cfr import (
    _fit_average_policy,
    _seed_everything,
    _strategy_report,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_initial_network_kwargs(saved: dict, expected: dict) -> None:
    actual = saved.get("network_kwargs")
    if actual != expected:
        raise ValueError(
            f"initial policy network mismatch: saved={actual}, expected={expected}"
        )
    if "network" not in saved:
        raise ValueError("initial policy checkpoint has no network state")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refit an immutable reduced Neural CFR average strategy"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--memory-targets", required=True)
    parser.add_argument("--source-report", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-key", default="average_strategy")
    parser.add_argument("--weight-key", default="average_strategy_weights")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=100.0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks-per-level", type=int, default=1)
    parser.add_argument("--policy-embedding", type=int, default=16)
    parser.add_argument("--initialize-policy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    positive = (
        args.steps,
        args.batch_size,
        args.learning_rate,
        args.gradient_clip,
        args.eval_every,
        args.channels,
        args.blocks_per_level,
        args.policy_embedding,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("refit dimensions must be positive")
    if args.deterministic:
        if args.device.startswith("cuda"):
            workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            if workspace not in {":4096:8", ":16:8"}:
                raise ValueError("invalid deterministic cuBLAS workspace")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    _seed_everything(args.seed)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"

    config_path = Path(args.config).resolve()
    targets_path = Path(args.memory_targets).resolve()
    source_report_path = Path(args.source_report).resolve()
    output_dir = Path(args.out_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)
    cfg = game_config_from_dict(raw_config["game"])
    action_mode = raw_config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))

    started = time.perf_counter()
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    dataset = build_canonical_dataset(tree)
    targets = np.load(targets_path)
    if args.target_key not in targets.files or args.weight_key not in targets.files:
        raise ValueError("requested policy target or weight is absent from artifact")
    target_rows = np.asarray(targets[args.target_key], dtype=np.float64)
    row_weights = np.asarray(targets[args.weight_key], dtype=np.float64)
    np.testing.assert_array_equal(targets["action_indices"], dataset.action_indices)
    np.testing.assert_array_equal(targets["action_valid"], dataset.action_valid)
    if tree.stats() != source_report["tree"]:
        raise ValueError("source report tree does not match refit tree")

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
    network_kwargs = {
        "channels": args.channels,
        "blocks_per_level": args.blocks_per_level,
        "policy_embedding": args.policy_embedding,
    }
    network = RNaDPolicyValueNet(cfg, **network_kwargs).to(device)
    initialization = None
    if args.initialize_policy is not None:
        initial_path = Path(args.initialize_policy).resolve()
        initial_state = torch.load(initial_path, map_location=device, weights_only=False)
        _validate_initial_network_kwargs(initial_state, network_kwargs)
        network.load_state_dict(initial_state["network"])
        initialization = {
            "checkpoint": str(initial_path),
            "checkpoint_sha256": _sha256(initial_path),
        }
    optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
    rng = np.random.default_rng(args.seed)
    history = _fit_average_policy(
        network,
        optimizer,
        observations,
        conditional_masks,
        action_indices,
        action_valid,
        target_rows,
        row_weights,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        rng=rng,
        gradient_clip=args.gradient_clip,
    )

    provider = RNaDProbabilityProvider(network, cfg, device=str(device))
    deployed = tree.strategy_from_provider(provider)
    action_counts = dataset.action_valid.sum(axis=1)
    memory = rows_to_strategy(target_rows, action_counts)
    checkpoint_path = output_dir / "policy.pt"
    torch.save(
        {
            "format": "rnad-v4-policy-distill-v1",
            "network_kwargs": network_kwargs,
            "network": network.state_dict(),
            "source": "immutable reduced external-sampling policy target refit",
            "target_key": args.target_key,
            "weight_key": args.weight_key,
            "seed": args.seed,
            "initialized_from": initialization,
        },
        checkpoint_path,
    )
    memory_profile = _strategy_report(tree, memory)
    deployed_profile = _strategy_report(tree, deployed)
    report = {
        "format": "reduced-average-policy-refit-v1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "memory_targets": str(targets_path),
        "memory_targets_sha256": _sha256(targets_path),
        "source_report": str(source_report_path),
        "source_report_sha256": _sha256(source_report_path),
        "target_key": args.target_key,
        "weight_key": args.weight_key,
        "tree": tree.stats(),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "gradient_clip": args.gradient_clip,
        "eval_every": args.eval_every,
        "seed": args.seed,
        "device": args.device,
        "deterministic": args.deterministic,
        "cublas_workspace_config": (
            os.environ.get("CUBLAS_WORKSPACE_CONFIG") if args.deterministic else None
        ),
        "network_kwargs": network_kwargs,
        "initialized_from": initialization,
        "parameters": sum(parameter.numel() for parameter in network.parameters()),
        "history": history,
        "memory_average": memory_profile,
        "target_strategy": memory_profile,
        "deployed_policy": deployed_profile,
        "absolute_deployment_delta": abs(
            float(deployed_profile["exploitability"])
            - float(memory_profile["exploitability"])
        ),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"phase": "final", **report}, sort_keys=True))


if __name__ == "__main__":
    main()
