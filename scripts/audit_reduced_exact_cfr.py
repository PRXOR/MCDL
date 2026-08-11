"""Solve and seal an exact CFR+ control for a reduced Junqi game."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import REDUCED_ACTION_MODES, ReducedJunqiTree


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strategy_arrays(tree: ReducedJunqiTree, strategy):
    width = max(len(info.actions) for info in tree.infosets)
    actions = np.full((len(tree.infosets), width), -1, dtype=np.int32)
    probabilities = np.zeros((len(tree.infosets), width), dtype=np.float64)
    action_counts = np.empty(len(tree.infosets), dtype=np.int32)
    players = np.empty(len(tree.infosets), dtype=np.int8)
    depths = np.empty(len(tree.infosets), dtype=np.int16)
    for infoset_id, info in enumerate(tree.infosets):
        count = len(info.actions)
        actions[infoset_id, :count] = info.actions
        probabilities[infoset_id, :count] = strategy[infoset_id]
        action_counts[infoset_id] = count
        players[infoset_id] = info.player
        depths[infoset_id] = info.depth
    return actions, probabilities, action_counts, players, depths


def _profile(tree: ReducedJunqiTree, strategy) -> dict[str, object]:
    return {
        **tree.exploitability(strategy).as_dict(),
        "outcomes": tree.outcome_probabilities(strategy),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exact full-tree CFR+ audit for reduced Junqi"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--action-mode", choices=REDUCED_ACTION_MODES, default=None)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--report-every", type=int, default=10)
    args = parser.parse_args()
    if args.iterations <= 0 or args.report_every <= 0:
        raise ValueError("iteration settings must be positive")

    config_path = Path(args.config).resolve()
    output_path = Path(args.out).resolve()
    source_path = Path("junqi/game/reduced_benchmark.py").resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)
    cfg = game_config_from_dict(raw_config["game"])
    action_mode = args.action_mode or raw_config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )

    started = time.perf_counter()
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    tree_seconds = time.perf_counter() - started
    uniform = tree.uniform_strategy()
    uniform_profile = _profile(tree, uniform)
    print(
        json.dumps(
            {"phase": "uniform", "tree": tree.stats(), **uniform_profile},
            sort_keys=True,
        ),
        flush=True,
    )

    solve_started = time.perf_counter()
    result = tree.solve_cfr_plus(
        args.iterations,
        report_every=args.report_every,
    )
    solve_seconds = time.perf_counter() - solve_started
    for checkpoint in result.checkpoints:
        print(json.dumps({"phase": "cfr", **checkpoint}, sort_keys=True), flush=True)

    final_profile = _profile(tree, result.strategy)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    strategy_path = output_path.with_suffix(".strategy.npz")
    actions, probabilities, action_counts, players, depths = _strategy_arrays(
        tree, result.strategy
    )
    np.savez_compressed(
        strategy_path,
        actions=actions,
        probabilities=probabilities,
        action_counts=action_counts,
        players=players,
        depths=depths,
    )
    report = {
        "format": "reduced-exact-cfr-audit-v1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "source": str(source_path),
        "source_sha256": _sha256(source_path),
        "action_mode": action_mode,
        "iterations": args.iterations,
        "report_every": args.report_every,
        "tree": tree.stats(),
        "uniform": uniform_profile,
        "checkpoints": result.checkpoints,
        "final": final_profile,
        "tree_seconds": tree_seconds,
        "solve_seconds": solve_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "strategy": str(strategy_path),
        "strategy_sha256": _sha256(strategy_path),
    }
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"phase": "final", **final_profile}, sort_keys=True))


if __name__ == "__main__":
    main()
