"""Evaluate multiple RLlib checkpoints across multiple seeds.

Default metric is the current project metric:

    combined = 0.5 * vs_heuristic_score + 0.5 * vs_oracle_score
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import pickle
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.game.config import game_config_from_dict
from junqi.train.evaluate import evaluate
from junqi.train.rllib_mask import register_action_mask_model
from junqi.train.train import resolve_device
from junqi.train.sb3_env import make_sb3_opponent
from scripts.eval_rllib_policy import RLlibAgentAdapter, make_env_creator


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def make_anchor(name: str, seed: int):
    if name == "heuristic":
        return HeuristicAgent(seed=seed + 12)
    if name == "oracle":
        return OracleExpertAgent(seed=seed + 13)
    return make_sb3_opponent(name, seed=seed + 100)


def _row_has_scores(row: dict, anchors: list[str]) -> bool:
    return all(f"vs_{anchor}_score" in row for anchor in anchors)


def _row_key(row: dict) -> tuple:
    return (
        row.get("name"),
        row.get("checkpoint"),
        int(row.get("seed")),
        int(row.get("games")),
    )


def _chunk_key(row: dict) -> tuple:
    return (
        row.get("name"),
        row.get("checkpoint"),
        int(row.get("seed")),
        int(row.get("total_games")),
        int(row.get("chunk_start")),
        int(row.get("games")),
    )


def _load_existing_rows(path: Path, anchors: list[str]) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("row_type", "complete") == "complete" and _row_has_scores(row, anchors):
                rows.append(row)
    return rows


def _load_existing_chunk_rows(path: Path, anchors: list[str]) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("row_type") == "chunk" and _row_has_scores(row, anchors):
                rows.append(row)
    return rows


def _chunk_ranges(total_games: int, games_per_chunk: int) -> list[tuple[int, int]]:
    if total_games <= 0:
        return []
    chunk_size = max(1, int(games_per_chunk))
    return [(start, min(chunk_size, total_games - start)) for start in range(0, total_games, chunk_size)]


def _aggregate_chunks_for_row(
    *,
    name: str,
    checkpoint: str,
    seed: int,
    total_games: int,
    chunks: list[dict],
    anchors: list[str],
    hard_anchors: list[str],
    device: str,
    games_per_chunk: int,
) -> dict | None:
    expected_ranges = _chunk_ranges(total_games, games_per_chunk)
    by_start: dict[int, dict] = {}
    for chunk in chunks:
        by_start[int(chunk["chunk_start"])] = chunk
    if not expected_ranges:
        return None
    if any(start not in by_start or int(by_start[start]["games"]) != size for start, size in expected_ranges):
        return None
    ordered_chunks = [by_start[start] for start, _ in expected_ranges]
    row = {
        "row_type": "complete",
        "name": name,
        "checkpoint": checkpoint,
        "seed": seed,
        "games": total_games,
        "device": device,
        "chunked": True,
        "games_per_chunk": int(games_per_chunk),
    }
    anchor_scores: list[float] = []
    for anchor in anchors:
        key = f"vs_{anchor}"
        wins = sum(int(chunk[f"{key}_win"]) for chunk in ordered_chunks)
        losses = sum(int(chunk[f"{key}_loss"]) for chunk in ordered_chunks)
        draws = sum(int(chunk[f"{key}_draw"]) for chunk in ordered_chunks)
        row[f"{key}_win"] = wins
        row[f"{key}_loss"] = losses
        row[f"{key}_draw"] = draws
        row[f"{key}_score"] = (wins + 0.5 * draws) / float(total_games)
        anchor_scores.append(row[f"{key}_score"])
    hard_scores: list[float] = []
    for anchor in hard_anchors:
        key = f"vs_{anchor}"
        wins = sum(int(chunk[f"{key}_win"]) for chunk in ordered_chunks)
        losses = sum(int(chunk[f"{key}_loss"]) for chunk in ordered_chunks)
        draws = sum(int(chunk[f"{key}_draw"]) for chunk in ordered_chunks)
        row[f"{key}_win"] = wins
        row[f"{key}_loss"] = losses
        row[f"{key}_draw"] = draws
        row[f"{key}_score"] = (wins + 0.5 * draws) / float(total_games)
        hard_scores.append(row[f"{key}_score"])
    if "vs_heuristic_score" in row and "vs_oracle_score" in row:
        row["combined_score"] = 0.5 * (row["vs_heuristic_score"] + row["vs_oracle_score"])
    else:
        row["combined_score"] = float(np.mean(anchor_scores)) if anchor_scores else 0.0
    if hard_scores:
        row["hard_score"] = float(np.mean(hard_scores))
    return row


def _load_policy_weights_from_checkpoint(path: str | Path, policy_id: str = "default_policy") -> dict:
    checkpoint = Path(path)
    candidates = [
        checkpoint / "policies" / policy_id / "policy_state.pkl",
        checkpoint / "policy_state.pkl",
    ]
    for state_path in candidates:
        if state_path.exists():
            with open(state_path, "rb") as f:
                state = pickle.load(f)
            weights = state.get("weights")
            if not isinstance(weights, dict):
                raise ValueError(f"checkpoint policy state has no weights dict: {state_path}")
            return {policy_id: weights}
    raise FileNotFoundError(f"could not find policy_state.pkl under {checkpoint}")


def _load_run_args(checkpoint: str | Path) -> dict | None:
    checkpoint = Path(checkpoint)
    candidates = [checkpoint / "run_args.yaml", checkpoint.parent / "run_args.yaml"]
    for path in candidates:
        if path.exists():
            with open(path, "r", encoding="utf-8-sig") as f:
                return yaml.safe_load(f) or {}
    return None


def _build_lightweight_algo(
    *,
    checkpoint: str,
    env_name: str,
    env_config: dict,
    game_cfg,
    action_mask: bool,
    resolved_device: str,
):
    from ray.rllib.algorithms.ppo import PPOConfig

    run_args = _load_run_args(checkpoint) or {}
    config = PPOConfig()
    api_stack = getattr(config, "api_stack", None)
    if api_stack is not None:
        try:
            updated = config.api_stack(
                enable_rl_module_and_learner=False,
                enable_env_runner_and_connector_v2=False,
            )
            if updated is not None:
                config = updated
        except TypeError:
            pass
    config = config.environment(env=env_name, env_config=env_config)
    config = config.framework("torch")
    rollouts = getattr(config, "rollouts", None)
    if rollouts is not None:
        try:
            updated = config.rollouts(num_rollout_workers=0)
            if updated is not None:
                config = updated
        except (TypeError, ValueError):
            updated = config.env_runners(num_env_runners=0)
            if updated is not None:
                config = updated
    resources = getattr(config, "resources", None)
    if resources is not None:
        updated = config.resources(num_gpus=1 if resolved_device == "cuda" else 0)
        if updated is not None:
            config = updated
    updated = config.training(
        lr=float(run_args.get("learning_rate", 1e-4)),
        gamma=float(run_args.get("gamma", 1.0)),
        entropy_coeff=float(run_args.get("entropy_coeff", 0.0)),
        train_batch_size=int(run_args.get("train_batch_size", 2048)),
        minibatch_size=int(run_args.get("minibatch_size", 256)),
        num_epochs=int(run_args.get("num_epochs", 1)),
    )
    if updated is not None:
        config = updated

    if action_mask:
        experimental = getattr(config, "experimental", None)
        if experimental is not None:
            try:
                updated = config.experimental(_disable_preprocessor_api=True)
                if updated is not None:
                    config = updated
            except TypeError:
                pass
        model_config = {}
        fcnet_hiddens = run_args.get("fcnet_hiddens")
        if fcnet_hiddens:
            model_config["fcnet_hiddens"] = [int(v) for v in fcnet_hiddens]
            model_config["fcnet_activation"] = run_args.get("fcnet_activation", "relu")
        custom_model_config = {}
        if run_args.get("masked_transformer"):
            custom_model_config = {
                "use_transformer": True,
                "height": game_cfg.height,
                "width": game_cfg.width,
                "hidden": int(run_args.get("transformer_hidden", 128)),
                "heads": int(run_args.get("transformer_heads", 4)),
                "layers": int(run_args.get("transformer_layers", 2)),
                "ff_hidden": int(run_args.get("transformer_ff_hidden", 512)),
                "dropout": float(run_args.get("transformer_dropout", 0.0)),
            }
        elif run_args.get("masked_residual_mlp"):
            custom_model_config = {
                "use_residual_mlp": True,
                "hidden": int(run_args.get("residual_hidden", 1024)),
                "blocks": int(run_args.get("residual_blocks", 4)),
                "dropout": float(run_args.get("residual_dropout", 0.0)),
            }
        elif run_args.get("masked_resnet"):
            custom_model_config = {
                "use_resnet": True,
                "height": game_cfg.height,
                "width": game_cfg.width,
                "channels": int(run_args.get("resnet_channels", 224)),
                "blocks": int(run_args.get("resnet_blocks", 10)),
                "head_dim": int(run_args.get("resnet_head_dim", 224)),
                "dropout": float(run_args.get("resnet_dropout", 0.0)),
            }
        elif run_args.get("masked_cnn"):
            custom_model_config = {
                "use_cnn": True,
                "height": game_cfg.height,
                "width": game_cfg.width,
                "channels": int(run_args.get("cnn_channels", 64)),
                "hidden": int(run_args.get("cnn_hidden", 128)),
            }
        if run_args.get("privileged_critic"):
            custom_model_config.update({
                "use_privileged_critic": True,
                "privileged_critic_hiddens": [
                    int(v) for v in run_args.get("privileged_critic_hiddens", [512, 256])
                ],
            })
        if custom_model_config:
            model_config["custom_model"] = "junqi_action_mask_model"
            model_config["custom_model_config"] = custom_model_config
        elif action_mask:
            model_config["custom_model"] = "junqi_action_mask_model"
            model_config["custom_model_config"] = {}
        updated = config.training(model=model_config)
        if updated is not None:
            config = updated

    build_algo = getattr(config, "build_algo", None)
    algo = build_algo() if build_algo is not None else config.build()
    algo.set_weights(_load_policy_weights_from_checkpoint(checkpoint))
    return algo


def _score_policy(
    *,
    policy,
    game_cfg,
    name: str,
    checkpoint: str,
    seed: int,
    games: int,
    device: str,
    anchors: list[str],
    hard_anchors: list[str],
    total_games: int | None = None,
    chunk_start: int = 0,
) -> dict:
    row = {
        "name": name,
        "checkpoint": checkpoint,
        "seed": seed,
        "games": games,
        "device": device,
    }
    if total_games is not None:
        row["row_type"] = "chunk"
        row["total_games"] = int(total_games)
        row["chunk_start"] = int(chunk_start)
    anchor_scores: list[float] = []
    for anchor_i, anchor_name in enumerate(anchors):
        opponent = make_anchor(anchor_name, seed)
        result = evaluate(
            policy,
            opponent,
            game_cfg,
            games=games,
            base_seed=(30_000 + anchor_i * 10_000) + seed * 10_000,
            start_index=chunk_start,
        )
        key = f"vs_{anchor_name}"
        row[f"{key}_score"] = result.score
        row[f"{key}_win"] = result.wins
        row[f"{key}_loss"] = result.losses
        row[f"{key}_draw"] = result.draws
        anchor_scores.append(result.score)

    hard_scores: list[float] = []
    for hard_i, anchor_name in enumerate(hard_anchors):
        opponent = make_anchor(anchor_name, seed)
        result = evaluate(
            policy,
            opponent,
            game_cfg,
            games=games,
            base_seed=(80_000 + hard_i * 10_000) + seed * 10_000,
            start_index=chunk_start,
        )
        key = f"vs_{anchor_name}"
        row[f"{key}_score"] = result.score
        row[f"{key}_win"] = result.wins
        row[f"{key}_loss"] = result.losses
        row[f"{key}_draw"] = result.draws
        hard_scores.append(result.score)

    if "vs_heuristic_score" in row and "vs_oracle_score" in row:
        row["combined_score"] = 0.5 * (row["vs_heuristic_score"] + row["vs_oracle_score"])
    else:
        row["combined_score"] = float(np.mean(anchor_scores)) if anchor_scores else 0.0
    if hard_scores:
        row["hard_score"] = float(np.mean(hard_scores))
    return row


def _evaluate_row(
    *,
    config_path: str,
    name: str,
    checkpoint: str,
    seed: int,
    games: int,
    device: str,
    action_mask: bool,
    explore: bool,
    anchors: list[str],
    hard_anchors: list[str],
    gpu_per_worker: float,
    cpus_per_worker: int,
    total_games: int | None = None,
    chunk_start: int = 0,
) -> dict:
    resolved_device = resolve_device(device)
    if resolved_device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    try:
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
        from ray.tune.registry import register_env
    except ImportError as exc:
        raise SystemExit("ray[rllib] is not installed. Run: pip install 'ray[rllib]'") from exc

    cfg_dict = load_config(config_path)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    if action_mask:
        register_action_mask_model()
    env_name = "junqi_rllib"
    register_env(env_name, make_env_creator(game_cfg, action_mask=action_mask))
    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        num_cpus=max(1, int(cpus_per_worker)),
        num_gpus=int(math.ceil(float(gpu_per_worker))) if resolved_device == "cuda" and gpu_per_worker > 0 else 0,
        log_to_driver=False,
    )
    checkpoint_path = str(Path(checkpoint).resolve())
    run_args = _load_run_args(checkpoint_path)
    if run_args and int(run_args.get("num_env_runners", 0) or 0) > 0:
        env_config = {
            "opponent": "heuristic",
            "seed": seed,
            "alternate_player": True,
            "height": game_cfg.height,
            "width": game_cfg.width,
            "privileged_critic": bool(run_args.get("privileged_critic", False)),
            "privileged_critic_normalizer": float(
                run_args.get("privileged_critic_normalizer", 3000.0)
            ),
        }
        algo = _build_lightweight_algo(
            checkpoint=checkpoint_path,
            env_name=env_name,
            env_config=env_config,
            game_cfg=game_cfg,
            action_mask=action_mask,
            resolved_device=resolved_device,
        )
    else:
        algo = Algorithm.from_checkpoint(checkpoint_path)
    try:
        policy = RLlibAgentAdapter(algo, explore=explore, action_mask=action_mask)
        return _score_policy(
            policy=policy,
            game_cfg=game_cfg,
            name=name,
            checkpoint=checkpoint,
            seed=seed,
            games=games,
            device=resolved_device,
            anchors=anchors,
            hard_anchors=hard_anchors,
            total_games=total_games,
            chunk_start=chunk_start,
        )
    finally:
        algo.stop()
        ray.shutdown()


def _evaluate_row_streaming_chunks(
    *,
    config_path: str,
    name: str,
    checkpoint: str,
    seed: int,
    chunk_ranges: list[tuple[int, int]],
    total_games: int,
    device: str,
    action_mask: bool,
    explore: bool,
    anchors: list[str],
    hard_anchors: list[str],
    gpu_per_worker: float,
    cpus_per_worker: int,
    on_chunk,
) -> None:
    resolved_device = resolve_device(device)
    if resolved_device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    try:
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
        from ray.tune.registry import register_env
    except ImportError as exc:
        raise SystemExit("ray[rllib] is not installed. Run: pip install 'ray[rllib]'") from exc

    cfg_dict = load_config(config_path)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    if action_mask:
        register_action_mask_model()
    env_name = "junqi_rllib"
    register_env(env_name, make_env_creator(game_cfg, action_mask=action_mask))
    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        num_cpus=max(1, int(cpus_per_worker)),
        num_gpus=int(math.ceil(float(gpu_per_worker))) if resolved_device == "cuda" and gpu_per_worker > 0 else 0,
        log_to_driver=False,
    )
    checkpoint_path = str(Path(checkpoint).resolve())
    run_args = _load_run_args(checkpoint_path)
    if run_args and int(run_args.get("num_env_runners", 0) or 0) > 0:
        env_config = {
            "opponent": "heuristic",
            "seed": seed,
            "alternate_player": True,
            "height": game_cfg.height,
            "width": game_cfg.width,
            "privileged_critic": bool(run_args.get("privileged_critic", False)),
            "privileged_critic_normalizer": float(
                run_args.get("privileged_critic_normalizer", 3000.0)
            ),
        }
        algo = _build_lightweight_algo(
            checkpoint=checkpoint_path,
            env_name=env_name,
            env_config=env_config,
            game_cfg=game_cfg,
            action_mask=action_mask,
            resolved_device=resolved_device,
        )
    else:
        algo = Algorithm.from_checkpoint(checkpoint_path)
    try:
        policy = RLlibAgentAdapter(algo, explore=explore, action_mask=action_mask)
        for chunk_start, chunk_games in chunk_ranges:
            row = _score_policy(
                policy=policy,
                game_cfg=game_cfg,
                name=name,
                checkpoint=checkpoint,
                seed=seed,
                games=chunk_games,
                device=resolved_device,
                anchors=anchors,
                hard_anchors=hard_anchors,
                total_games=total_games,
                chunk_start=chunk_start,
            )
            on_chunk(row)
    finally:
        algo.stop()
        ray.shutdown()


def _format_row(row: dict, anchors: list[str], hard_anchors: list[str]) -> str:
    primary_text = " ".join(
        f"{anchor}={row[f'vs_{anchor}_score']:.3f}"
        for anchor in anchors
    )
    hard_text = " ".join(
        f"{anchor}={row[f'vs_{anchor}_score']:.3f}"
        for anchor in hard_anchors
    )
    hard_suffix = f" hard=[{hard_text}]" if hard_text else ""
    return (
        f"{row['name']:24s} seed={int(row['seed']):<4d} "
        f"{primary_text} combined={row['combined_score']:.3f}{hard_suffix}"
    )


def _format_chunk_row(row: dict, anchors: list[str], hard_anchors: list[str]) -> str:
    text = _format_row(row, anchors, hard_anchors)
    return (
        f"{text} chunk={int(row['chunk_start'])}+{int(row['games'])}/"
        f"{int(row['total_games'])}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RLlib checkpoint league evaluation")
    parser.add_argument("--config", default="configs/junqi_full.yaml")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--action-mask", action="store_true")
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--anchors", nargs="+", default=["heuristic", "oracle"], help="primary scripted anchors to evaluate against")
    parser.add_argument("--hard-anchors", nargs="*", default=[], help="hard benchmark anchors reported separately from combined_score")
    parser.add_argument("--out", default="runs/eval_league/results.jsonl")
    parser.add_argument("--append", action="store_true", help="Append to --out instead of overwriting it")
    parser.add_argument("--resume", action="store_true", help="Reuse completed rows already present in --out and append missing rows")
    parser.add_argument("--workers", type=int, default=1, help="parallel process workers over checkpoint/seed rows")
    parser.add_argument(
        "--games-per-chunk",
        type=int,
        default=0,
        help="Split each checkpoint/seed row into resumable game chunks; 0 disables chunking",
    )
    parser.add_argument(
        "--gpu-per-worker",
        type=float,
        default=0.0,
        help="Ray GPU resource fraction per worker when --device resolves to cuda",
    )
    parser.add_argument("--cpus-per-worker", type=int, default=1, help="Ray CPU resources advertised inside each worker")
    args = parser.parse_args()

    if args.names is not None and len(args.names) != len(args.checkpoints):
        raise SystemExit("--names length must match --checkpoints length")
    names = args.names or [Path(path).name for path in args.checkpoints]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_anchors = list(args.anchors) + list(args.hard_anchors)
    rows: list[dict] = _load_existing_rows(out_path, all_anchors) if args.resume else []
    chunk_rows: list[dict] = _load_existing_chunk_rows(out_path, all_anchors) if args.resume else []
    completed = {_row_key(row) for row in rows}
    completed_chunks = {_chunk_key(row) for row in chunk_rows}
    if out_path.exists() and not args.append and not args.resume:
        out_path.unlink()
    tasks = []
    use_chunks = 0 < int(args.games_per_chunk) < int(args.games)
    if use_chunks:
        print(
            "[warning] chunked evaluation is resumable but not promotion-equivalent for "
            "stochastic/tie-breaking agents; run unchunked 100-game rows for final comparisons.",
            flush=True,
        )
        for name, checkpoint in zip(names, args.checkpoints):
            for seed in args.seeds:
                row_key = (name, checkpoint, seed, args.games)
                if row_key in completed:
                    print(f"{name:24s} seed={seed:<4d} [resume] already complete", flush=True)
                    continue
                for chunk_start, chunk_games in _chunk_ranges(args.games, args.games_per_chunk):
                    chunk_key = (name, checkpoint, seed, args.games, chunk_start, chunk_games)
                    if chunk_key in completed_chunks:
                        print(
                            f"{name:24s} seed={seed:<4d} [resume] chunk={chunk_start}+{chunk_games} complete",
                            flush=True,
                        )
                        continue
                    tasks.append((name, checkpoint, seed, chunk_start, chunk_games))
    else:
        for name, checkpoint in zip(names, args.checkpoints):
            for seed in args.seeds:
                row_key = (name, checkpoint, seed, args.games)
                if row_key in completed:
                    print(f"{name:24s} seed={seed:<4d} [resume] already complete", flush=True)
                    continue
                tasks.append((name, checkpoint, seed))

    workers = max(1, int(args.workers))
    print(
        f"scheduled_tasks={len(tasks)} workers={workers} device={resolve_device(args.device)} "
        f"gpu_per_worker={args.gpu_per_worker}",
        flush=True,
    )

    def write_row(row: dict) -> None:
        rows.append(row)
        print(_format_row(row, list(args.anchors), list(args.hard_anchors)), flush=True)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def write_chunk(row: dict) -> None:
        chunk_rows.append(row)
        completed_chunks.add(_chunk_key(row))
        print(_format_chunk_row(row, list(args.anchors), list(args.hard_anchors)), flush=True)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        maybe_write_aggregate(row["name"], row["checkpoint"], int(row["seed"]))

    def maybe_write_aggregate(name: str, checkpoint: str, seed: int) -> None:
        row_key = (name, checkpoint, seed, args.games)
        if row_key in completed:
            return
        relevant = [
            row
            for row in chunk_rows
            if row["name"] == name
            and row["checkpoint"] == checkpoint
            and int(row["seed"]) == int(seed)
            and int(row["total_games"]) == int(args.games)
        ]
        aggregate = _aggregate_chunks_for_row(
            name=name,
            checkpoint=checkpoint,
            seed=seed,
            total_games=args.games,
            chunks=relevant,
            anchors=list(args.anchors),
            hard_anchors=list(args.hard_anchors),
            device=resolve_device(args.device),
            games_per_chunk=args.games_per_chunk,
        )
        if aggregate is None:
            return
        completed.add(row_key)
        write_row(aggregate)

    if use_chunks:
        if workers == 1:
            for name, checkpoint in zip(names, args.checkpoints):
                for seed in args.seeds:
                    row_key = (name, checkpoint, seed, args.games)
                    if row_key in completed:
                        continue
                    missing_ranges = [
                        (chunk_start, chunk_games)
                        for chunk_start, chunk_games in _chunk_ranges(args.games, args.games_per_chunk)
                        if (name, checkpoint, seed, args.games, chunk_start, chunk_games) not in completed_chunks
                    ]
                    if not missing_ranges:
                        maybe_write_aggregate(name, checkpoint, seed)
                        continue
                    _evaluate_row_streaming_chunks(
                        config_path=args.config,
                        name=name,
                        checkpoint=checkpoint,
                        seed=seed,
                        chunk_ranges=missing_ranges,
                        total_games=args.games,
                        device=args.device,
                        action_mask=args.action_mask,
                        explore=args.explore,
                        anchors=list(args.anchors),
                        hard_anchors=list(args.hard_anchors),
                        gpu_per_worker=args.gpu_per_worker,
                        cpus_per_worker=args.cpus_per_worker,
                        on_chunk=write_chunk,
                    )
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(
                        _evaluate_row,
                        config_path=args.config,
                        name=name,
                        checkpoint=checkpoint,
                        seed=seed,
                        games=chunk_games,
                        device=args.device,
                        action_mask=args.action_mask,
                        explore=args.explore,
                        anchors=list(args.anchors),
                        hard_anchors=list(args.hard_anchors),
                        gpu_per_worker=args.gpu_per_worker,
                        cpus_per_worker=args.cpus_per_worker,
                        total_games=args.games,
                        chunk_start=chunk_start,
                    )
                    for name, checkpoint, seed, chunk_start, chunk_games in tasks
                ]
                for future in as_completed(futures):
                    write_chunk(future.result())
        for name, checkpoint in zip(names, args.checkpoints):
            for seed in args.seeds:
                maybe_write_aggregate(name, checkpoint, seed)
    elif workers == 1:
        for name, checkpoint, seed in tasks:
            write_row(
                _evaluate_row(
                    config_path=args.config,
                    name=name,
                    checkpoint=checkpoint,
                    seed=seed,
                    games=args.games,
                    device=args.device,
                    action_mask=args.action_mask,
                    explore=args.explore,
                    anchors=list(args.anchors),
                    hard_anchors=list(args.hard_anchors),
                    gpu_per_worker=args.gpu_per_worker,
                    cpus_per_worker=args.cpus_per_worker,
                )
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _evaluate_row,
                    config_path=args.config,
                    name=name,
                    checkpoint=checkpoint,
                    seed=seed,
                    games=args.games,
                    device=args.device,
                    action_mask=args.action_mask,
                    explore=args.explore,
                    anchors=list(args.anchors),
                    hard_anchors=list(args.hard_anchors),
                    gpu_per_worker=args.gpu_per_worker,
                    cpus_per_worker=args.cpus_per_worker,
                )
                for name, checkpoint, seed in tasks
            ]
            for future in as_completed(futures):
                write_row(future.result())

    print("\nsummary", flush=True)
    for name in names:
        group = [row for row in rows if row["name"] == name]
        if not group:
            continue
        combined = np.asarray([row["combined_score"] for row in group], dtype=np.float64)
        anchor_parts = []
        for anchor in args.anchors:
            key = f"vs_{anchor}_score"
            scores = np.asarray([row[key] for row in group], dtype=np.float64)
            anchor_parts.append(f"{anchor}_mean={scores.mean():.3f}")
        hard_parts = []
        for anchor in args.hard_anchors:
            key = f"vs_{anchor}_score"
            scores = np.asarray([row[key] for row in group], dtype=np.float64)
            hard_parts.append(f"{anchor}_mean={scores.mean():.3f}")
        hard_summary = ""
        if hard_parts:
            hard_scores = np.asarray([row["hard_score"] for row in group], dtype=np.float64)
            hard_summary = " hard=[" + " ".join(hard_parts) + f" hard_mean={hard_scores.mean():.3f}]"
        print(
            f"{name:24s} "
            + " ".join(anchor_parts)
            + " "
            f"combined_mean={combined.mean():.3f} "
            f"combined_std={combined.std(ddof=0):.3f}"
            + hard_summary,
            flush=True,
        )


if __name__ == "__main__":
    main()
