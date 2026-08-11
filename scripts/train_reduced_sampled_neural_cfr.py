"""Train reduced-game Deep CFR from external-sampling traversals."""

from __future__ import annotations

import argparse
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
from junqi.game.reduced_benchmark import REDUCED_ACTION_MODES, ReducedJunqiTree
from junqi.train.reduced_neural_cfr import (
    SampledLinearCFRMemory,
    build_canonical_dataset,
    gather_action_scores,
    regret_matching_rows,
    rows_to_strategy,
    sample_external_regret_iteration,
    strategy_to_rows,
)
from scripts.train_reduced_neural_cfr import (
    _fit_average_policy,
    _network_kwargs,
    _predict_advantages,
    _seed_everything,
    _strategy_report,
)


CHECKPOINT_FORMAT = "reduced-sampled-neural-cfr-training-state-v1"


def _atomic_torch_save(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _validate_resume_contract(
    saved: dict,
    expected: dict,
    *,
    allow_extension: bool,
) -> None:
    if saved == expected:
        return
    if not allow_extension:
        raise ValueError("sampled Neural CFR resume contract mismatch")
    saved_iterations = int(saved.get("iterations", -1))
    expected_iterations = int(expected.get("iterations", -1))
    if expected_iterations <= saved_iterations:
        raise ValueError("resume extension must increase total iterations")
    if saved.get("output_dir") == expected.get("output_dir"):
        raise ValueError("resume extension must use a new output directory")
    migrated = dict(saved)
    migrated["iterations"] = expected.get("iterations")
    migrated["output_dir"] = expected.get("output_dir")
    if migrated != expected:
        raise ValueError("resume extension changed a frozen training field")


def _resume_contract(
    args,
    *,
    config_path: Path,
    output_dir: Path,
    action_mode: str,
    tree: ReducedJunqiTree,
    network_kwargs: dict,
    regret_scale: float,
) -> dict:
    contract = {
        "config": str(config_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "action_mode": action_mode,
        "tree": tree.stats(),
        "iterations": args.iterations,
        "traversals_per_player": args.traversals_per_player,
        "chance_sampling": args.chance_sampling,
        "advantage_steps": args.advantage_steps,
        "policy_steps": args.policy_steps,
        "batch_size": args.batch_size,
        "advantage_learning_rate": args.advantage_learning_rate,
        "policy_learning_rate": args.policy_learning_rate,
        "gradient_clip": args.gradient_clip,
        "regret_scale": regret_scale,
        "averaging_delay": args.averaging_delay,
        "regret_target_normalization": args.regret_target_normalization,
        "nonpositive_fallback": args.nonpositive_fallback,
        "eval_every": args.eval_every,
        "policy_eval_every": args.policy_eval_every,
        "network_kwargs": network_kwargs,
        "seed": args.seed,
        "device": args.device,
        "deterministic": args.deterministic,
        "cublas_workspace_config": (
            os.environ.get("CUBLAS_WORKSPACE_CONFIG")
            if args.deterministic and args.device.startswith("cuda")
            else None
        ),
    }
    if args.advantage_warm_start:
        contract["advantage_warm_start"] = True
    return contract


def _iteration_advantage_network(
    cfg,
    network_kwargs: dict,
    device: torch.device,
    previous: RNaDPolicyValueNet | None,
    *,
    warm_start: bool,
) -> RNaDPolicyValueNet:
    if warm_start and previous is not None:
        return previous
    return RNaDPolicyValueNet(cfg, **network_kwargs).to(device)


def _advantage_training_contract(warm_start: bool) -> dict:
    return {
        "reinitialize_each_iteration": not warm_start,
        "warm_start_each_iteration": warm_start,
        "optimizer_reset_each_iteration": True,
        "description": (
            "separate by player; warm-started from the previous iteration "
            "with a reset Adam optimizer"
            if warm_start
            else "separate by player and reinitialized each iteration"
        ),
    }


def _save_training_state(
    path: Path,
    *,
    contract: dict,
    memory: SampledLinearCFRMemory,
    current: dict[int, np.ndarray],
    cfr_history: list[dict],
    advantage_networks: dict[int, RNaDPolicyValueNet],
    sampling_rng: np.random.Generator,
    fitting_rng: np.random.Generator,
    policy_rng: np.random.Generator,
    elapsed_seconds: float,
) -> None:
    state = {
        "format": CHECKPOINT_FORMAT,
        "contract": contract,
        "iteration": memory.iterations,
        "memory": memory.state_dict(),
        "current_strategy": strategy_to_rows(current, memory.action_counts),
        "cfr_history": cfr_history,
        "advantage_networks": {
            int(player): {
                name: value.detach().cpu().clone()
                for name, value in network.state_dict().items()
            }
            for player, network in advantage_networks.items()
        },
        "sampling_rng_state": sampling_rng.bit_generator.state,
        "fitting_rng_state": fitting_rng.bit_generator.state,
        "policy_rng_state": policy_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state().cpu(),
        "cuda_rng_state_all": (
            [value.cpu() for value in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
        "elapsed_seconds": float(elapsed_seconds),
    }
    _atomic_torch_save(state, path)


def _restore_training_state(
    path: Path,
    *,
    expected_contract: dict,
    memory: SampledLinearCFRMemory,
    cfg,
    network_kwargs: dict,
    device: torch.device,
    sampling_rng: np.random.Generator,
    fitting_rng: np.random.Generator,
    policy_rng: np.random.Generator,
    allow_extension: bool = False,
) -> tuple[dict[int, np.ndarray], list[dict], dict[int, RNaDPolicyValueNet], float]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"not a sampled Neural CFR training state: {path}")
    saved_contract = checkpoint.get("contract")
    if not isinstance(saved_contract, dict):
        raise ValueError("sampled Neural CFR checkpoint has no training contract")
    _validate_resume_contract(
        saved_contract,
        expected_contract,
        allow_extension=allow_extension,
    )
    memory.load_state_dict(checkpoint["memory"])
    if int(checkpoint.get("iteration", -1)) != memory.iterations:
        raise ValueError("sampled Neural CFR resume iteration mismatch")
    if allow_extension and memory.iterations != int(saved_contract["iterations"]):
        raise ValueError("resume extension requires a completed source contract")
    current_rows = np.asarray(checkpoint["current_strategy"], dtype=np.float64)
    expected_shape = (len(memory.action_counts), int(memory.action_counts.max()))
    if current_rows.shape != expected_shape or np.any(~np.isfinite(current_rows)):
        raise ValueError("sampled Neural CFR resume strategy is invalid")
    current = rows_to_strategy(current_rows, memory.action_counts)
    sampling_rng.bit_generator.state = checkpoint["sampling_rng_state"]
    fitting_rng.bit_generator.state = checkpoint["fitting_rng_state"]
    policy_rng.bit_generator.state = checkpoint["policy_rng_state"]
    networks = {}
    for player_value, state in checkpoint["advantage_networks"].items():
        player = int(player_value)
        network = RNaDPolicyValueNet(cfg, **network_kwargs).to(device)
        network.load_state_dict(state)
        networks[player] = network
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and checkpoint.get("cuda_rng_state_all") is not None:
        torch.cuda.set_rng_state_all(
            [value.cpu() for value in checkpoint["cuda_rng_state_all"]]
        )
    history = list(checkpoint.get("cfr_history", []))
    if history and int(history[-1]["iteration"]) > memory.iterations:
        raise ValueError("sampled Neural CFR resume history is ahead of memory")
    return current, history, networks, float(checkpoint["elapsed_seconds"])


def _normalize_sampled_targets(
    targets: np.ndarray,
    valid: np.ndarray,
    players: np.ndarray,
    row_weights: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, dict[int, float]]:
    normalized = np.zeros_like(targets, dtype=np.float32)
    scales: dict[int, float] = {}
    for player in (0, 1):
        rows = (players == player) & (row_weights > 0.0)
        selected = rows[:, None] & valid
        values = targets[selected]
        if len(values) == 0:
            raise RuntimeError(f"player {player} advantage memory is empty")
        if mode == "raw":
            scale = 1.0
        elif mode == "per_player_rms":
            scale = float(np.sqrt(np.mean(np.square(values))))
            scale = max(scale, 1.0e-12)
        else:
            raise ValueError(f"unknown sampled target normalization: {mode}")
        normalized[rows] = (targets[rows] / scale).astype(np.float32)
        scales[player] = scale
    return normalized, scales


def _memory_regret_matching_strategy(
    targets: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray,
    fallback_rows: np.ndarray,
    action_counts: np.ndarray,
    *,
    nonpositive_fallback: str,
) -> dict[int, np.ndarray]:
    """Recover the memory policy under the same fallback as the learner."""
    rows = regret_matching_rows(
        targets,
        valid,
        nonpositive_fallback=nonpositive_fallback,
    )
    unseen = np.asarray(weights) <= 0.0
    rows[unseen] = np.asarray(fallback_rows)[unseen]
    return rows_to_strategy(rows, action_counts)


def _fit_weighted_advantage_network(
    network: RNaDPolicyValueNet,
    optimizer: torch.optim.Optimizer,
    observations: torch.Tensor,
    action_indices: torch.Tensor,
    action_valid: torch.Tensor,
    targets: np.ndarray,
    row_ids: np.ndarray,
    row_weights: np.ndarray,
    *,
    steps: int,
    batch_size: int,
    rng: np.random.Generator,
    gradient_clip: float,
) -> None:
    probabilities = np.asarray(row_weights, dtype=np.float64)
    if probabilities.shape != (len(row_ids),) or np.any(probabilities <= 0.0):
        raise ValueError("sampled advantage rows require positive weights")
    probabilities /= probabilities.sum()
    target_tensor = torch.as_tensor(targets, device=observations.device)
    network.train()
    for _step in range(steps):
        sampled = rng.choice(
            row_ids, size=batch_size, replace=True, p=probabilities
        )
        index_tensor = torch.as_tensor(sampled, device=observations.device)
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


def _weighted_advantage_fit_report(
    predicted: np.ndarray,
    targets: np.ndarray,
    valid: np.ndarray,
    row_ids: np.ndarray,
    row_weights: np.ndarray,
) -> dict[str, float]:
    prediction_rows = predicted[row_ids]
    target_rows = targets[row_ids]
    valid_rows = valid[row_ids]
    residual = (prediction_rows - target_rows) * valid_rows
    row_mse = np.square(residual).sum(axis=1) / valid_rows.sum(axis=1)
    normalized_weights = row_weights / row_weights.sum()
    selected = valid_rows.astype(bool)
    active = selected & (np.abs(target_rows) > 1.0e-8)
    return {
        "weighted_mse": float(np.dot(normalized_weights, row_mse)),
        "unweighted_mse": float(np.mean(np.square(residual[selected]))),
        "mae": float(np.mean(np.abs(residual[selected]))),
        "max_abs_error": float(np.max(np.abs(residual[selected]))),
        "nonzero_sign_accuracy": (
            float(
                np.mean(
                    np.sign(prediction_rows[active])
                    == np.sign(target_rows[active])
                )
            )
            if np.any(active)
            else 1.0
        ),
        "rows": int(len(row_ids)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="External-sampling Deep CFR on reduced imperfect-information Junqi"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--action-mode", choices=REDUCED_ACTION_MODES, default=None)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--traversals-per-player", type=int, default=250)
    parser.add_argument("--advantage-steps", type=int, default=1000)
    parser.add_argument("--policy-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--advantage-learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--advantage-warm-start", action="store_true")
    parser.add_argument("--policy-learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=100.0)
    parser.add_argument("--regret-scale", type=float, default=0.0)
    parser.add_argument("--averaging-delay", type=int, default=25)
    parser.add_argument(
        "--chance-sampling",
        choices=("random", "stratified"),
        default="random",
    )
    parser.add_argument(
        "--regret-target-normalization",
        choices=("raw", "per_player_rms"),
        default="per_player_rms",
    )
    parser.add_argument(
        "--nonpositive-fallback",
        choices=("uniform", "argmax"),
        default="argmax",
    )
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--policy-eval-every", type=int, default=250)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks-per-level", type=int, default=1)
    parser.add_argument("--policy-embedding", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--resume")
    parser.add_argument("--extend-resume", action="store_true")
    parser.add_argument("--stop-after-iteration", type=int)
    args = parser.parse_args()
    positive = (
        args.iterations,
        args.traversals_per_player,
        args.advantage_steps,
        args.policy_steps,
        args.batch_size,
        args.eval_every,
        args.policy_eval_every,
        args.gradient_clip,
        args.checkpoint_every,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("training dimensions must be positive")
    if args.advantage_learning_rate <= 0.0 or args.policy_learning_rate <= 0.0:
        raise ValueError("learning rates must be positive")
    if args.regret_scale < 0.0 or args.averaging_delay < 0:
        raise ValueError("regret scale and averaging delay cannot be negative")
    if args.stop_after_iteration is not None and not (
        1 <= args.stop_after_iteration <= args.iterations
    ):
        raise ValueError("stop-after-iteration is outside the training horizon")
    if args.extend_resume and args.resume is None:
        raise ValueError("extend-resume requires a source checkpoint")
    if args.deterministic:
        if args.device.startswith("cuda"):
            workspace_config = os.environ.setdefault(
                "CUBLAS_WORKSPACE_CONFIG", ":4096:8"
            )
            if workspace_config not in {":4096:8", ":16:8"}:
                raise ValueError(
                    "deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG "
                    "to be :4096:8 or :16:8"
                )
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    _seed_everything(args.seed)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
    seed_sequence = np.random.SeedSequence(args.seed)
    sampling_seed, fitting_seed, policy_seed = seed_sequence.spawn(3)
    sampling_rng = np.random.default_rng(sampling_seed)
    fitting_rng = np.random.default_rng(fitting_seed)
    policy_rng = np.random.default_rng(policy_seed)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.jsonl"
    timing_path = output_dir / "iteration_timing.jsonl"
    if args.resume is None:
        progress_path.write_text("", encoding="utf-8")
        timing_path.write_text("", encoding="utf-8")
    started = time.perf_counter()
    elapsed_before_resume = 0.0

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    action_mode = args.action_mode or config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    dataset = build_canonical_dataset(tree)
    players = np.asarray([info.player for info in tree.infosets], dtype=np.int8)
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
    memory = SampledLinearCFRMemory(
        dataset.action_counts,
        players,
        averaging_delay=args.averaging_delay,
    )
    current = tree.uniform_strategy()
    advantage_networks: dict[int, RNaDPolicyValueNet] = {}
    cfr_history = []
    training_state_path = output_dir / "latest_state.pt"
    contract = _resume_contract(
        args,
        config_path=Path(args.config),
        output_dir=output_dir,
        action_mode=action_mode,
        tree=tree,
        network_kwargs=network_kwargs,
        regret_scale=regret_scale,
    )
    if args.resume is not None:
        resume_path = Path(args.resume).resolve()
        current, cfr_history, advantage_networks, elapsed_before_resume = (
            _restore_training_state(
                resume_path,
                expected_contract=contract,
                memory=memory,
                cfg=cfg,
                network_kwargs=network_kwargs,
                device=device,
                sampling_rng=sampling_rng,
                fitting_rng=fitting_rng,
                policy_rng=policy_rng,
                allow_extension=args.extend_resume,
            )
        )
        if args.stop_after_iteration is not None and (
            args.stop_after_iteration <= memory.iterations
        ):
            raise ValueError("stop-after-iteration was already reached")
        print(
            f"resumed={resume_path} iteration={memory.iterations} "
            f"elapsed_seconds={elapsed_before_resume:.3f}",
            flush=True,
        )

    for iteration in range(memory.iterations + 1, args.iterations + 1):
        iteration_started = time.perf_counter()
        reports = sample_external_regret_iteration(
            tree,
            current,
            traversals_per_player=args.traversals_per_player,
            rng=sampling_rng,
            chance_sampling=args.chance_sampling,
        )
        sampling_finished = time.perf_counter()
        memory.add_iteration(
            iteration,
            current,
            reports,
            regret_scale=regret_scale,
        )
        raw_targets = memory.advantage_targets()
        normalized_targets, target_scales = _normalize_sampled_targets(
            raw_targets,
            dataset.action_valid,
            players,
            memory.advantage_weights,
            args.regret_target_normalization,
        )
        predicted = np.zeros_like(raw_targets)
        fit_reports = {}
        current_rows = strategy_to_rows(current, dataset.action_counts)
        next_rows = current_rows.copy()
        target_preparation_finished = time.perf_counter()
        player_fit_seconds = {}

        for player in (0, 1):
            player_fit_started = time.perf_counter()
            row_ids = np.flatnonzero(
                (players == player) & (memory.advantage_weights > 0.0)
            )
            row_weights = memory.advantage_weights[row_ids]
            network = _iteration_advantage_network(
                cfg,
                network_kwargs,
                device,
                advantage_networks.get(player),
                warm_start=args.advantage_warm_start,
            )
            optimizer = torch.optim.Adam(
                network.parameters(), lr=args.advantage_learning_rate
            )
            _fit_weighted_advantage_network(
                network,
                optimizer,
                observations,
                action_indices,
                action_valid,
                normalized_targets,
                row_ids,
                row_weights,
                steps=args.advantage_steps,
                batch_size=args.batch_size,
                rng=fitting_rng,
                gradient_clip=args.gradient_clip,
            )
            player_predictions = _predict_advantages(
                network,
                observations,
                action_indices,
                action_valid,
                batch_size=args.batch_size,
            )
            predicted[players == player] = player_predictions[players == player]
            fit_reports[str(player)] = _weighted_advantage_fit_report(
                predicted,
                normalized_targets,
                dataset.action_valid,
                row_ids,
                row_weights,
            )
            player_rows = np.flatnonzero(players == player)
            matched = regret_matching_rows(
                predicted[player_rows],
                dataset.action_valid[player_rows],
                nonpositive_fallback=args.nonpositive_fallback,
            )
            seen = memory.advantage_weights[player_rows] > 0.0
            next_rows[player_rows[seen]] = matched[seen]
            advantage_networks[player] = network
            player_fit_seconds[str(player)] = (
                time.perf_counter() - player_fit_started
            )
        current = rows_to_strategy(next_rows, dataset.action_counts)

        evaluation_started = time.perf_counter()
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            average_strategy = memory.average_strategy(current)
            tabular_strategy = _memory_regret_matching_strategy(
                normalized_targets,
                dataset.action_valid,
                memory.advantage_weights,
                next_rows,
                dataset.action_counts,
                nonpositive_fallback=args.nonpositive_fallback,
            )
            entry = {
                "iteration": iteration,
                "advantage_fit": fit_reports,
                "target_scales": target_scales,
                "network_current": _strategy_report(tree, current),
                "sampled_memory_regret_matching": _strategy_report(
                    tree, tabular_strategy
                ),
                "memory_average": _strategy_report(tree, average_strategy),
                "advantage_coverage": {
                    str(player): float(
                        np.mean(
                            memory.advantage_weights[players == player] > 0.0
                        )
                    )
                    for player in (0, 1)
                },
                "strategy_coverage": {
                    str(player): float(
                        np.mean(
                            memory.average_strategy_weights[players == player]
                            > 0.0
                        )
                    )
                    for player in (0, 1)
                },
                "advantage_samples": memory.advantage_samples,
                "strategy_samples": memory.strategy_samples,
            }
            cfr_history.append(entry)
            line = json.dumps({"phase": "sampled_neural_cfr", **entry}, sort_keys=True)
            print(line, flush=True)
            with progress_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        evaluation_finished = time.perf_counter()
        elapsed = elapsed_before_resume + time.perf_counter() - started
        should_stop = args.stop_after_iteration == iteration
        checkpoint_started = time.perf_counter()
        if iteration % args.checkpoint_every == 0 or should_stop:
            _save_training_state(
                training_state_path,
                contract=contract,
                memory=memory,
                current=current,
                cfr_history=cfr_history,
                advantage_networks=advantage_networks,
                sampling_rng=sampling_rng,
                fitting_rng=fitting_rng,
                policy_rng=policy_rng,
                elapsed_seconds=elapsed,
            )
            print(
                f"checkpoint={training_state_path} iteration={iteration}",
                flush=True,
            )
        checkpoint_finished = time.perf_counter()
        timing_entry = {
            "iteration": iteration,
            "sampling_seconds": sampling_finished - iteration_started,
            "target_preparation_seconds": (
                target_preparation_finished - sampling_finished
            ),
            "player_fit_and_prediction_seconds": player_fit_seconds,
            "evaluation_seconds": evaluation_finished - evaluation_started,
            "checkpoint_seconds": checkpoint_finished - checkpoint_started,
            "iteration_seconds": checkpoint_finished - iteration_started,
            "cumulative_elapsed_seconds": (
                elapsed_before_resume + checkpoint_finished - started
            ),
        }
        with timing_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(timing_entry, sort_keys=True) + "\n")
        if should_stop:
            print(f"stopped_after_iteration={iteration}", flush=True)
            return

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
        rng=policy_rng,
        gradient_clip=args.gradient_clip,
    )
    provider = RNaDProbabilityProvider(policy_network, cfg, device=str(device))
    deployed_strategy = tree.strategy_from_provider(provider)

    policy_checkpoint = output_dir / "policy.pt"
    torch.save(
        {
            "format": "rnad-v4-policy-distill-v1",
            "network_kwargs": network_kwargs,
            "network": policy_network.state_dict(),
            "source": "reduced external-sampling Deep CFR strategy memory",
            "seed": args.seed,
            "algorithm": "external-sampling linear Deep CFR",
        },
        policy_checkpoint,
    )
    advantage_paths = {}
    advantage_training_contract = _advantage_training_contract(
        args.advantage_warm_start
    )
    for player, network in advantage_networks.items():
        path = output_dir / f"advantage_player{player}.pt"
        torch.save(
            {
                "format": "reduced-sampled-neural-cfr-advantage-v1",
                "network_kwargs": network_kwargs,
                "network": network.state_dict(),
                "player": player,
                "seed": args.seed,
                "iterations": args.iterations,
                "regret_scale": regret_scale,
                "regret_target_normalization": args.regret_target_normalization,
                **advantage_training_contract,
            },
            path,
        )
        advantage_paths[str(player)] = str(path.resolve())
    np.savez_compressed(
        output_dir / "memory_targets.npz",
        advantage_targets=memory.advantage_targets(),
        advantage_weights=memory.advantage_weights,
        advantage_sample_counts=memory.advantage_sample_counts,
        average_strategy=average_rows,
        average_strategy_weights=memory.average_strategy_weights,
        strategy_sample_counts=memory.strategy_sample_counts,
        action_indices=dataset.action_indices,
        action_valid=dataset.action_valid,
        infoset_players=players,
    )

    tabular_cfr = tree.solve_cfr_plus(args.iterations)
    result = {
        "format": "reduced-external-sampling-neural-cfr-v1",
        "config": str(Path(args.config).resolve()),
        "action_mode": action_mode,
        "seed": args.seed,
        "device": str(device),
        "deterministic": args.deterministic,
        "cublas_workspace_config": (
            os.environ.get("CUBLAS_WORKSPACE_CONFIG")
            if args.deterministic and args.device.startswith("cuda")
            else None
        ),
        "iterations": args.iterations,
        "traversals_per_player": args.traversals_per_player,
        "advantage_steps_per_player_iteration": args.advantage_steps,
        "advantage_warm_start": args.advantage_warm_start,
        "policy_steps": args.policy_steps,
        "batch_size": args.batch_size,
        "advantage_learning_rate": args.advantage_learning_rate,
        "policy_learning_rate": args.policy_learning_rate,
        "regret_scale": regret_scale,
        "regret_target_normalization": args.regret_target_normalization,
        "nonpositive_fallback": args.nonpositive_fallback,
        "chance_sampling": args.chance_sampling,
        "averaging_delay": args.averaging_delay,
        "eval_every": args.eval_every,
        "policy_eval_every": args.policy_eval_every,
        "network_kwargs": network_kwargs,
        "parameters_per_network": sum(
            parameter.numel() for parameter in policy_network.parameters()
        ),
        "tree": tree.stats(),
        "label_contract": {
            "counterfactual_source": (
                f"external sampling: chance={args.chance_sampling}, "
                "opponent sampled, traverser expanded"
            ),
            "uses_full_tree_training_labels": False,
            "advantage_networks": advantage_training_contract["description"],
            "advantage_replay": "iteration-weighted sufficient statistics",
            "average_strategy_replay": (
                "opponent-node visit multiplicity * delayed linear iteration weight"
            ),
        },
        "memory": {
            "advantage_samples": memory.advantage_samples,
            "strategy_samples": memory.strategy_samples,
            "advantage_coverage": float(
                np.mean(memory.advantage_weights > 0.0)
            ),
            "strategy_coverage": float(
                np.mean(memory.average_strategy_weights > 0.0)
            ),
            "traversals": memory.traversals.tolist(),
        },
        "cfr_history": cfr_history,
        "final": {
            "memory_average": _strategy_report(tree, average_strategy),
            "deployed_policy": _strategy_report(tree, deployed_strategy),
            "network_current": _strategy_report(tree, current),
            "tabular_cfr_plus_same_iterations": _strategy_report(
                tree, tabular_cfr.strategy
            ),
            "policy_fit": policy_history[-1],
        },
        "policy_history": policy_history,
        "elapsed_seconds": (
            elapsed_before_resume + time.perf_counter() - started
        ),
        "checkpoint_every": args.checkpoint_every,
        "resumed_from": (
            str(Path(args.resume).resolve()) if args.resume is not None else None
        ),
        "resume_extension": args.extend_resume,
        "training_state_checkpoint": str(training_state_path.resolve()),
        "policy_checkpoint": str(policy_checkpoint.resolve()),
        "advantage_checkpoints": advantage_paths,
    }
    (output_dir / "report.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"phase": "final", **result["final"]}, sort_keys=True))


if __name__ == "__main__":
    main()
