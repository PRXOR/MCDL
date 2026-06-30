"""Train a Ray/RLlib PPO baseline on the Junqi Gymnasium wrapper."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.agents.random_agent import RandomAgent
from junqi.train.evaluate import evaluate
from junqi.train.sb3_env import AgentPool, JunqiSB3Env, make_sb3_opponent
from junqi.train.rllib_mask import JunqiRLlibMaskedEnv, register_action_mask_model
from junqi.train.train import resolve_device, set_seed
from scripts.eval_rllib_policy import RLlibAgentAdapter
from junqi.agents.base import Agent


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_env_creator(
    game_cfg,
    opponent: str,
    seed: int,
    *,
    action_mask: bool = False,
    opponent_ref: list | None = None,
):
    """Create an RLlib env creator.

    If *opponent_ref* is provided it is a mutable ``[Agent | None]`` whose
    first element may be set to a self-play opponent Agent.  The env reads
    ``opponent_ref[0]`` at construction time so the opponent can be injected
    after the env name is registered but before the *training* algorithm
    builds its rollout env.
    """

    def _creator(env_config=None):
        env_config = env_config or {}
        env_cls = JunqiRLlibMaskedEnv if action_mask else JunqiSB3Env
        opp = opponent_ref[0] if opponent_ref else None
        return env_cls(
            game_cfg,
            opponent=opp,
            opponent_name=env_config.get("opponent", opponent),
            seed=int(env_config.get("seed", seed)),
            alternate_player=bool(env_config.get("alternate_player", True)),
        )

    return _creator


def _configure_ppo(args, env_name: str, env_config: dict):
    from ray.rllib.algorithms.ppo import PPOConfig

    config = PPOConfig()
    # Prefer the old API stack because it is less verbose for simple external baselines.
    api_stack = getattr(config, "api_stack", None)
    if api_stack is not None:
        try:
            config = config.api_stack(
                enable_rl_module_and_learner=False,
                enable_env_runner_and_connector_v2=False,
            )
        except TypeError:
            pass
    config = config.environment(env=env_name, env_config=env_config)
    config = config.framework("torch")
    rollouts = getattr(config, "rollouts", None)
    if rollouts is not None:
        try:
            config = config.rollouts(num_rollout_workers=0)
        except (TypeError, ValueError):
            config = config.env_runners(num_env_runners=0)
    resources = getattr(config, "resources", None)
    if resources is not None:
        num_gpus = 0 if args.device == "cpu" else 1 if args.device == "cuda" else 0
        config = config.resources(num_gpus=num_gpus)
    config = config.training(
        lr=args.learning_rate,
        gamma=args.gamma,
        entropy_coeff=args.entropy_coeff,
        train_batch_size=args.train_batch_size,
        minibatch_size=args.minibatch_size,
        num_epochs=args.num_epochs,
    )
    if args.action_mask:
        experimental = getattr(config, "experimental", None)
        if experimental is not None:
            try:
                config = config.experimental(_disable_preprocessor_api=True)
            except TypeError:
                pass
        model_config = {}
        if args.fcnet_hiddens:
            model_config["fcnet_hiddens"] = args.fcnet_hiddens
            model_config["fcnet_activation"] = args.fcnet_activation
        custom_model_config = {}
        if args.masked_transformer:
            custom_model_config = {
                "use_transformer": True,
                "height": env_config["height"],
                "width": env_config["width"],
                "hidden": args.transformer_hidden,
                "heads": args.transformer_heads,
                "layers": args.transformer_layers,
                "ff_hidden": args.transformer_ff_hidden,
                "dropout": args.transformer_dropout,
            }
        elif args.masked_residual_mlp:
            custom_model_config = {
                "use_residual_mlp": True,
                "hidden": args.residual_hidden,
                "blocks": args.residual_blocks,
                "dropout": args.residual_dropout,
            }
        elif args.masked_cnn:
            custom_model_config = {
                "use_cnn": True,
                "height": env_config["height"],
                "width": env_config["width"],
                "channels": args.cnn_channels,
                "hidden": args.cnn_hidden,
            }
        model_config.update({
            "custom_model": "junqi_action_mask_model",
            "custom_model_config": custom_model_config,
        })
        config = config.training(model=model_config)
    return config


def _copy_overlapping_weights(target_weights: dict, source_weights: dict) -> tuple[dict, int]:
    """Copy same-name tensor slices from source into target weights.

    This is intentionally simple and useful for widening MLP layers: matching
    rows/columns are copied, while newly added parameters keep their random
    initialization.
    """
    import numpy as np

    copied = 0
    out = {}
    for policy_id, target_state in target_weights.items():
        source_state = source_weights.get(policy_id, {})
        new_state = {}
        for name, target in target_state.items():
            new_value = np.array(target, copy=True)
            source = source_state.get(name)
            if source is not None:
                source = np.asarray(source)
                if source.shape == new_value.shape:
                    new_value = np.array(source, copy=True)
                    copied += 1
                elif source.ndim == new_value.ndim and source.ndim in (1, 2):
                    slices = tuple(slice(0, min(a, b)) for a, b in zip(new_value.shape, source.shape))
                    new_value[slices] = source[slices]
                    if source.ndim == 2 and source.shape[1] < new_value.shape[1]:
                        # Preserve the source policy when widening: newly added
                        # input features should not immediately perturb old
                        # outputs.  Their outgoing columns can learn later.
                        new_value[:, source.shape[1]:] = 0.0
                    copied += 1
            new_state[name] = new_value
        out[policy_id] = new_state
    return out, copied


def _load_policy_weights_from_checkpoint(path: str | Path, policy_id: str = "default_policy") -> dict:
    """Load raw RLlib policy weights without restoring an Algorithm.

    This is needed for partial warm-starts where observation shapes differ.
    ``Algorithm.from_checkpoint`` builds the source model first and can fail on
    shape mismatches before we get a chance to copy overlapping tensors.
    """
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RLlib PPO Junqi baseline")
    parser.add_argument("--config", default="configs/ladder7.yaml")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--opponent", choices=["heuristic", "random", "mixed", "oracle", "oracle_search", "oracle_mix"], default="heuristic")
    parser.add_argument("--selfplay", action="store_true", help="train against a frozen copy of the policy (self-play)")
    parser.add_argument("--selfplay-update-every", type=int, default=5, help="sync opponent weights every N iterations")
    parser.add_argument("--psro", action="store_true", help="PSRO opponent pool: heuristic + random + frozen policy snapshots")
    parser.add_argument("--psro-snapshot-every", type=int, default=5, help="add a new policy snapshot to the pool every N iterations")
    parser.add_argument("--psro-max-pool", type=int, default=6, help="maximum total opponents in the pool")
    parser.add_argument("--league-checkpoints", nargs="*", default=[], help="fixed RLlib checkpoints to include in the opponent league")
    parser.add_argument("--league-names", nargs="*", default=None, help="optional labels for --league-checkpoints")
    parser.add_argument("--league-scripted", nargs="*", default=[], help="scripted opponents to include; names accepted by make_sb3_opponent")
    parser.add_argument("--league-probs", type=float, nargs="*", default=None, help="optional sampling probabilities for scripted + checkpoint opponents")
    parser.add_argument("--league-explore", action="store_true", help="sample actions from checkpoint opponents in the league")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--train-batch-size", type=int, default=2048)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--num-epochs", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--entropy-coeff", type=float, default=0.003)
    parser.add_argument("--action-mask", action="store_true", help="use RLlib action-mask observation/model")
    parser.add_argument("--masked-cnn", action="store_true", help="use CNN extractor inside the action-mask model")
    parser.add_argument("--masked-transformer", action="store_true", help="use token Transformer inside the action-mask model")
    parser.add_argument("--masked-residual-mlp", action="store_true", help="use residual MLP inside the action-mask model")
    parser.add_argument("--fcnet-hiddens", type=int, nargs="*", default=None)
    parser.add_argument("--fcnet-activation", default="tanh")
    parser.add_argument("--cnn-channels", type=int, default=64)
    parser.add_argument("--cnn-hidden", type=int, default=128)
    parser.add_argument("--transformer-hidden", type=int, default=128)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-ff-hidden", type=int, default=512)
    parser.add_argument("--transformer-dropout", type=float, default=0.0)
    parser.add_argument("--residual-hidden", type=int, default=1024)
    parser.add_argument("--residual-blocks", type=int, default=4)
    parser.add_argument("--residual-dropout", type=float, default=0.0)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-checkpoint", default=None, help="load policy weights from an existing RLlib checkpoint")
    parser.add_argument("--init-checkpoint-partial", action="store_true", help="copy overlapping same-name weights when shapes differ")
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--eval-explore", action="store_true")
    parser.add_argument("--best-checkpoint-metric", choices=["combined", "heuristic", "oracle"], default="combined")
    parser.add_argument("--early-stop-patience", type=int, default=0, help="stop after N evals without best-metric improvement; 0 disables")
    parser.add_argument("--out-dir", default="runs/rllib_ppo_ladder7")
    args = parser.parse_args()

    if args.league_names is not None and len(args.league_names) != len(args.league_checkpoints):
        raise SystemExit("--league-names length must match --league-checkpoints length")
    if args.league_probs is not None:
        league_size = len(args.league_scripted) + len(args.league_checkpoints)
        if len(args.league_probs) != league_size:
            raise SystemExit("--league-probs length must match --league-scripted + --league-checkpoints")
    if (args.league_scripted or args.league_checkpoints) and (args.selfplay or args.psro):
        raise SystemExit("--league-* opponents are mutually exclusive with --selfplay/--psro for now")

    try:
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
        from ray.tune.registry import register_env
    except ImportError as exc:
        raise SystemExit("ray[rllib] is not installed. Run: pip install 'ray[rllib]'") from exc

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    device = resolve_device(args.device)
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_name = "junqi_rllib"
    env_config = {
        "opponent": args.opponent,
        "seed": args.seed,
        "alternate_player": True,
        "height": game_cfg.height,
        "width": game_cfg.width,
    }
    if args.action_mask:
        register_action_mask_model()

    # Mutable holder: env creator reads opponent_ref[0] at construction time.
    _opponent_ref: list = [None]

    register_env(env_name, make_env_creator(
        game_cfg, args.opponent, args.seed,
        action_mask=args.action_mask, opponent_ref=_opponent_ref,
    ))

    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=1)

    # ---- create PPO config once (calling _configure_ppo twice breaks in RLlib 2.x) ----
    config = _configure_ppo(args, env_name, env_config)

    # ---- build opponent infrastructure (self-play or PSRO) ----
    opp_algo = None
    league_algos = []
    psro_pool = None
    use_selfplay = args.selfplay or args.psro
    use_league = bool(args.league_scripted or args.league_checkpoints)

    if use_league:
        import numpy as np

        league_agents = []
        league_labels = []
        for i, name in enumerate(args.league_scripted):
            league_agents.append(make_sb3_opponent(name, seed=args.seed + 700 + i * 997))
            league_labels.append(name)
        checkpoint_names = args.league_names or [Path(path).name for path in args.league_checkpoints]
        for i, (name, checkpoint) in enumerate(zip(checkpoint_names, args.league_checkpoints)):
            league_algo = Algorithm.from_checkpoint(str(Path(checkpoint).resolve()))
            league_algos.append(league_algo)
            league_agents.append(
                RLlibAgentAdapter(
                    league_algo,
                    explore=args.league_explore,
                    action_mask=args.action_mask,
                    rng=np.random.default_rng(args.seed + 900 + i),
                )
            )
            league_labels.append(name)
        _opponent_ref[0] = AgentPool(
            league_agents,
            probabilities=args.league_probs,
            seed=args.seed + 650,
        )
        print(
            "[league] fixed opponent pool="
            + ", ".join(league_labels)
            + f" explore={args.league_explore}",
            flush=True,
        )

    if use_selfplay:
        import copy
        import numpy as np
        from junqi.train.sb3_env import PSROPool

        build_fn = getattr(config, "build_algo", None)
        opp_algo = build_fn() if build_fn is not None else config.build()
        if args.init_checkpoint:
            init_path = str(Path(args.init_checkpoint).resolve())
            if args.init_checkpoint_partial:
                source_weights = _load_policy_weights_from_checkpoint(init_path)
                weights, _ = _copy_overlapping_weights(opp_algo.get_weights(), source_weights)
                opp_algo.set_weights(weights)
            else:
                src_algo = Algorithm.from_checkpoint(init_path)
                try:
                    opp_algo.set_weights(src_algo.get_weights())
                finally:
                    src_algo.stop()

        opp_adapter = RLlibAgentAdapter(
            opp_algo, explore=True, action_mask=args.action_mask,
            rng=np.random.default_rng(args.seed + 999),
        )

        if args.psro:
            # PSRO: pool of heuristic + random + learned snapshots
            scripted = [
                HeuristicAgent(seed=args.seed + 101),
                RandomAgent(seed=args.seed + 102),
            ]
            init_snap = copy.deepcopy(opp_algo.get_weights())
            setters = [lambda s=init_snap: opp_algo.set_weights(s)]
            psro_pool = PSROPool(
                scripted=scripted,
                adapter=opp_adapter,
                weight_setters=setters,
                seed=args.seed + 500,
            )
            _opponent_ref[0] = psro_pool
            print(
                f"[psro] pool size={psro_pool.pool_size}"
                f" (2 scripted + 1 learned),"
                f" snapshot every {args.psro_snapshot_every} iters,"
                f" max pool={args.psro_max_pool}",
                flush=True,
            )
        else:
            # Plain self-play: single frozen opponent
            _opponent_ref[0] = opp_adapter
            print(
                f"[selfplay] opponent initialised,"
                f" sync every {args.selfplay_update_every} iters",
                flush=True,
            )

    build_algo = getattr(config, "build_algo", None)
    algo: Algorithm = build_algo() if build_algo is not None else config.build()
    if args.init_checkpoint:
        init_path = str(Path(args.init_checkpoint).resolve())
        if args.init_checkpoint_partial:
            source_weights = _load_policy_weights_from_checkpoint(init_path)
            weights, copied = _copy_overlapping_weights(algo.get_weights(), source_weights)
            algo.set_weights(weights)
            print(f"[init-partial] overlapping tensors={copied} <- {init_path}", flush=True)
        else:
            src_algo = Algorithm.from_checkpoint(init_path)
            try:
                algo.set_weights(src_algo.get_weights())
                print(f"[init] weights <- {init_path}", flush=True)
            finally:
                src_algo.stop()
    print(
        f"[config] iterations={args.iterations}"
        f" opponent={'league' if use_league else 'psro' if args.psro else 'selfplay' if args.selfplay else args.opponent}"
        f" device={device} out={out_dir}",
        flush=True,
    )
    try:
        eval_agent = RLlibAgentAdapter(algo, explore=args.eval_explore, action_mask=args.action_mask)
        eval_heur = HeuristicAgent(seed=args.seed + 12)
        eval_oracle = OracleExpertAgent(seed=args.seed + 13)
        history = []
        best_score = float("-inf")
        best_iteration = 0
        evals_without_improve = 0
        for i in range(1, args.iterations + 1):
            result = algo.train()
            reward_mean = result.get("episode_reward_mean", result.get("env_runners", {}).get("episode_return_mean"))
            length_mean = result.get("episode_len_mean", result.get("env_runners", {}).get("episode_len_mean"))
            print(f"[{i}/{args.iterations}] reward_mean={reward_mean} len_mean={length_mean}", flush=True)
            if args.selfplay and not args.psro and opp_algo is not None and args.selfplay_update_every and (i % args.selfplay_update_every == 0):
                opp_algo.set_weights(algo.get_weights())
                print(f"  [selfplay] opponent weights synced at iteration {i}", flush=True)
            if args.psro and psro_pool is not None and args.psro_snapshot_every and (i % args.psro_snapshot_every == 0):
                snap = copy.deepcopy(algo.get_weights())
                psro_pool.add_snapshot(lambda s=snap: opp_algo.set_weights(s))
                if psro_pool.pool_size > args.psro_max_pool:
                    psro_pool.weight_setters.pop(0)
                    n = psro_pool.pool_size
                    psro_pool.probabilities = np.full(n, 1.0 / n)
                print(f"  [psro] snapshot added, pool size={psro_pool.pool_size}", flush=True)
            if args.checkpoint_every and (i % args.checkpoint_every == 0):
                ckpt = algo.save(str(out_dir / f"checkpoint_{i}"))
                ckpt_path = getattr(ckpt, "checkpoint", ckpt)
                print(f"  [checkpoint@{i}] {ckpt_path}", flush=True)
            if args.eval_every and (i % args.eval_every == 0):
                vs_heur = evaluate(eval_agent, eval_heur, game_cfg, games=args.eval_games, base_seed=30_000 + i)
                vs_oracle = evaluate(eval_agent, eval_oracle, game_cfg, games=args.eval_games, base_seed=40_000 + i)
                row = {
                    "iteration": i,
                    "vs_heuristic_score": vs_heur.score,
                    "vs_oracle_score": vs_oracle.score,
                    "combined_score": 0.5 * (vs_heur.score + vs_oracle.score),
                }
                history.append(row)
                print(f"  [eval@{i}] vs_heuristic {vs_heur}", flush=True)
                print(f"  [eval@{i}] vs_oracle {vs_oracle}", flush=True)
                metric = row["combined_score"]
                if args.best_checkpoint_metric == "heuristic":
                    metric = row["vs_heuristic_score"]
                elif args.best_checkpoint_metric == "oracle":
                    metric = row["vs_oracle_score"]
                row["best_metric"] = metric
                if metric > best_score:
                    best_score = metric
                    best_iteration = i
                    evals_without_improve = 0
                    best_ckpt = algo.save(str(out_dir / "best_checkpoint"))
                    best_path = getattr(best_ckpt, "checkpoint", best_ckpt)
                    print(
                        f"  [best@{i}] metric={metric:.3f}"
                        f" combined={row['combined_score']:.3f}"
                        f" heuristic={vs_heur.score:.3f} oracle={vs_oracle.score:.3f}"
                        f" path={best_path}",
                        flush=True,
                    )
                else:
                    evals_without_improve += 1
                    print(
                        f"  [no-best@{i}] metric={metric:.3f} best={best_score:.3f}@{best_iteration}",
                        flush=True,
                    )
                with open(out_dir / "history.yaml", "w", encoding="utf-8") as f:
                    yaml.safe_dump(history, f, allow_unicode=True)
                if args.early_stop_patience and evals_without_improve >= args.early_stop_patience:
                    print(
                        f"[early-stop] no best improvement for {evals_without_improve} evals;"
                        f" best={best_score:.3f}@{best_iteration}",
                        flush=True,
                    )
                    break
        checkpoint = algo.save(str(out_dir))
        checkpoint_path = getattr(checkpoint, "checkpoint", checkpoint)
        with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg_dict, f, allow_unicode=True)
        with open(out_dir / "run_args.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(vars(args), f, allow_unicode=True)
        print(f"[saved] {checkpoint_path}", flush=True)
    finally:
        for league_algo in league_algos:
            league_algo.stop()
        if opp_algo is not None:
            opp_algo.stop()
        algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
