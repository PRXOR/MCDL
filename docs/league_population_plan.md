# League / Population Plan

Date: 2026-06-30

## Current V3 Default

This document contains historical v2 population work. The current active/default model is now:

```text
config: configs/junqi_full_belief_v3.yaml
checkpoint: runs/retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200/best_checkpoint
mode: RLlib Masked Explore
```

Use `docs/model_registry.md` as the promotion source of truth going forward.

## Decision

The next main line is fixed checkpoint population training plus cross-play evaluation.

Current anchor results show that `v9_bigmlp` and `transformer_self` are close, but still noisy under 100 games x 3 seeds. The project should stop making decisions from a single checkpoint against only `heuristic` and `oracle`. New candidates should be judged against anchors and against peer checkpoints.

Current default model remains:

```text
runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10
```

Current best Transformer remains:

```text
runs/rllib_mask_full_rules_v14_transformer_self_i10_seed80/checkpoint_5
```

## Added Engineering

- `junqi/train/sb3_env.py`
  - Added `AgentPool`, a generic per-episode opponent sampler for arbitrary `Agent` instances.
- `scripts/train_rllib_ppo.py`
  - Added fixed league opponent arguments:
    - `--league-scripted`
    - `--league-checkpoints`
    - `--league-names`
    - `--league-probs`
    - `--league-explore`
  - Added `run_args.yaml` output for reproducibility.
- `scripts/eval_rllib_crossplay.py`
  - Added pairwise RLlib checkpoint cross-play with JSONL output and summary stats.

## First V16 Candidate

Train a short response from `v9_bigmlp` against a fixed population made of scripted anchors and historical strong checkpoints.

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 10 --action-mask --fcnet-hiddens 1024 1024 512 --fcnet-activation relu --learning-rate 0.00001 --entropy-coeff 0.002 --seed 120 --init-checkpoint runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 --league-scripted heuristic oracle_mix --league-checkpoints runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 runs/rllib_mask_full_rules_v14_transformer_self_i10_seed80/checkpoint_5 --league-names v9_bigmlp transformer_self --league-explore --out-dir runs/league_v16_bigmlp_response_seed120 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

## Evaluation Gate

Anchor evaluation:

```powershell
python -u scripts/eval_rllib_league.py --config configs/junqi_full.yaml --action-mask --explore --games 100 --seeds 0 50 100 --names v9_bigmlp transformer_self league_v16_bigmlp --checkpoints runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 runs/rllib_mask_full_rules_v14_transformer_self_i10_seed80/checkpoint_5 runs/league_v16_bigmlp_response_seed120/best_checkpoint --out runs/eval_league/v16_bigmlp_anchor_100g.jsonl
```

Cross-play evaluation:

```powershell
python -u scripts/eval_rllib_crossplay.py --config configs/junqi_full.yaml --action-mask --explore --games 50 --seeds 0 50 100 --names v9_bigmlp transformer_self league_v16_bigmlp --checkpoints runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 runs/rllib_mask_full_rules_v14_transformer_self_i10_seed80/checkpoint_5 runs/league_v16_bigmlp_response_seed120/best_checkpoint --out runs/eval_league/v16_bigmlp_crossplay_50g.jsonl
```

## Adoption Rule

- Replace the GUI default only if a candidate beats `v9_bigmlp` on anchor combined mean or clearly improves cross-play without anchor regression.
- If a candidate only improves `vs_oracle` while hurting `vs_heuristic`, keep it as a population member but do not promote it.
- If cross-play improves while anchor results are noisy, keep the candidate in the league pool for future response training.

## Verification Log

2026-06-30:

- `python -m py_compile scripts\train_rllib_ppo.py scripts\eval_rllib_crossplay.py junqi\train\sb3_env.py tests\test_agent_pool.py`
- `python -m pytest -q`
  - Result: `103 passed`
- Cross-play smoke:

```powershell
python -u scripts\eval_rllib_crossplay.py --config configs\junqi_full.yaml --action-mask --explore --games 2 --seeds 0 --names v9_bigmlp transformer_self --checkpoints runs\rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16\checkpoint_10 runs\rllib_mask_full_rules_v14_transformer_self_i10_seed80\checkpoint_5 --out runs\eval_league\smoke_crossplay_2g.jsonl
```

Smoke output:

```text
v9_bigmlp        vs transformer_self  seed=0  score=0.500
transformer_self vs v9_bigmlp         seed=0  score=0.000
```

This smoke only verifies that the pairwise evaluation path can load and run mixed checkpoint architectures. It is not a strength estimate.

## V16 Result

Command:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full.yaml --iterations 10 --action-mask --fcnet-hiddens 1024 1024 512 --fcnet-activation relu --learning-rate 0.00001 --entropy-coeff 0.002 --seed 120 --init-checkpoint runs\rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16\checkpoint_10 --league-scripted heuristic oracle_mix --league-checkpoints runs\rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16\checkpoint_10 runs\rllib_mask_full_rules_v14_transformer_self_i10_seed80\checkpoint_5 --league-names v9_bigmlp transformer_self --league-explore --out-dir runs\league_v16_bigmlp_response_seed120 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

Training selected `best_checkpoint` at iteration 5:

| iteration | heuristic | oracle | combined |
|---:|---:|---:|---:|
| 5 | 0.867 | 0.267 | 0.567 |
| 10 | 0.567 | 0.267 | 0.417 |

Anchor evaluation, 100 games x seeds `0, 50, 100`:

| model | heuristic mean | oracle mean | combined mean |
|---|---:|---:|---:|
| v9_bigmlp | 0.757 | 0.293 | 0.525 |
| transformer_self | 0.652 | 0.297 | 0.474 |
| league_v16_bigmlp | 0.768 | 0.267 | 0.517 |

Cross-play, 50 games x seeds `0, 50, 100`:

| model | cross mean |
|---|---:|
| v9_bigmlp | 0.455 |
| transformer_self | 0.505 |
| league_v16_bigmlp | 0.532 |

Conclusion:

- `league_v16_bigmlp` should not replace the GUI/default model because anchor combined is below `v9_bigmlp` and oracle drops from `0.293` to `0.267`.
- It is useful as a population member because it has the best peer cross-play result.
- The result supports the league direction: population response produced a different policy, not just noise.

## V17 Result

V17 tried to repair V16's oracle weakness by explicitly adding `oracle` to the fixed population and lowering the learning rate.

Command:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full.yaml --iterations 10 --action-mask --fcnet-hiddens 1024 1024 512 --fcnet-activation relu --learning-rate 0.000005 --entropy-coeff 0.0015 --seed 130 --init-checkpoint runs\league_v16_bigmlp_response_seed120\best_checkpoint --league-scripted heuristic oracle oracle_mix --league-checkpoints runs\rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16\checkpoint_10 runs\rllib_mask_full_rules_v14_transformer_self_i10_seed80\checkpoint_5 runs\league_v16_bigmlp_response_seed120\best_checkpoint --league-names v9_bigmlp transformer_self league_v16_bigmlp --league-probs 0.20 0.20 0.15 0.20 0.15 0.10 --league-explore --out-dir runs\league_v17_bigmlp_oracleaware_seed130 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

Training eval:

| iteration | heuristic | oracle | combined |
|---:|---:|---:|---:|
| 5 | 0.750 | 0.133 | 0.442 |
| 10 | 0.767 | 0.167 | 0.467 |

Conclusion:

- V17 is rejected. Explicit oracle-heavy population did not repair oracle robustness and harmed the combined metric.
- Do not simply increase oracle exposure. The better next path is to keep V16 in the pool and train new responses from `v9_bigmlp`, or use population distillation/teacher pooling rather than direct oracle pressure.

## Current Recommendation

- GUI/default remains `v9_bigmlp`.
- Add `league_v16_bigmlp` to future training/evaluation populations.
- Do not promote or continue V17.
- Next experiment should use a broader fixed pool with `v9_bigmlp`, `transformer_self`, and `league_v16_bigmlp`, but start from `v9_bigmlp` rather than V16 and keep direct oracle pressure modest.

## V18 Result

V18 followed the recommendation above: start again from `v9_bigmlp`, add V16 to the fixed checkpoint pool, and avoid direct standalone `oracle` pressure.

Command:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full.yaml --iterations 10 --action-mask --fcnet-hiddens 1024 1024 512 --fcnet-activation relu --learning-rate 0.000007 --entropy-coeff 0.002 --seed 140 --init-checkpoint runs\rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16\checkpoint_10 --league-scripted heuristic oracle_mix --league-checkpoints runs\rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16\checkpoint_10 runs\rllib_mask_full_rules_v14_transformer_self_i10_seed80\checkpoint_5 runs\league_v16_bigmlp_response_seed120\best_checkpoint --league-names v9_bigmlp transformer_self league_v16_bigmlp --league-probs 0.25 0.20 0.20 0.15 0.20 --league-explore --out-dir runs\league_v18_bigmlp_v9start_pool_seed140 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

Training eval selected `best_checkpoint` at iteration 5:

| iteration | heuristic | oracle | combined |
|---:|---:|---:|---:|
| 5 | 0.767 | 0.317 | 0.542 |
| 10 | 0.767 | 0.233 | 0.500 |

Anchor evaluation, 100 games x seeds `0, 50, 100`:

| model | heuristic mean | oracle mean | combined mean |
|---|---:|---:|---:|
| v9_bigmlp | 0.757 | 0.293 | 0.525 |
| league_v16_bigmlp | 0.768 | 0.267 | 0.517 |
| league_v18_bigmlp | 0.770 | 0.282 | 0.526 |

V18 slightly matches or edges `v9_bigmlp` on anchor combined, but the margin is too small and its oracle score remains below v9.

Four-way cross-play, 50 games x seeds `0, 50, 100`:

| model | cross mean |
|---|---:|
| v9_bigmlp | 0.501 |
| transformer_self | 0.512 |
| league_v16_bigmlp | 0.490 |
| league_v18_bigmlp | 0.463 |

Pair notes:

- `league_v18_bigmlp` vs `v9_bigmlp`: `0.503`
- `league_v18_bigmlp` vs `transformer_self`: `0.493`
- `league_v18_bigmlp` vs `league_v16_bigmlp`: `0.393`

Conclusion:

- V18 is not promoted. It is anchor-competitive but weak in four-way cross-play, especially against V16.
- The current default remains `v9_bigmlp`.
- The useful population members are still `v9_bigmlp`, `transformer_self`, and `league_v16_bigmlp`; V18 can be archived as a negative result rather than added to the main pool.
- The next productive direction is not more short PPO response from bigMLP. It is either:
  - use league/cross-play as the evaluation gate while trying a Transformer population response, or
  - distill a teacher pool (`v9_bigmlp`, `transformer_self`, `league_v16_bigmlp`) into one policy before any further RL.

## V3 Update

After implementing `belief_version: 3`, the old v2/v3 checkpoints should not be mixed in the
same cross-play evaluator because their observation contracts differ. Compare them through
anchor evaluations, and keep cross-play within a single observation version.

Current v3 main candidate:

```text
runs/retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200/best_checkpoint
```

Current v3 population member:

```text
runs/retrain_v19_belief_v3_transformer_self_seed201/best_checkpoint
```

Rejected/archived v3 response:

```text
runs/league_v20_belief_v3_bigmlp_response_seed220/best_checkpoint
```

Reason:

- `v19_bigmlp_v3` beats old `v15_bigmlp` under same 100-game primary anchor protocol.
- `v19_transformer_v3` is lower on anchors but has the best v3 peer cross-play mean, so it is
  useful as a population member.
- `v20_bigmlp_response` is below `v19_bigmlp_v3` on anchors and does not improve v3 cross-play.
