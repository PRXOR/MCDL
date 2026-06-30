# Belief V3 Training Runs

Date: 2026-06-30

## Current Status

Promote `v19_bigmlp_v3` as the current default for GUI play/watch and the main v3 baseline:

```text
config: configs/junqi_full_belief_v3.yaml
checkpoint: runs/retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200/best_checkpoint
mode: RLlib Masked Explore
```

Keep `v19_transformer_v3` as a v3 population member. Do not promote V20.

## Direction

The short v3 pilots are not candidate models. They used small batches and showed the same
early failure mode: conservative draws, weak oracle score, and no improvement over previous
best checkpoints.

The next runs should mirror the strongest historical recipes:

1. Big MLP partial warm-start + `oracle_mix`.
2. Transformer partial warm-start + self-play, with optional short `oracle_mix` only if self-play
   produces a strong checkpoint.

Both routes use `configs/junqi_full_belief_v3.yaml` and must rely on best-checkpoint selection,
not the final checkpoint.

## Route 1: Big MLP Partial + Oracle Mix

Command:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 20 --opponent oracle_mix --action-mask --fcnet-hiddens 1024 1024 512 --fcnet-activation relu --train-batch-size 4096 --minibatch-size 512 --num-epochs 4 --learning-rate 0.00002 --entropy-coeff 0.0015 --seed 200 --init-checkpoint runs\retrain_v15_bigmlp_partial_oraclemix_seed100\best_checkpoint --init-checkpoint-partial --out-dir runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

Rationale:

- Mirrors the strongest v15 recipe.
- Uses partial init because v3 has a different observation width.
- Starts from v15 best rather than a weak v3 pilot.

Result:

```text
iteration 5:  heuristic=0.733 oracle=0.233 combined=0.483
iteration 10: heuristic=0.683 oracle=0.267 combined=0.475
iteration 15: heuristic=0.917 oracle=0.200 combined=0.558  <-- best_checkpoint
iteration 20: heuristic=0.700 oracle=0.383 combined=0.542
```

Run:

```text
runs/retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200
```

Training readout:

- The route is viable and clearly stronger than the short v3 pilots.
- Best-checkpoint selection matters again: iteration 20 improves oracle but loses too much
  heuristic score, so iteration 15 is the current training-selected checkpoint.
- Needs formal multi-seed evaluation before promotion.

## Route 2: Transformer Partial + Self-Play

Planned command:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 10 --selfplay --selfplay-update-every 5 --action-mask --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --learning-rate 0.00002 --entropy-coeff 0.004 --seed 201 --init-checkpoint runs\retrain_v15_transformer_self_seed101\best_checkpoint --init-checkpoint-partial --out-dir runs\retrain_v19_belief_v3_transformer_self_seed201 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

Rationale:

- Mirrors the best Transformer route.
- Uses partial init to adapt token input from v2 channels to v3 channels.
- Avoids immediate `oracle_mix` fine-tuning unless self-play produces a strong v3 checkpoint.

Result:

```text
iteration 5:  heuristic=0.633 oracle=0.467 combined=0.550  <-- best_checkpoint
iteration 10: heuristic=0.633 oracle=0.267 combined=0.450
```

Run:

```text
runs/retrain_v19_belief_v3_transformer_self_seed201
```

Training readout:

- This is immediately competitive with the Big MLP route on training eval.
- The same non-monotonic pattern appears: iteration 10 regresses on oracle score.
- Do not run the old short `oracle_mix` micro-finetune until formal multi-seed evaluation
  confirms the self-play checkpoint is robust.

## 50-Game Multi-Seed Explore Evaluation

Command:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 50 --seeds 0 50 100 --anchors heuristic oracle --names v19_bigmlp_v3 v19_transformer_v3 --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint runs\retrain_v19_belief_v3_transformer_self_seed201\best_checkpoint --out runs\eval_league\v19_belief_v3_candidates_50g_explore.jsonl
```

The first run completed all Big MLP rows and Transformer seeds 0/50, then stopped before
Transformer seed 100. The missing row was completed separately:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 50 --seeds 100 --anchors heuristic oracle --names v19_transformer_v3 --checkpoints runs\retrain_v19_belief_v3_transformer_self_seed201\best_checkpoint --out runs\eval_league\v19_belief_v3_transformer_seed100_50g_explore.jsonl
```

Results:

```text
v19_bigmlp_v3:
  seed 0:   heuristic=0.660 oracle=0.360 combined=0.510
  seed 50:  heuristic=0.700 oracle=0.240 combined=0.470
  seed 100: heuristic=0.790 oracle=0.300 combined=0.545
  mean:     heuristic=0.717 oracle=0.300 combined=0.508

v19_transformer_v3:
  seed 0:   heuristic=0.620 oracle=0.360 combined=0.490
  seed 50:  heuristic=0.510 oracle=0.320 combined=0.415
  seed 100: heuristic=0.660 oracle=0.360 combined=0.510
  mean:     heuristic=0.597 oracle=0.347 combined=0.472
```

Readout:

- Big MLP v3 is the current balanced candidate.
- Transformer v3 has stronger oracle mean but weaker heuristic mean, so it is not promoted yet.
- Do not judge either by reward mean; use held-out seed evaluation and best-checkpoint rows.
- Next useful step is a small hard benchmark pass against `oracle_search`, not more blind
  continuation training.

## Hard Benchmark Smoke

Command:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 10 --seeds 0 50 100 --anchors heuristic oracle --hard-anchors oracle_search --names v19_bigmlp_v3 v19_transformer_v3 --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint runs\retrain_v19_belief_v3_transformer_self_seed201\best_checkpoint --out runs\eval_league\v19_belief_v3_candidates_hard_10g_explore.jsonl
```

The first hard run completed all Big MLP rows and Transformer seeds 0/50, then stopped before
Transformer seed 100. The missing row was completed separately:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 10 --seeds 100 --anchors heuristic oracle --hard-anchors oracle_search --names v19_transformer_v3 --checkpoints runs\retrain_v19_belief_v3_transformer_self_seed201\best_checkpoint --out runs\eval_league\v19_belief_v3_transformer_seed100_hard_10g_explore.jsonl
```

Results:

```text
v19_bigmlp_v3:
  seed 0:   combined=0.300 oracle_search=0.200
  seed 50:  combined=0.400 oracle_search=0.100
  seed 100: combined=0.650 oracle_search=0.300
  mean:     combined=0.450 oracle_search=0.200

v19_transformer_v3:
  seed 0:   combined=0.300 oracle_search=0.100
  seed 50:  combined=0.500 oracle_search=0.100
  seed 100: combined=0.450 oracle_search=0.000
  mean:     combined=0.417 oracle_search=0.067
```

Readout:

- `oracle_search` confirms it is a hard benchmark rather than a training-loop metric.
- Big MLP v3 is ahead on both 50-game primary evaluation and 10-game hard smoke.
- Transformer v3 remains interesting because of its oracle score in the 50-game primary eval,
  but it needs a better stabilization recipe before promotion.

## 100-Game Primary Evaluation

Big MLP v3:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 100 --seeds 0 50 100 --anchors heuristic oracle --names v19_bigmlp_v3 --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --out runs\eval_league\v19_bigmlp_v3_100g_explore.jsonl
```

Result:

```text
seed 0:   heuristic=0.725 oracle=0.370 combined=0.547
seed 50:  heuristic=0.720 oracle=0.280 combined=0.500
seed 100: heuristic=0.755 oracle=0.360 combined=0.557
mean:     heuristic=0.733 oracle=0.337 combined=0.535 std=0.025
```

Transformer v3:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 100 --seeds 0 50 100 --anchors heuristic oracle --names v19_transformer_v3 --checkpoints runs\retrain_v19_belief_v3_transformer_self_seed201\best_checkpoint --out runs\eval_league\v19_transformer_v3_100g_explore.jsonl
```

Result:

```text
seed 0:   heuristic=0.670 oracle=0.335 combined=0.503
seed 50:  heuristic=0.660 oracle=0.330 combined=0.495
seed 100: heuristic=0.680 oracle=0.315 combined=0.498
mean:     heuristic=0.670 oracle=0.327 combined=0.498 std=0.003
```

Readout:

- Big MLP v3 is the current v3 candidate.
- Transformer v3 is stable but below Big MLP v3 on the primary metric.
- Compared with the historical v15 Big MLP notes (`seed100 combined=0.5475`, `seed0 combined=0.485`),
  v19 Big MLP v3 is competitive but not a decisive promotion yet. Its strongest point is a
  cleaner information model plus comparable held-out performance.

## Deterministic Check

Big MLP v3 deterministic 50-game check:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --games 50 --seeds 0 50 100 --anchors heuristic oracle --names v19_bigmlp_v3_det --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --out runs\eval_league\v19_bigmlp_v3_50g_det.jsonl
```

The first deterministic run completed seeds 0/50, then stopped before seed 100. The missing row
was completed separately:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --games 50 --seeds 100 --anchors heuristic oracle --names v19_bigmlp_v3_det --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --out runs\eval_league\v19_bigmlp_v3_seed100_50g_det.jsonl
```

Result:

```text
seed 0:   heuristic=0.540 oracle=0.230 combined=0.385
seed 50:  heuristic=0.630 oracle=0.360 combined=0.495
seed 100: heuristic=0.620 oracle=0.370 combined=0.495
mean:     heuristic=0.597 oracle=0.320 combined=0.458
```

Readout:

- Deterministic policy is below explore policy (`combined=0.458` vs `0.535`).
- Continue reporting this candidate with `--explore`; switching to deterministic would hide
  strength rather than reduce variance.

## Big MLP Checkpoint 20 Recheck

Command:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 50 --seeds 0 50 100 --anchors heuristic oracle --names v19_bigmlp_v3_ckpt20 --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\checkpoint_20 --out runs\eval_league\v19_bigmlp_v3_checkpoint20_50g_explore.jsonl
```

Result:

```text
seed 0:   heuristic=0.740 oracle=0.160 combined=0.450
seed 50:  heuristic=0.820 oracle=0.420 combined=0.620
seed 100: heuristic=0.760 oracle=0.300 combined=0.530
mean:     heuristic=0.773 oracle=0.293 combined=0.533 std=0.069
```

Readout:

- `checkpoint_20` is not cleaner than `best_checkpoint`: similar mean, worse variance, lower oracle mean.
- Keep `best_checkpoint` as the v19 Big MLP v3 candidate.

## Old V15 Recheck

Command:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full.yaml --action-mask --explore --games 100 --seeds 0 50 100 --anchors heuristic oracle --names v15_bigmlp_old --checkpoints runs\retrain_v15_bigmlp_partial_oraclemix_seed100\best_checkpoint --out runs\eval_league\v15_bigmlp_100g_explore_recheck.jsonl
```

Result:

```text
seed 0:   heuristic=0.620 oracle=0.240 combined=0.430
seed 50:  heuristic=0.675 oracle=0.220 combined=0.448
seed 100: heuristic=0.745 oracle=0.240 combined=0.492
mean:     heuristic=0.680 oracle=0.233 combined=0.457 std=0.026
```

Promotion readout:

- v19 Big MLP v3 100-game mean: `combined=0.535`, `heuristic=0.733`, `oracle=0.337`.
- v15 Big MLP old 100-game mean: `combined=0.457`, `heuristic=0.680`, `oracle=0.233`.
- v19 Big MLP v3 is now the main candidate: cleaner information model and better held-out
  primary score under the same seed/games protocol.

Old v15 hard smoke:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full.yaml --action-mask --explore --games 10 --seeds 0 50 100 --anchors heuristic oracle --hard-anchors oracle_search --names v15_bigmlp_old --checkpoints runs\retrain_v15_bigmlp_partial_oraclemix_seed100\best_checkpoint --out runs\eval_league\v15_bigmlp_hard_10g_explore_recheck.jsonl
```

Result:

```text
v15_bigmlp_old: oracle_search_mean=0.100
v19_bigmlp_v3: oracle_search_mean=0.200
```

This hard comparison is small-sample only, but it does not contradict the primary-metric
promotion.

## Route 3: V3 Population Response

Planned command:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 10 --action-mask --fcnet-hiddens 1024 1024 512 --fcnet-activation relu --learning-rate 0.00001 --entropy-coeff 0.002 --seed 220 --init-checkpoint runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --league-scripted heuristic oracle_mix --league-checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint runs\retrain_v19_belief_v3_transformer_self_seed201\best_checkpoint --league-names v19_bigmlp_v3 v19_transformer_v3 --league-probs 0.25 0.20 0.30 0.25 --league-explore --out-dir runs\league_v20_belief_v3_bigmlp_response_seed220 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

Rationale:

- Keep all learned opponents on the v3 observation contract.
- Start from the promoted Big MLP v3 candidate.
- Use peer pressure from the Transformer v3 checkpoint without mixing v2/v3 policies in the
  same cross-play evaluator.

Result:

```text
iteration 5:  heuristic=0.767 oracle=0.333 combined=0.550  <-- best_checkpoint
iteration 10: heuristic=0.633 oracle=0.200 combined=0.417
```

50-game primary evaluation:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 50 --seeds 0 50 100 --anchors heuristic oracle --names v20_bigmlp_v3_response --checkpoints runs\league_v20_belief_v3_bigmlp_response_seed220\best_checkpoint --out runs\eval_league\v20_belief_v3_bigmlp_response_50g_explore.jsonl
```

Result:

```text
seed 0:   heuristic=0.620 oracle=0.330 combined=0.475
seed 50:  heuristic=0.610 oracle=0.360 combined=0.485
seed 100: heuristic=0.750 oracle=0.320 combined=0.535
mean:     heuristic=0.660 oracle=0.337 combined=0.498 std=0.026
```

Readout:

- V20 response is below v19 Big MLP v3 on primary anchors.
- It is not promoted. It may still be useful as a population member if cross-play is strong.

V3 cross-play:

```powershell
python -u scripts\eval_rllib_crossplay.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 30 --seeds 0 50 100 --names v19_bigmlp_v3 v19_transformer_v3 v20_bigmlp_response --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint runs\retrain_v19_belief_v3_transformer_self_seed201\best_checkpoint runs\league_v20_belief_v3_bigmlp_response_seed220\best_checkpoint --out runs\eval_league\v20_belief_v3_crossplay_30g.jsonl
```

Result:

```text
v19_bigmlp_v3:       cross_mean=0.506 cross_std=0.059
v19_transformer_v3:  cross_mean=0.572 cross_std=0.070
v20_bigmlp_response: cross_mean=0.503 cross_std=0.112
```

Readout:

- V20 does not add enough value; archive as a negative/neutral response result.
- V19 Transformer v3 is still useful as a population member despite lower anchor score.
- Current v3 population should include `v19_bigmlp_v3` and `v19_transformer_v3`, not V20.

## Route 4: Transformer Oracle-Mix Stabilization

This tried the optional Transformer follow-up after the formal v19 evaluation: start from the
v19 Transformer v3 checkpoint and run a short single-opponent `oracle_mix` fine-tune. This avoids
multi-teacher pressure while testing whether the Transformer's good peer cross-play can be turned
into better anchor strength.

Command:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 10 --opponent oracle_mix --action-mask --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --learning-rate 0.00001 --entropy-coeff 0.002 --seed 230 --init-checkpoint runs\retrain_v19_belief_v3_transformer_self_seed201\best_checkpoint --out-dir runs\retrain_v21_belief_v3_transformer_oraclemix_seed230 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

Result:

```text
iteration 5:  heuristic=0.633 oracle=0.167 combined=0.400
iteration 10: heuristic=0.700 oracle=0.200 combined=0.450  <-- best_checkpoint
```

Readout:

- V21 is rejected. Oracle-mix fine-tuning did not stabilize the Transformer; it damaged oracle
  robustness compared with the v19 Transformer v3 best checkpoint.
- Do not spend multi-seed evaluation budget on V21 unless a later run needs it as an explicit
  negative control.
- The useful Transformer role remains population diversity, not immediate promotion.

## Warning Notes

The remaining common training warnings are lower priority than model quality:

- The action-mask overflow warning was already fixed by using a finite mask logit floor
  (`-1e9`) instead of `FLOAT_MIN`.
- `Custom ModelV2 should accept all custom options as **kwargs` is addressed in
  `junqi/train/rllib_mask.py`.
- PyTorch's Transformer nested-tensor warning is caused by `norm_first=True`; changing it would
  change architecture behavior for existing checkpoints, so leave it alone.
- RLlib's `multi_gpu_train_one_step` and `compute_single_action` warnings are future
  compatibility warnings from the RLlib API surface. They do not invalidate current results, but
  should be handled during a future RLlib upgrade pass.
- `Install gputil for GPU system monitoring` is optional instrumentation only.
