# Belief V3 ResNet Route

Date: 2026-07-01

## Rationale

The current `v19_bigmlp_v3` has about `10.65M` parameters, but it learns board topology from a
flat vector. The `v19_transformer_v3` is structurally better for global relations, but at about
`2.61M` parameters it is too small and has not stabilized under direct PPO fine-tuning.

The next architecture route is a board ResNet tower with a from/to action head:

```text
obs planes -> Conv stem -> residual board blocks -> per-cell from/to projections -> 60x60 logits
```

This keeps parameters in the same order as the best MLP while preserving spatial locality,
rail/camp/row structure, and global from-to action scoring.

Default ResNet size:

```text
--masked-resnet
--resnet-channels 224
--resnet-blocks 10
--resnet-head-dim 224
parameters ~= 10,095,697
```

## Implemented

- `junqi/train/rllib_mask.py`
  - Added `use_resnet` custom model path.
  - Added residual Conv2D tower with GroupNorm/GELU.
  - Added bilinear from/to action head for full 60x60 Junqi action spaces.
- `scripts/train_rllib_ppo.py`
  - Added `--masked-resnet`, `--resnet-channels`, `--resnet-blocks`, `--resnet-head-dim`,
    and `--resnet-dropout`.
- `scripts/train_oracle_bc.py`
  - Added the same ResNet options so expert-record BC and PPO use the same architecture.
- `tests/test_rllib_mask.py`
  - Added ResNet forward/value test.

## Smoke

Command:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 1 --opponent heuristic --action-mask --masked-resnet --resnet-channels 32 --resnet-blocks 1 --resnet-head-dim 32 --train-batch-size 128 --minibatch-size 64 --num-epochs 1 --learning-rate 0.0001 --seed 310 --out-dir runs\smoke_resnet_v3 --checkpoint-every 1
```

Result:

```text
[1/1] reward_mean=-1.3719999999999999 len_mean=87.0
checkpoint: runs\smoke_resnet_v3\checkpoint_1
```

This is only a build/train/save smoke. It is not a strength estimate.

## Evaluation Protocol

Low-count runs such as 5-game or 10-game `oracle_search + oracle` checks are smoke tests only.
They are useful for catching obviously broken candidates or deciding whether a direction deserves
more compute, but they are not strength estimates and must not be used for promotion decisions.

Promotion-grade comparison requires at least:

```text
games=100
seeds=0,50,100
same anchors, same config, same explore/action-mask mode
```

For the hard search benchmark, compare candidates against the active default under:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 100 --seeds 0 50 100 --anchors oracle_search oracle ...
```

Historical 5/10-game numbers below are retained as experiment trace only.

## Next Training Gate

Do not promote a ResNet from raw PPO alone unless it clears the same held-out anchor gate as
`v19_bigmlp_v3`. The preferred order is:

1. Import true human expert records into `.npz`.
2. BC warm-start ResNet on those records.
3. PPO fine-tune from the BC checkpoint.
4. Evaluate with 100 games x seeds `0, 50, 100` against `heuristic` and `oracle`.
5. Evaluate with 100 games x seeds `0, 50, 100` against `oracle_search` and `oracle` before
   treating the hard benchmark as evidence of strength.

BC command template:

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\expert_records\human_expert_v3.npz --hard-target --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 3 --batch-size 256 --learning-rate 0.00001 --out-dir runs\bc_v22_human_resnet_v3_seed320 --seed 320
```

PPO fine-tune template:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 20 --opponent oracle_mix --action-mask --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --train-batch-size 4096 --minibatch-size 512 --num-epochs 4 --learning-rate 0.00001 --entropy-coeff 0.0015 --seed 321 --init-checkpoint runs\bc_v22_human_resnet_v3_seed320 --out-dir runs\retrain_v22_belief_v3_resnet_seed321 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

Fallback if human records are unavailable:

- Use a tiny smoke only for build verification.
- Avoid treating generated teacher labels as proof of improvement; they are useful for plumbing
  and distillation experiments, not for promotion.

## V22-V24 Fake-Human Trial

Without true human records, this trial used the current default fog policy
`v19_bigmlp_v3` as a fake-human teacher. This is not a substitute for real expert records, but it
tests the ResNet BC -> PPO path end to end.

### Dataset 1: Explore 5k

```powershell
python -u scripts\generate_policy_dataset.py --config configs\junqi_full_belief_v3.yaml --checkpoint runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --games 80 --opponent oracle_mix --max-samples 5000 --seed 330 --explore --top-k 8 --out runs\policy_dataset\v19_bigmlp_v3_oraclemix_explore_5k_seed330.npz
```

Dataset:

```text
samples=5000
obs_shape=(5000, 2760)
label_legal_rate=1.000
leak_rate=0.000
```

BC:

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_explore_5k_seed330.npz --hard-target --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 3 --batch-size 256 --learning-rate 0.00003 --seed 331 --out-dir runs\bc_v22_fakehuman_resnet_v3_seed331 --checkpoint-every 1
```

Result:

```text
epoch 1: loss=2.7432 top1_acc=0.230
epoch 2: loss=2.1717 top1_acc=0.387
epoch 3: loss=1.7959 top1_acc=0.481
```

20-game x seeds `0, 50, 100` evaluation:

```text
heuristic_mean=0.458
oracle_mean=0.100
combined_mean=0.279
```

Readout: explore labels are useful for pipeline validation, but too noisy/small for strength.

### Dataset 2: Deterministic 10k

```powershell
python -u scripts\generate_policy_dataset.py --config configs\junqi_full_belief_v3.yaml --checkpoint runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --games 160 --opponent oracle_mix --max-samples 10000 --seed 332 --top-k 8 --out runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz
```

BC continued from V22:

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz --hard-target --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 5 --batch-size 256 --learning-rate 0.00002 --seed 333 --init-checkpoint runs\bc_v22_fakehuman_resnet_v3_seed331 --out-dir runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --checkpoint-every 1
```

Result:

```text
epoch 1: loss=0.7271 top1_acc=0.803
epoch 2: loss=0.3551 top1_acc=0.913
epoch 3: loss=0.2253 top1_acc=0.947
epoch 4: loss=0.1416 top1_acc=0.973
epoch 5: loss=0.0922 top1_acc=0.986
```

20-game x seeds `0, 50, 100` evaluation:

```text
heuristic_mean=0.592
oracle_mean=0.225
combined_mean=0.408
```

Readout: deterministic fake-human labels are much easier to imitate, but high train accuracy does
not transfer directly to anchor strength.

### V24 PPO Fine-Tune

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 5 --opponent oracle_mix --action-mask --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --train-batch-size 2048 --minibatch-size 256 --num-epochs 2 --learning-rate 0.00001 --entropy-coeff 0.0015 --seed 334 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\retrain_v24_fakehuman_resnet_v3_ppo_seed334 --checkpoint-every 5 --eval-every 5 --eval-games 20 --eval-explore --best-checkpoint-metric combined --early-stop-patience 1
```

Training eval at iteration 5:

```text
heuristic=0.925
oracle=0.275
combined=0.600
```

Independent 50-game x seeds `0, 50, 100` evaluation:

```text
seed 0:   heuristic=0.720 oracle=0.260 combined=0.490
seed 50:  heuristic=0.650 oracle=0.260 combined=0.455
seed 100: heuristic=0.630 oracle=0.260 combined=0.445
mean:     heuristic=0.667 oracle=0.260 combined=0.463 std=0.019
```

Readout:

- V24 is not promoted. The independent evaluation is well below `v19_bigmlp_v3`
  (`combined=0.535` in the 100-game primary evaluation).
- The pipeline is valid: fake-human BC learns the teacher distribution and PPO can improve from
  the raw BC checkpoint.
- The data is not yet strong enough: 10k deterministic fake-human samples overfit imitation
  accuracy without preserving enough decision quality.
- Next fake-human scale-up should use more diverse records and held-out validation, not just more
  epochs on the same deterministic 10k.

## V25-V27 Deep OracleSearch Fake-Human Trial

This trial follows the stricter fake-human hypothesis: generate labels from a deeper
`OracleSearchAgent` and use the original depth-2 `oracle_search` as a primary evaluation anchor
instead of `heuristic`.

Evaluation standard for this trial:

```text
primary anchors: oracle_search(depth=2, top_k=8), oracle
combined_score: mean(primary anchors)
```

The evaluator can express this as:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 5 --seeds 0 50 100 --anchors oracle_search oracle ...
```

Depth-2 `oracle_search` is much slower than `heuristic`, so early gates use very small game
counts. These are smoke estimates, not promotion-grade evaluations.

### Data Generation

Initial attempt:

```powershell
python -u scripts\generate_agent_dataset.py --config configs\junqi_full_belief_v3.yaml --teacher oracle_search:depth=3,top_k=8 --opponent oracle_mix --games 20 --max-samples 500 --seed 340 --out runs\policy_dataset\oracle_search_d3_oraclemix_500_seed340.npz
```

This was too slow: 500 samples did not finish within 10 minutes and the process was stopped.

Narrowed teacher:

```powershell
python -u scripts\generate_agent_dataset.py --config configs\junqi_full_belief_v3.yaml --teacher oracle_search:depth=3,top_k=4 --opponent oracle_mix --games 30 --max-samples 500 --seed 342 --out runs\policy_dataset\oracle_search_d3k4_oraclemix_500_seed342.npz
```

Result:

```text
samples=500
teacher=oracle_search:depth=3,top_k=4
opponent=oracle_mix
leak_rate=1.000
```

The labels are full-information search labels, so they are marked leaky. In this experiment they
were intentionally used with `--leaky-weight 1.0`.

### V25: Search-Only Correction

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\oracle_search_d3k4_oraclemix_500_seed342.npz --hard-target --leaky-weight 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 8 --batch-size 128 --learning-rate 0.00001 --seed 343 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v25_oraclesearch_d3k4_resnet_v3_seed343 --checkpoint-every 2
```

Result:

```text
epoch 8: loss=2.0536 top1_acc=0.508
```

Partial 20-game evaluation with `oracle_search + oracle` completed seeds `0` and `50` before the
run was stopped for cost:

```text
seed 0:  oracle_search=0.000 oracle=0.000 combined=0.000
seed 50: oracle_search=0.000 oracle=0.000 combined=0.000
```

Readout: 500 deep-search samples alone are too small and destabilize the policy.

### Baseline Under New Standard

For scale, current default `v19_bigmlp_v3` under the new smoke standard:

```text
games=5, seeds=0/50/100
oracle_search_mean=0.133
oracle_mean=0.267
combined_mean=0.200
```

### V26: Mixed Fake-Human + Deep Search BC

The search-only dataset has a different top-k width from learned-policy datasets. `train_oracle_bc.py`
now pads top-k arrays so mixed `.npz` datasets can train together.

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_500_seed342.npz --hard-target --leaky-weight 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 344 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v26_mixed_oraclesearch_d3_resnet_v3_seed344 --checkpoint-every 1
```

Result:

```text
samples=10500
leak_rate=0.048
epoch 1: loss=0.3103 top1_acc=0.949
epoch 2: loss=0.2116 top1_acc=0.957
```

Independent 5-game x seeds `0, 50, 100` evaluation:

```text
oracle_search_mean=0.200
oracle_mean=0.367
combined_mean=0.283
combined_std=0.103
```

Readout: mixed BC is the best signal in this trial and beats the tiny v19 smoke under the new
standard, but the sample is too small/noisy for promotion.

### V27: Short PPO From V26

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 3 --opponent oracle_mix --action-mask --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --train-batch-size 2048 --minibatch-size 256 --num-epochs 2 --learning-rate 0.00001 --entropy-coeff 0.0015 --seed 345 --init-checkpoint runs\bc_v26_mixed_oraclesearch_d3_resnet_v3_seed344 --out-dir runs\retrain_v27_mixed_oraclesearch_d3_resnet_ppo_seed345 --checkpoint-every 3 --eval-every 3 --eval-games 5 --eval-explore --eval-anchors oracle_search oracle --best-checkpoint-metric combined --early-stop-patience 1
```

Training eval:

```text
oracle_search=0.200
oracle=0.400
combined=0.300
```

Independent 5-game x seeds `0, 50, 100` evaluation:

```text
oracle_search_mean=0.067
oracle_mean=0.200
combined_mean=0.133
combined_std=0.094
```

Readout:

- V27 is not promoted. The PPO step did not survive independent smoke evaluation.
- V26 is the useful artifact from this trial, but still only a weak candidate signal.
- Deeper OracleSearch labels are expensive; scaling should prioritize better batching/caching or
  generating a larger offline dataset before more PPO.

## V28 Parallel Deep-Search Scaling Probe

`scripts/generate_agent_dataset.py` now supports `--workers` for parallel scripted data generation.
This is important because depth-3 search is CPU-bound and expensive.

Parallel smoke:

```powershell
python -u scripts\generate_agent_dataset.py --config configs\junqi_full_belief_v3.yaml --teacher heuristic --opponent random --games 4 --max-samples 20 --seed 350 --workers 2 --out runs\policy_dataset\smoke_parallel_heuristic_20_seed350.npz
```

Depth-3 generation:

```powershell
python -u scripts\generate_agent_dataset.py --config configs\junqi_full_belief_v3.yaml --teacher oracle_search:depth=3,top_k=4 --opponent oracle_mix --games 48 --max-samples 800 --seed 351 --workers 4 --out runs\policy_dataset\oracle_search_d3k4_oraclemix_800_seed351_w4.npz
```

Result:

```text
samples=800
workers=4
elapsed ~= 220s
label_legal_rate=1.000
leak_rate=1.000
```

This is a meaningful throughput improvement over the earlier single-process run
(`500` samples in about `336s`), but depth-3 search remains expensive.

V28 mixed BC used:

```text
10k v19 deterministic fake-human samples
500 depth-3 search samples from seed 342
800 depth-3 search samples from seed 351
total samples=11300
leak_rate=0.115
```

Command:

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_500_seed342.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_800_seed351_w4.npz --hard-target --leaky-weight 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 3 --batch-size 256 --learning-rate 0.00001 --seed 352 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v28_mixed_oraclesearch_d3_1300_resnet_v3_seed352 --checkpoint-every 1
```

BC result:

```text
epoch 1: loss=0.5577 top1_acc=0.892
epoch 2: loss=0.4029 top1_acc=0.906
epoch 3: loss=0.3153 top1_acc=0.923
```

Independent 5-game x seeds `0, 50, 100` evaluation with `oracle_search + oracle`:

```text
oracle_search_mean=0.067
oracle_mean=0.367
combined_mean=0.217
combined_std=0.062
```

Readout:

- V28 is not promoted.
- Increasing depth-3 search share from `4.8%` to `11.5%` did not improve the depth-2 search
  anchor. It preserved oracle score but weakened `oracle_search` score relative to V26.
- The issue is likely distribution/label mismatch, not only sample count. Full-info search labels
  can be sharp corrections, but too much direct hard-target BC pulls the policy away from robust
  fog-of-war behavior.
- Next search-data attempt should use weighting or soft mixing, for example lower effective
  weight for leaky depth-3 labels, or train a value/ranking auxiliary rather than hard action BC.

## V29 Weighted Deep-Search Labels

V29 tested the hypothesis from V28: use depth-3 full-info labels as a lower-weight correction
rather than equal-weight hard commands.

Command:

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_500_seed342.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_800_seed351_w4.npz --hard-target --leaky-weight 0.35 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 353 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v29_mixed_oraclesearch_d3_weight035_resnet_v3_seed353 --checkpoint-every 1
```

BC result:

```text
epoch 1: loss=0.2668 top1_acc=0.896
epoch 2: loss=0.1947 top1_acc=0.904
```

Independent 5-game x seeds `0, 50, 100` evaluation with `oracle_search + oracle`:

```text
oracle_search_mean=0.267
oracle_mean=0.200
combined_mean=0.233
combined_std=0.062
```

Readout:

- V29 is not promoted, but it is the best variant on the `oracle_search(depth=2)` anchor.
- Lower-weight depth-3 labels appear to transfer better to the depth-2 search benchmark than
  equal-weight labels.
- The tradeoff is weaker `oracle` score, so future runs should tune the leaky/search-label weight
  and perhaps use a separate search-ranking loss instead of pure hard-target BC.

## V30-V32 Search-Label Weight Grid

This grid reused the same dataset as V29:

```text
10k v19 deterministic fake-human samples
1300 depth-3 oracle_search samples
leak_rate=0.115
init=runs\bc_v23_fakehuman_resnet_v3_det10k_seed333
```

The variable was `--leaky-weight`, which controls the effective weight of full-info depth-3
search labels.

### V30: leaky-weight 0.15

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_500_seed342.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_800_seed351_w4.npz --hard-target --leaky-weight 0.15 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 354 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v30_mixed_oraclesearch_d3_weight015_resnet_v3_seed354 --checkpoint-every 1
```

Result:

```text
epoch 2: loss=0.1180 top1_acc=0.901
oracle_search_mean=0.067
oracle_mean=0.300
combined_mean=0.183
```

### V31: leaky-weight 0.25

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_500_seed342.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_800_seed351_w4.npz --hard-target --leaky-weight 0.25 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 355 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v31_mixed_oraclesearch_d3_weight025_resnet_v3_seed355 --checkpoint-every 1
```

Result:

```text
epoch 2: loss=0.1578 top1_acc=0.903
oracle_search_mean=0.233
oracle_mean=0.233
combined_mean=0.233
```

### V32: leaky-weight 0.50

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_500_seed342.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_800_seed351_w4.npz --hard-target --leaky-weight 0.50 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 356 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v32_mixed_oraclesearch_d3_weight050_resnet_v3_seed356 --checkpoint-every 1
```

5-game x seeds `0, 50, 100` result:

```text
oracle_search_mean=0.133
oracle_mean=0.467
combined_mean=0.300
```

10-game x seeds `0, 50, 100` recheck:

```text
oracle_search_mean=0.167
oracle_mean=0.233
combined_mean=0.200
combined_std=0.071
```

Readout:

- V32's 5-game result was optimistic; the 10-game recheck fell back to roughly the v19 smoke
  baseline under the new `oracle_search + oracle` standard.
- V31 is the most balanced weight in this grid.
- V29 still has the best `oracle_search` mean (`0.267`) but sacrifices oracle score.
- None of V30-V32 should be promoted. The useful conclusion is that depth-3 labels need careful
  weighting, and 5-game search-anchor smoke is too noisy for promotion decisions.

## V33-V34 Top-K Search Ranking

The next step changed the representation of depth-3 search data. Instead of storing only a hard
best action, `OracleSearchAgent.rank_actions()` now exposes searched top-k actions and scores.
`scripts/generate_agent_dataset.py` can save those top-k targets with:

```text
--top-k 4 --score-mode rank
```

Rank mode stores scores as `0, -1, -2, -3`, avoiding raw full-info value-scale problems.

Generation:

```powershell
python -u scripts\generate_agent_dataset.py --config configs\junqi_full_belief_v3.yaml --teacher oracle_search:depth=3,top_k=4 --opponent oracle_mix --games 48 --max-samples 800 --seed 361 --workers 4 --top-k 4 --score-mode rank --out runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_800_seed361_w4.npz
```

Result:

```text
samples=800
topk_actions_shape=(800, 4)
topk_scores=[0, -1, -2, -3]
label_legal_rate=1.000
leak_rate=1.000
```

### V33: Search-Only Soft Top-K

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_800_seed361_w4.npz --leaky-weight 0.35 --target-temperature 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 4 --batch-size 128 --learning-rate 0.00001 --seed 362 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v33_oraclesearch_d3_top4rank_soft_resnet_v3_seed362 --checkpoint-every 1
```

Result:

```text
epoch 4: loss=2.2176 top1_acc=0.487
oracle_search_mean=0.067
oracle_mean=0.000
combined_mean=0.033
```

Readout: search-only soft targets still pull the policy off the playable fog-policy distribution.

### V34: Mixed Learned-Policy Soft Target + Search Rank Regularizer

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_800_seed361_w4.npz --leaky-weight 0.25 --target-temperature 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 363 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v34_mixed_v19_oraclesearch_top4rank_soft_resnet_v3_seed363 --checkpoint-every 1
```

BC result:

```text
samples=10800
leak_rate=0.074
epoch 1: loss=1.5490 top1_acc=0.868
epoch 2: loss=1.3030 top1_acc=0.908
```

Search-standard 5-game x seeds `0, 50, 100`:

```text
oracle_search_mean=0.400
oracle_mean=0.467
combined_mean=0.433
```

Search-standard 10-game x seeds `0, 50, 100` recheck:

```text
oracle_search_mean=0.150
oracle_mean=0.367
combined_mean=0.258
```

For comparison, `v19_bigmlp_v3` under the same 10-game search standard:

```text
oracle_search_mean=0.100
oracle_mean=0.333
combined_mean=0.217
```

Old primary 20-game x seeds `0, 50, 100`:

```text
heuristic_mean=0.733
oracle_mean=0.300
combined_mean=0.517
```

Readout:

- V34 is the strongest positive signal in the ResNet/search-regularizer line so far.
- It does not replace `v19_bigmlp_v3`: old primary combined is still lower than v19's
  100-game result (`0.517` vs `0.535`) and the search-standard sample is still small.
- The useful recipe is now clear: learned-policy soft distillation keeps the fog policy playable,
  while depth-3 search top-k rank acts as a regularizer.
- Do not run short PPO blindly from V34 yet; previous ResNet PPO steps overfit training eval and
  regressed under independent smoke. The next better step is more top-k rank search data or
  target-temperature/weight tuning around the V34 recipe.

## V35-V37 Top-K Rank Tuning

These runs tuned the V34 recipe while keeping the same datasets:

```text
runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz
runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_800_seed361_w4.npz
init=runs\bc_v23_fakehuman_resnet_v3_det10k_seed333
```

### Temperature

V35 used a smoother search rank target:

```text
target_temperature=2.0
leaky_weight=0.25
epoch 2: loss=1.8352 top1_acc=0.867
oracle_search_mean=0.200
oracle_mean=0.067
combined_mean=0.133
```

V36 used a sharper search rank target:

```text
target_temperature=0.7
leaky_weight=0.25
epoch 2: loss=0.9944 top1_acc=0.920
oracle_search_mean=0.133
oracle_mean=0.067
combined_mean=0.100
```

Readout: V34's `target_temperature=1.0` is better than both smoother and sharper variants.

### Search Weight

V37 kept `target_temperature=1.0` and lowered search-label weight:

```text
leaky_weight=0.15
epoch 2: loss=1.2874 top1_acc=0.903
oracle_search_mean=0.133
oracle_mean=0.400
combined_mean=0.267
```

Readout:

- Lowering the search regularizer weight preserves oracle score but weakens the search anchor.
- V34 remains the best overall signal in this family:

```text
target_temperature=1.0
leaky_weight=0.25
10-game search-standard combined_mean=0.258
old-primary 20-game combined_mean=0.517
```

No V35-V37 run is promoted.

## V38 Search-Data Share Expansion

This run tested whether V34 improves simply by adding more depth-3/top-4 rank search data.

Additional generation:

```powershell
python -u scripts\generate_agent_dataset.py --config configs\junqi_full_belief_v3.yaml --teacher oracle_search:depth=3,top_k=4 --opponent oracle_mix --games 96 --max-samples 1600 --seed 370 --workers 4 --top-k 4 --score-mode rank --out runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_1600_seed370_w4.npz
```

Result:

```text
samples=1600
topk_actions_shape=(1600, 4)
label_legal_rate=1.000
leak_rate=1.000
```

Training mixed the same learned-policy 10k dataset with both search-rank datasets:

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_800_seed361_w4.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_1600_seed370_w4.npz --leaky-weight 0.25 --target-temperature 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 371 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v38_mixed_top4rank_2400_resnet_v3_seed371 --checkpoint-every 1
```

BC result:

```text
samples=12400
leak_rate=0.194
epoch 1: loss=1.6285 top1_acc=0.772
epoch 2: loss=1.3907 top1_acc=0.814
```

Search-standard 5-game x seeds `0, 50, 100`:

```text
oracle_search_mean=0.067
oracle_mean=0.133
combined_mean=0.100
combined_std=0.082
```

Readout:

- V38 is not promoted.
- Expanding the leaky depth-3 search-rank share from V34's `7.4%` to `19.4%` hurt both
  `oracle_search` and `oracle` anchors.
- This confirms that full-information search data is useful only as a small tactical regularizer
  unless it is converted into a belief-consistent target. More search samples alone do not solve
  the hidden-information distribution mismatch.
- The next promising direction is not larger search-data share. Prefer either:
  - keep search-rank examples near the V34 share and add more non-leaky learned-policy/fake-human
    diversity;
  - make search ranking a separate auxiliary loss with explicit weight control instead of
    intermixing samples;
  - distill search only on states where the searched top action agrees with the fog-policy
    candidate set or passes a belief-consistency filter.

## V39-V40 Auxiliary Search-Rank Loss

`scripts/train_oracle_bc.py` now supports:

```text
--leaky-loss-mode auxiliary
--leaky-aux-weight <weight>
```

Default behavior remains `--leaky-loss-mode weighted`, preserving all older BC commands. In
auxiliary mode, non-leaky rows define the main BC loss and leaky top-k rows add a separately
weighted ranking regularizer.

### V39: 2400 Search-Rank Rows, Auxiliary Weight 0.03

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_800_seed361_w4.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_1600_seed370_w4.npz --leaky-loss-mode auxiliary --leaky-aux-weight 0.03 --leaky-weight 0.25 --target-temperature 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 372 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v39_auxrank_2400_w003_resnet_v3_seed372 --checkpoint-every 1
```

Result:

```text
samples=12400
leak_rate=0.194
epoch 1: loss=1.5959 top1_acc=0.764
epoch 2: loss=1.3680 top1_acc=0.809
oracle_search_mean=0.200
oracle_mean=0.133
combined_mean=0.167
```

Readout: auxiliary loss reduced the V38 damage to `oracle_search`, but oracle strength remained
weak. More leaky data is still not a useful direction in this simple form.

### V40: 800 Search-Rank Rows, Auxiliary Weight 0.03

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_800_seed361_w4.npz --leaky-loss-mode auxiliary --leaky-aux-weight 0.03 --leaky-weight 0.25 --target-temperature 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 373 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v40_auxrank_800_w003_resnet_v3_seed373 --checkpoint-every 1
```

Result:

```text
samples=10800
leak_rate=0.074
epoch 1: loss=1.6136 top1_acc=0.875
epoch 2: loss=1.3586 top1_acc=0.907
oracle_search_mean=0.200
oracle_mean=0.200
combined_mean=0.200
```

Readout:

- V39 and V40 are not promoted.
- The auxiliary-loss tool is useful for future controlled experiments, but the simple
  top-k auxiliary objective did not beat V34's weighted small-share recipe.
- V34 remains the best ResNet/search candidate. The next attempt should keep V34's recipe and
  improve data quality: more non-leaky learned-policy diversity, true human records, or a
  belief-consistency filter for search labels before they affect training.

## V41 Fog-Policy Agreement Filter

`scripts/filter_search_dataset_by_policy.py` filters leaky search rows by requiring the search
teacher's top action to appear in a fog-of-war policy's legal top-N actions for the same
observation and mask.

Filtering with `v19_bigmlp_v3` and `policy_top_n=8`:

```powershell
python -u scripts\filter_search_dataset_by_policy.py --config configs\junqi_full_belief_v3.yaml --checkpoint runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --dataset runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_800_seed361_w4.npz --policy-top-n 8 --batch-size 256 --out runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_800_seed361_w4_v19top8.npz

python -u scripts\filter_search_dataset_by_policy.py --config configs\junqi_full_belief_v3.yaml --checkpoint runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --dataset runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_1600_seed370_w4.npz --policy-top-n 8 --batch-size 256 --out runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_1600_seed370_w4_v19top8.npz
```

Result:

```text
800-row dataset:  kept=170/800  keep_rate=0.212
1600-row dataset: kept=294/1600 keep_rate=0.184
combined kept search rows=464
```

This confirms the distribution-mismatch diagnosis: most full-information depth-3 search top
actions are not even in the current fog policy's top-8 candidates.

Training:

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_800_seed361_w4_v19top8.npz runs\policy_dataset\oracle_search_d3k4_oraclemix_top4rank_1600_seed370_w4_v19top8.npz --leaky-weight 0.5 --target-temperature 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 374 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v41_filteredtop8_464_w050_resnet_v3_seed374 --checkpoint-every 1
```

Result:

```text
samples=10464
leak_rate=0.044
epoch 1: loss=1.5375 top1_acc=0.899
epoch 2: loss=1.3037 top1_acc=0.921
oracle_search_mean=0.133
oracle_mean=0.300
combined_mean=0.217
```

Readout:

- V41 is not promoted.
- Filtering restores oracle robustness compared with V38-V40, but does not exceed V34 or the
  v19 search-standard baseline.
- The filter is still useful as a diagnostic and as a future data-quality gate. Current evidence
  says model improvement is bottlenecked more by non-leaky expert-quality data than by adding more
  full-info search labels.

## V42-V43 Belief-Consistent Search Labels

This step implemented a stricter search-label generator:

- `junqi/agents/belief_search.py`
  - `BeliefConsistentSearchAgent`
  - Samples multiple determinizations from the current player's v3 belief distribution.
  - Runs `OracleSearchAgent` on each sampled belief state.
  - Emits a label only when sampled searches reach top-action consensus.
- `scripts/generate_agent_dataset.py`
  - Added `--require-ranked-label` to skip states without consensus.
  - Added `--non-leaky-labels` for teachers that use only observation-consistent belief samples.

Data probe:

```powershell
python -u scripts\generate_agent_dataset.py --config configs\junqi_full_belief_v3.yaml --teacher belief_search:depth=2,top_k=4,samples=6,min_agreement=0.67,min_margin=0.34 --opponent oracle_mix --games 24 --max-samples 300 --seed 380 --workers 4 --top-k 4 --score-mode rank --require-ranked-label --non-leaky-labels --out runs\policy_dataset\belief_search_d2s6k4_consensus_300_seed380_w4_nonleaky.npz
```

Result:

```text
samples=122
skipped_unranked=883
consensus_keep_rate=0.121
leak_rate=0.000
```

Readout: strict belief-consensus labels are much cleaner than full-info search labels, but very
sparse. Only about `12.1%` of teacher states met the consensus threshold.

### V42: 122 Belief-Consensus Rows

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\belief_search_d2s6k4_consensus_300_seed380_w4_nonleaky.npz --target-temperature 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 381 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v42_beliefsearch_consensus122_resnet_v3_seed381 --checkpoint-every 1
```

5-game search-standard smoke:

```text
oracle_search_mean=0.200
oracle_mean=0.400
combined_mean=0.300
combined_std=0.216
```

10-game recheck:

```text
oracle_search_mean=0.067
oracle_mean=0.333
combined_mean=0.200
combined_std=0.082
```

### V43: Repeated Belief-Consensus Rows

Because the V42 labels are non-leaky, V43 repeated the same 122-row dataset 5 times to test
whether the clean labels were simply underweighted.

```text
samples=10610
leak_rate=0.000
effective belief-consensus share ~= 5.7%
oracle_search_mean=0.133
oracle_mean=0.200
combined_mean=0.167
```

Readout:

- V42 and V43 are not promoted.
- Strict belief-consistent search solved the leakage problem but exposed a coverage problem:
  labels are too sparse, and repetition overfits narrow tactical motifs.
- The next belief-search attempt should generate more diverse consensus data, not repeat the same
  rows. Better options are relaxed consensus with confidence stored per row, more games with
  parallel workers, or using consensus labels only as a validation/filtering signal for true human
  records.

## V44-V45 Relaxed Belief-Consensus With Confidence

This step changed belief-search datasets from binary keep/drop labels to confidence-weighted
labels:

- `BeliefConsistentSearchAgent.last_consensus_info` records `agreement`, `margin`, `samples`,
  and `accepted`.
- `scripts/generate_agent_dataset.py` saves `label_agreement`, `label_margin`, `label_samples`,
  and `sample_weight`.
- `scripts/train_oracle_bc.py` reads optional `sample_weight`; older datasets default to weight
  `1.0`.

Relaxed generation:

```powershell
python -u scripts\generate_agent_dataset.py --config configs\junqi_full_belief_v3.yaml --teacher belief_search:depth=2,top_k=4,samples=6,min_agreement=0.5,min_margin=0.17 --opponent oracle_mix --games 24 --max-samples 600 --seed 390 --workers 4 --top-k 4 --score-mode rank --require-ranked-label --non-leaky-labels --out runs\policy_dataset\belief_search_d2s6k4_relaxed_600_seed390_w4_nonleaky.npz
```

Result:

```text
samples=401
skipped_unranked=605
mean_sample_weight=0.384
agreement distribution:
  3/6: 136
  4/6: 138
  5/6: 81
  6/6: 46
```

### V44: Relaxed Belief-Consensus Rows

```text
checkpoint=runs\bc_v44_beliefsearch_relaxed401_weighted_resnet_v3_seed391
oracle_search_mean=0.067
oracle_mean=0.133
combined_mean=0.100
```

Readout: relaxed confidence-weighted belief labels were worse than strict labels. Low-consensus
rows still pull the policy off the useful fog distribution even when sample-weighted.

### V45: Belief Consensus Intersected With V19 Top-8

The relaxed belief dataset was further filtered by requiring the label to appear in
`v19_bigmlp_v3` legal top-8:

```powershell
python -u scripts\filter_search_dataset_by_policy.py --config configs\junqi_full_belief_v3.yaml --checkpoint runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --dataset runs\policy_dataset\belief_search_d2s6k4_relaxed_600_seed390_w4_nonleaky.npz --policy-top-n 8 --batch-size 256 --out runs\policy_dataset\belief_search_d2s6k4_relaxed_600_seed390_w4_nonleaky_v19top8.npz
```

Result:

```text
kept=100/401
keep_rate=0.249
checkpoint=runs\bc_v45_beliefsearch_relaxed_v19top8_100_resnet_v3_seed392
oracle_search_mean=0.133
oracle_mean=0.200
combined_mean=0.167
```

Readout:

- V44 and V45 are not promoted.
- Relaxing consensus increased coverage but reduced label quality.
- Intersecting with the v19 top-8 restored some stability but left too little signal.
- Current best use of belief-consistent search is as a high-precision filter/critic. To improve
  policy strength, it needs either many more diverse accepted states or true human records that
  can be validated by the belief-consensus critic.

## V46-V47 Larger Diverse Strict Belief-Consensus Set

This step generated more diverse strict accepted states instead of repeating the same small
belief-consensus dataset.

Generation recipe:

```text
teacher=belief_search:depth=2,top_k=4,samples=6,min_agreement=0.67,min_margin=0.34
top_k=4
score_mode=rank
require_ranked_label=true
non_leaky_labels=true
workers=4
```

New shards:

```text
runs\policy_dataset\belief_search_d2s6k4_strict_oraclemix_800_seed400_w4_nonleaky.npz
  samples=151 skipped=1869 mean_sample_weight=0.717

runs\policy_dataset\belief_search_d2s6k4_strict_heuristic_800_seed410_w4_nonleaky.npz
  samples=165 skipped=2005 mean_sample_weight=0.688

runs\policy_dataset\belief_search_d2s6k4_strict_oraclemix_800_seed420_w4_nonleaky.npz
  samples=165 skipped=2162 mean_sample_weight=0.690

runs\policy_dataset\belief_search_d2s6k4_strict_random_800_seed430_w4_nonleaky.npz
  samples=149 skipped=1686 mean_sample_weight=0.675
```

Combined with the earlier strict shard:

```text
accepted_total=752
skipped_total=8605
accept_rate=0.080
mean_sample_weight=0.742
leak_rate=0.000
```

Implementation note: during this generation pass, `BeliefConsistentSearchAgent.fallback_action()`
was added and `scripts/generate_agent_dataset.py` now uses it when no consensus label exists. This
avoids running belief sampling twice for skipped states.

### V46: Diverse 752 Strict Accepted Rows

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\policy_dataset\v19_bigmlp_v3_oraclemix_deterministic_10k_seed332.npz runs\policy_dataset\belief_search_d2s6k4_consensus_300_seed380_w4_nonleaky.npz runs\policy_dataset\belief_search_d2s6k4_strict_oraclemix_800_seed400_w4_nonleaky.npz runs\policy_dataset\belief_search_d2s6k4_strict_heuristic_800_seed410_w4_nonleaky.npz runs\policy_dataset\belief_search_d2s6k4_strict_oraclemix_800_seed420_w4_nonleaky.npz runs\policy_dataset\belief_search_d2s6k4_strict_random_800_seed430_w4_nonleaky.npz --target-temperature 1.0 --masked-resnet --resnet-channels 224 --resnet-blocks 10 --resnet-head-dim 224 --epochs 2 --batch-size 256 --learning-rate 0.00001 --seed 440 --init-checkpoint runs\bc_v23_fakehuman_resnet_v3_det10k_seed333 --out-dir runs\bc_v46_beliefsearch_strict_diverse752_resnet_v3_seed440 --checkpoint-every 1
```

Result:

```text
samples=10752
leak_rate=0.000
sample_weight_mean=0.982
epoch 1: loss=1.6386 top1_acc=0.869
epoch 2: loss=1.3917 top1_acc=0.895
```

5-game search-standard smoke:

```text
oracle_search_mean=0.200
oracle_mean=0.467
combined_mean=0.333
combined_std=0.047
```

10-game recheck:

```text
oracle_search_mean=0.133
oracle_mean=0.283
combined_mean=0.208
combined_std=0.051
```

100-game x seeds `0, 50, 100` promotion-grade recheck against `oracle_search + oracle`:

```text
v19_bigmlp_v3:
  seed 0:   oracle_search=0.170 oracle=0.190 combined=0.180
  seed 50:  oracle_search=0.180 oracle=0.320 combined=0.250
  seed 100: oracle_search=0.165 oracle=0.340 combined=0.253
  mean:     oracle_search=0.172 oracle=0.283 combined=0.228 std=0.034

v46_beliefsearch_strict_diverse752_resnet_bc:
  seed 0:   oracle_search=0.080 oracle=0.250 combined=0.165
  seed 50:  oracle_search=0.130 oracle=0.210 combined=0.170
  seed 100: oracle_search=0.145 oracle=0.220 combined=0.182
  mean:     oracle_search=0.118 oracle=0.227 combined=0.172 std=0.007
```

Output:

```text
runs\eval_league\v19_vs_v46_100g_search_oracle.jsonl
```

### V47: Diverse 752 Rows Repeated Once

V47 repeated the diverse strict accepted set once, raising its effective share.

```text
checkpoint=runs\bc_v47_beliefsearch_strict_diverse752x2_resnet_v3_seed441
samples=11504
leak_rate=0.000
epoch 2 top1_acc=0.855
oracle_search_mean=0.200
oracle_mean=0.267
combined_mean=0.233
combined_std=0.125
```

Readout:

- V46 and V47 are not promoted.
- Larger diverse strict belief-consensus data gives the best belief-search smoke so far
  (`v46` 5-game combined `0.333`), but the 100-game recheck is clearly below the v19
  search-standard baseline.
- Repeating the accepted set increases tactical pressure but weakens oracle robustness.
- The next large-scale attempt should increase unique accepted states again rather than repeat
  them, or use true human records and apply belief-consensus as a validation/weighting critic.
