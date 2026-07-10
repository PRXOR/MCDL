# Recovered Search And Parallel Evaluation

Date: 2026-07-03

## What changed

- Added `junqi.agents.recovered_search.RecoveredSearchAgent`.
- Added opponent factory support for:
  - `recovered_search`
  - `recovered_search:depth=2,top_k=6,time_limit_ms=200,tt_size=200000`
- Added process-parallel league evaluation in `scripts/eval_rllib_league.py`:
  - `--workers`
  - `--gpu-per-worker`
  - `--cpus-per-worker`
  - preserves `--resume` JSONL row skipping.
- Added `RecoveredBeliefSearchAgent` and opponent factory support for:
  - `recovered_belief_search`
  - `recovered_belief_search:depth=1,top_k=3,samples=3,min_agreement=0.67,min_margin=0.34,time_limit_ms=80`
- Added `scripts/train_oracle_bc.py --dataset-weights` for per-source loss weighting.

## Recovered algorithm mapping

The recovered Android engine is a concrete-board search engine:

1. Maintain or sample a hidden-information board for the acting side.
2. Search the concrete board with iterative deepening.
3. Use alpha-beta/PVS, transposition table, TT best-move ordering, and static material/positional tables.
4. Submit the best 7-byte move.

The implemented agent maps that into the current two-player API:

- iterative depth loop in `rank_actions()`
- PVS-style narrow-window re-search in `_search()`
- transposition table keyed by current player, root player, move count, owner bytes, and piece bytes
- TT best-action move-order boost
- tactical move ordering from immediate captures, flag capture, trades, and flag progress
- static evaluation with material, camps/rails, flag shell, engineer pressure, attack map, and mobility

This is intentionally full-information and should be treated like `oracle_search`: hard benchmark,
pressure opponent, and leaky teacher source. For non-leaky training labels, the same search core should
be wrapped by belief-consistent sampling.

## Verification

Commands run:

```powershell
python -m py_compile junqi\agents\recovered_search.py junqi\train\sb3_env.py scripts\eval_rllib_league.py scripts\train_rllib_ppo.py
python -m pytest tests\test_oracle_search.py -q
```

Result:

```text
9 passed
```

Single-action full-board smoke:

```text
RecoveredSearchAgent(depth=2, top_k=6, time_limit_ms=200)
legal=True elapsed_sec=0.206 legal_count=32
```

Parallel RLlib evaluation smoke:

```powershell
python -u scripts\eval_rllib_league.py `
  --config configs\junqi_full_belief_v3.yaml `
  --action-mask --explore `
  --games 1 --seeds 0 50 `
  --anchors random `
  --names v19_smoke `
  --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint `
  --workers 2 `
  --out runs\eval_league\smoke_parallel_eval_v19_random_1g.jsonl
```

Result:

```text
scheduled_rows=2 workers=2 device=cpu gpu_per_worker=0.0
v19_smoke seed=50 random=1.000 combined=1.000
v19_smoke seed=0  random=0.000 combined=0.000
```

## GPU utilization readout

Evaluation is mostly environment/search CPU work. A single game produces one policy inference at a
time, so the GPU naturally idles between legal move generation, board copies, opponent search, and
Python/Ray overhead.

The useful near-term fix is parallel row evaluation:

```powershell
python -u scripts\eval_rllib_league.py `
  --config configs\junqi_full_belief_v3.yaml `
  --action-mask --explore `
  --games 100 --seeds 0 50 100 `
  --anchors oracle_search oracle `
  --hard-anchors recovered_search:depth=2,top_k=6,time_limit_ms=200 `
  --names v19 `
  --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint `
  --workers 3 `
  --device cuda `
  --gpu-per-worker 1 `
  --resume `
  --out runs\eval_league\v19_recovered_search_hard_100g.jsonl
```

Ray local `num_gpus` must be an integer, so `--gpu-per-worker 1` means each worker's Ray instance
can see one GPU. Multiple process workers can still share the same physical GPU; reduce `--workers`
if GPU memory becomes the limiter. Use more workers only when CPU cores and GPU memory both have
headroom.

## 100-game results

Protocol:

```text
games=100
seeds=0,50,100
primary anchors=oracle_search, oracle
hard anchor=recovered_search:depth=1,top_k=4,time_limit_ms=80,tt_size=50000
workers=3
device=cuda
```

Baseline:

```text
v19_baseline:
  oracle_search_mean=0.198
  oracle_mean=0.323
  combined_mean=0.261
  recovered_search_mean=0.163
```

Recovered-belief BC, full weight:

```text
v50_recoveredbelief_bc:
  dataset: v19 fake-human 10k + recovered_belief strict 135 non-leaky labels
  oracle_search_mean=0.153
  oracle_mean=0.323
  combined_mean=0.238
  recovered_search_mean=0.212
```

Readout: the recovered-belief labels transfer useful behavior against the new recovered-search
anchor, but they reduce the established `oracle_search` score. This is not promotable.

PPO continuation against recovered-search mix:

```text
v51_recoveredsearch_mix:
  init=v19
  opponent league=oracle_mix 0.85 + recovered_search 0.15
  iterations=3
  oracle_search_mean=0.175
  oracle_mean=0.292
  combined_mean=0.233
  recovered_search_mean=0.172
```

Readout: direct PPO pressure from recovered search did not improve the model. It adds target drift
without enough stable tactical signal.

Recovered-belief BC, low dataset weight:

```text
v52_recoveredbelief_w025:
  dataset_weights=1.0 for v19 fake-human, 0.25 for recovered-belief
  oracle_search_mean=0.178
  oracle_mean=0.268
  combined_mean=0.223
  recovered_search_mean=0.185
```

Readout: lowering recovered label weight preserved less of the recovered-search gain and still hurt
the primary hard score. Simple scalar reweighting is not sufficient.

## Recovered-main pivot

The research target was then changed: recovered search is the primary learning object, while old
`oracle_search`/`oracle` scores are secondary diagnostics.

Direct recovered-search BC:

```text
v53_recovered_bc:
  init=v50
  dataset=recovered_search:depth=1 top-4 rank labels vs oracle_mix, 1500 samples
  eval_mode=explore
  recovered_search(depth=1,time_limit=80)_mean=0.143
```

Readout: direct offline cloning from recovered labels pulled the policy off the game distribution.
The top-1 BC accuracy stayed very low, and recovered-play strength regressed.

Recovered-search PPO response:

```text
v54_ppo_vs_recovered:
  init=v50
  opponent=recovered_search:depth=1,top_k=4,time_limit_ms=80,tt_size=50000
  iterations=5

  explore eval:
    recovered_search(depth=1,time_limit=80)_mean=0.198

  deterministic eval:
    recovered_search(depth=1,time_limit=80)_mean=0.252
    seed0=0.260 seed50=0.250 seed100=0.245
```

Readout: v54 is the first clearly useful recovered-search response. The effect is hidden by
stochastic `--explore` evaluation, but deterministic play improves over v50_det:

```text
v50_det recovered_search(depth=1,time_limit=80)_mean=0.215
v54_det recovered_search(depth=1,time_limit=80)_mean=0.252
```

Stronger recovered-search check:

```text
anchor=recovered_search:depth=2,top_k=6,time_limit_ms=160,tt_size=100000
games=100
seeds=0,50,100
eval_mode=deterministic

v50_det:
  seed0=0.145 seed50=0.155 seed100=0.145 mean=0.148

v54_det:
  seed0=0.220 seed50=0.195 seed100=0.255 mean=0.223
```

Readout: the recovered-search PPO response generalizes to the stronger depth-2/time-limited
benchmark. For the recovered-main objective, v54 supersedes v50.

Recovered-search selfplay BC:

```text
v55_recovered_selfplay_bc:
  init=v50
  dataset=recovered_search vs recovered_search top-4 rank labels, 1500 samples
  recovered_search(depth=1,time_limit=80)_mean=0.137
```

Readout: offline BC remains the wrong primary mechanism even when the data distribution is closer.
The useful path is online PPO response against recovered search, evaluated deterministically.

## Low-LR Response Continuation

Continuation from v54 with lower learning rate and deterministic recovered evaluation:

```text
v56:
  init=v54
  lr=3e-6
  entropy=0.001
  iterations=6
  recovered_search(depth=1,time_limit=80)_mean=0.247
  seed0=0.165 seed50=0.295 seed100=0.280
```

Readout: not better than v54. The mean is close, but seed0 instability returned.

Zero-entropy continuation:

```text
v57:
  init=v54
  lr=1e-6
  entropy=0.0
  iterations=6

  recovered_search(depth=1,time_limit=80):
    seed0=0.240 seed50=0.290 seed100=0.270 mean=0.267

  recovered_search(depth=2,time_limit=160):
    seed0=0.315 seed50=0.360 seed100=0.315 mean=0.330
```

Readout: v57 is the strongest recovered-main checkpoint so far. It improves both the cheap
depth-1 gate and the slower depth-2 confirmation gate.

Too-small continuation:

```text
v58:
  init=v57
  lr=5e-7
  entropy=0.0
  iterations=4
  recovered_search(depth=1,time_limit=80)_mean=0.243
  seed0=0.190 seed50=0.280 seed100=0.260
```

Readout: v58 regressed, so do not continue blindly from v57 with ever-smaller LR. Use v57 as the
current recovered-main base.

## Post-v57 Sweeps

Stronger depth-1 search opponent:

```text
v59:
  init=v57
  opponent=recovered_search:depth=1,top_k=6,time_limit_ms=120,tt_size=80000
  lr=1e-6
  entropy=0.0
  iterations=4
  recovered_search(depth=1,top_k=4,time_limit=80)_mean=0.247
  seed0=0.240 seed50=0.255 seed100=0.245
```

Readout: strengthening the training opponent along top-k/time did not improve the standard
recovered gate. Do not spend depth-2 confirmation compute on this branch.

Larger batch:

```text
v60:
  init=v57
  opponent=recovered_search:depth=1,top_k=4,time_limit_ms=80,tt_size=50000
  train_batch_size=4096
  minibatch_size=512
  lr=1e-6
  entropy=0.0
  iterations=4
  recovered_search(depth=1,top_k=4,time_limit=80)_mean=0.260
  seed0=0.285 seed50=0.315 seed100=0.180
```

Readout: larger batch did not beat v57 and still has seed instability. V57 remains the recovered-main
base.

## Research direction

Recommended sequence:

1. Use `recovered_search` as the main opponent for response training.
   - Current best recovered-response checkpoint: `runs\retrain_v57_v54_recoveredsearch_lr1e6_ent0_seed570`.
   - Evaluate recovered targets deterministically; stochastic `--explore` underreports strength.
2. Prefer online PPO response over offline recovered-search BC.
   - V53 and V55 show top-k imitation alone does not learn the tactical plan.
   - V54 and V57 show direct interaction with recovered search produces real recovered-anchor gains.
3. Keep `recovered_belief_search` for filtering and diagnostics.
   - It can find high-consensus tactical states, but should not be the sole training source.
4. For stronger gates, use slower depth-2 recovered search sparingly.
   - `depth=2,top_k=6,time_limit_ms=160` is too slow for broad sweeps with many parallel Ray
     instances; use `--workers 1 --resume` or split seeds manually.
5. Improve RLlib inference throughput.
   - Current `compute_single_action` warning is not result-breaking, but migrating to RLModule
     batched inference would reduce warning noise and make parallel evaluation more GPU-friendly.
