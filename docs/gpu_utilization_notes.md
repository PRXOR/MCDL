# GPU Utilization Notes

Date: 2026-07-06

## Diagnosis

The low GPU utilization is not caused by CUDA being disabled. The current recovered-search training
loop is rollout/search bound:

- `RecoveredSearchAgent` opponent work is CPU-heavy.
- Single-agent env stepping is sequential inside each rollout worker.
- The GPU is used mainly during PPO learner updates, so utilization appears as short spikes.
- Before this update, `scripts/train_rllib_ppo.py` always called `ray.init(..., num_cpus=1)`, which
  prevented `--num-env-runners` from allocating real rollout workers.

## Code change

`scripts/train_rllib_ppo.py` now supports:

```text
--num-env-runners N
--num-cpus M
```

Ray initialization now uses:

```text
num_cpus = --num-cpus, or max(1, --num-env-runners + 1)
num_gpus = 1 when --device resolves to cuda
```

This makes RLlib rollout workers actually schedulable.

`scripts/eval_rllib_league.py` also now uses a lightweight policy loader for checkpoints that were
trained with env runners. Instead of restoring the full training Algorithm and its rollout workers,
it builds a local zero-worker PPO Algorithm and loads `policy_state.pkl` weights. This avoids
evaluation hangs caused by restoring many recovered-search rollout workers just to run inference.

## Measurements

All measurements used:

```text
init=runs\retrain_v57_v54_recoveredsearch_lr1e6_ent0_seed570
opponent=recovered_search:depth=1,top_k=4,time_limit_ms=80,tt_size=50000
device=cuda
fcnet_hiddens=1024,1024,512
fcnet_activation=relu
```

| config | seconds / iteration | avg GPU util | max GPU util | readout |
| --- | ---: | ---: | ---: | --- |
| 0 env runners, batch 2048, epochs 2 | 196.5 | not sampled | not sampled | baseline, CPU rollout bottleneck |
| 4 env runners, batch 2048, epochs 2 | ~57.0 | 3.33% | 64% | 2.7x faster than baseline |
| 8 env runners, batch 2048, epochs 2 | 48.1 | 1.95% | 20% | faster rollout, learner still short |
| 8 env runners, batch 2048, epochs 8 | 45.6 | 9.33% | 46% | better GPU duty cycle without hurting iteration time |
| 8 env runners, batch 4096, epochs 8 | 70.9 | 14.50% | 94% | best GPU utilization and better sample throughput |
| 12 env runners, batch 4096, epochs 8 | 90.0 incl. setup | 36.56% | 71% | best observed GPU duty; setup was 26s, so longer runs should amortize this |
| 16 env runners, batch 4096, epochs 8 | 94.2 incl. setup | 37.09% | 69% | no material gain over 12 runners; setup rose to 32s |

Formal branch:

```text
v62:
  init=v57
  env_runners=8
  train_batch_size=4096
  minibatch_size=512
  num_epochs=8
  lr=1e-6
  entropy=0.0
  iterations=4
```

Result:

```text
seed0 recovered depth1/time80 score=0.215
seed50 recovered depth1/time80 score=0.300
seed100 recovered depth1/time80 score=0.235
mean=0.250
```

Readout: v62 is useful as a throughput/GPU-utilization proof, but it is not promoted. The 100-game
mean is below v57.

The correct operating point depends on whether the target is pure wall-clock iteration speed or
GPU duty cycle. For recovered-main training on this 20C/28T machine, the best practical current
setting is 12 env runners:

```powershell
python -u scripts\train_rllib_ppo.py `
  --config configs\junqi_full_belief_v3.yaml `
  --opponent "recovered_search:depth=1,top_k=4,time_limit_ms=80,tt_size=50000" `
  --action-mask `
  --fcnet-hiddens 1024 1024 512 `
  --fcnet-activation relu `
  --train-batch-size 4096 `
  --minibatch-size 512 `
  --num-epochs 8 `
  --learning-rate 0.000001 `
  --entropy-coeff 0.0 `
  --device cuda `
  --num-env-runners 12 `
  --num-cpus 14
```

## Limits

Even after this change, average GPU utilization will not look like a supervised learning job because
the environment and recovered-search opponent remain CPU-bound. High peak utilization confirms that
the GPU is used during learner updates; low average utilization means the learner is waiting for CPU
rollouts.

Further improvements require one of:

- More rollout workers until CPU saturates.
- Batched/vectorized evaluation and rollout inference.
- Reducing recovered-search opponent CPU cost.
- Moving to a larger model or more learner epochs, accepting the risk of overfitting/less stable PPO.

## Evaluation Throughput Fix

Follow-up on 2026-07-06:

`scripts/eval_rllib_league.py` now supports resumable chunked evaluation:

```text
--games-per-chunk N
--resume
```

The chunking is game-seed/index consistent with full evaluation. `junqi/train/evaluate.py` now
accepts `start_index`, so chunked runs preserve the same base seeds and first/second-player
alternation as a single uninterrupted 100-game row.

Important limitation: chunking rebuilds agents at chunk boundaries. This is not promotion-equivalent
for stochastic or tie-breaking agents such as recovered search because their internal RNG sequence is
reset per chunk. Use chunked evaluation for smoke, crash recovery, and locating slow/failing chunks.
Use unchunked 100-game rows for final model comparisons.

Important implementation detail: with `--workers 1`, chunked evaluation loads the RLlib checkpoint
once, evaluates missing chunks in sequence, writes each chunk immediately, and writes a complete row
when all chunks are present. This was necessary because restarting Ray/checkpoint loading for every
chunk was too expensive: a 4-game smoke split into two 2-game chunks timed out after only the first
chunk when using process-per-chunk loading.

Smoke verification:

```text
python -u scripts\eval_rllib_league.py ^
  --config configs\junqi_full_belief_v3.yaml ^
  --checkpoints runs\retrain_v62_v57_parallel_b4096e8_seed625 ^
  --names v62_smoke_chunk ^
  --seeds 0 --games 4 --games-per-chunk 2 ^
  --device cpu --action-mask --anchors heuristic ^
  --out runs\eval_league\smoke_chunk_eval.jsonl --workers 1 --resume
```

Result:

```text
chunk 0+2: heuristic=0.500
chunk 2+2: heuristic=1.000
complete 4-game row: heuristic=0.750
```

No residual Python/Ray processes remained after the smoke run.
