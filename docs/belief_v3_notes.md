# Belief V3 Notes

Date: 2026-06-30

## Design Decision

`belief_version: 3` is not `v2 + more channels`.

The v2 layout already contains compact belief summaries at `[2P+7..2P+9]`:

- known engineer
- minimum possible rank
- known not mine/flag

Those summaries overlap semantically with per-piece candidate probabilities. v3 therefore
replaces those three summary channels with `P` candidate-probability channels, keeping the
common observation prefix unchanged.

Channel counts:

- v2: `2P + 13`
- v3: `3P + 10`

v3 layout:

- `[0..P-1]`: own identity planes
- `[P]`: opponent existence
- `[P+1..2P]`: revealed opponent identity
- `[2P..2P+6]`: turn/progress/move hints shared with v2
- `[2P+7..3P+6]`: hidden opponent candidate probabilities
- `[3P+7..3P+9]`: last-combat attacker rank, defender rank, result

Revealed opponent pieces are encoded only in revealed identity planes. Their candidate
probability channels stay zero to avoid duplicate contradictory evidence.

Dead opponent pieces are not public information. v3 must not subtract their true identity
from hidden candidate counts and must not expose their identity through recent-combat
channels. It does, however, track a viewer-specific candidate mask for each observed
opponent casualty. Those casualty masks are converted into expected dead counts and
renormalize the remaining hidden opponent probabilities.

## Current Implementation

Files:

- `junqi/game/config.py`: adds `belief_version`.
- `junqi/game/board.py`: tracks per-cell `belief_possible` masks and updates them after moves/combat.
- `junqi/game/encoding.py`: emits v2 or v3 layouts from the same board state.
- `junqi/train/rllib_mask.py`: CNN/Transformer models infer channel count from the actual observation space.

The v3 probability estimate is count-aware:

1. Start from configured per-side piece counts.
2. Subtract currently revealed surviving opponent pieces.
3. Apply each hidden cell's candidate mask.
4. Normalize probabilities globally with count priors, then per cell.

This is still an approximate belief model. It keeps a viewer-specific hidden-casualty
posterior, not a true-identity graveyard. Each player can infer their own dead pieces from
their setup and current board, but opponent dead pieces stay hidden.

Recent combat channels in v3 are also viewer-filtered:

- attacker-rank channel is filled only for the attacking player
- defender-rank channel is filled only for the defending player
- combat result channel remains visible, because win/loss/tie is observable from board state

v2 keeps its historical combat-channel semantics for old checkpoint comparability.

## Validation

Commands run:

```powershell
python -m pytest tests\test_encoding.py tests\test_env.py tests\test_full_junqi.py -q
python -m py_compile junqi\game\encoding.py junqi\game\board.py junqi\game\config.py junqi\train\rllib_mask.py scripts\eval_rllib_league.py
python -m pytest -q
```

Results:

```text
51 passed
116 passed
```

Smoke training:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 1 --opponent oracle_mix --action-mask --masked-cnn --train-batch-size 256 --minibatch-size 128 --num-epochs 1 --eval-every 0 --checkpoint-every 0 --device cpu --seed 27 --out-dir runs\smoke_belief_v3_casualty_rllib
```

Result:

```text
[1/1] reward_mean=0.8229999999999998 len_mean=144.0
[saved] Checkpoint(filesystem=local, path=runs\smoke_belief_v3_casualty_rllib)
```

Hard-anchor smoke evaluation:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 1 --seeds 0 --anchors heuristic oracle --hard-anchors oracle_search --names smoke_v3 --checkpoints runs\smoke_belief_v3_rllib --out runs\eval_league\smoke_belief_v3_hard_anchor.jsonl
```

Result:

```text
smoke_v3 seed=0 heuristic=0.000 oracle=0.000 combined=0.000 hard=[oracle_search=0.000]
```

This is only a pipeline smoke test, not a strength result.

## Warning Triage

Observed warnings:

- Ray future warning about accelerator environment variables: benign for CPU runs.
- RLlib `Custom ModelV2` warning: benign today; future cleanup is to accept model custom options as kwargs or migrate to RLModule.
- `Install gputil`: benign optional GPU monitoring dependency.
- RLlib `multi_gpu_train_one_step` deprecation: benign in current Ray, but should be tracked before upgrading Ray.
- `compute_single_action` deprecation during eval: benign now; medium-term migration target.
- protobuf/google upb Python 3.14 deprecation from tests: third-party compatibility warning on Python 3.12.

Fixed warning:

- `numpy RuntimeWarning: overflow encountered in reduce` came from RLlib debug summaries trying to average masked logits containing `FLOAT_MIN`.
  The mask now uses finite `-1e9` logits, which keeps illegal actions effectively blocked without overflowing summary statistics.

## Next Direction

Do not rerun old v2 checkpoints. Start a new v3 experiment from fresh training or from an
architecture-compatible initialization only if observation shape is explicitly handled.

Recommended first run:

- keep `heuristic/oracle` as primary training/eval anchors
- keep `oracle_search` as hard benchmark only
- use multiple final eval seeds (`0, 50, 100`) and report variance instead of selecting by one seed

## Pilot Result

Short pilot command:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 5 --opponent oracle_mix --action-mask --masked-cnn --train-batch-size 1024 --minibatch-size 256 --num-epochs 2 --learning-rate 3e-4 --entropy-coeff 0.003 --eval-every 5 --eval-games 20 --checkpoint-every 5 --device cpu --seed 26 --out-dir runs\rllib_mask_full_rules_v10_belief_v3_oraclemix_seed26_pilot
```

Training eval at iteration 5:

```text
vs_heuristic score=0.300
vs_oracle score=0.200
combined=0.250
```

Small multi-seed league eval:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 20 --seeds 0 50 100 --anchors heuristic oracle --hard-anchors oracle_search --names v10_belief_v3_pilot_i5 --checkpoints runs\rllib_mask_full_rules_v10_belief_v3_oraclemix_seed26_pilot\checkpoint_5 --out runs\eval_league\v10_belief_v3_pilot_i5.jsonl
```

Result:

```text
heuristic_mean=0.067 oracle_mean=0.017 combined_mean=0.042 combined_std=0.016
oracle_search_mean=0.000
```

This confirms the v3 pipeline runs, but the 5-iteration pilot is not a useful strength model.
`oracle_search` evaluation is substantially slower than heuristic/oracle and should remain a
periodic hard benchmark rather than a high-frequency training-loop metric.

Note: this pilot predates the hidden-casualty posterior refinement. It remains useful as a
pipeline check only; do not continue it as the main v3 training branch.
