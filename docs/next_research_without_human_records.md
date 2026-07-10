# Next Research Without Human Records

Date: 2026-07-03

## Current Facts

No candidate trained from fake-human, full-info search, or belief-consensus search has beaten the
active v3 default under promotion-grade evaluation.

Active default:

```text
v19_bigmlp_v3
checkpoint=runs/retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200/best_checkpoint
primary 100-game heuristic/oracle combined=0.535
hard 100-game oracle_search/oracle combined=0.228
```

Most important negative result:

```text
v46_beliefsearch_strict_diverse752_resnet_bc
100-game oracle_search/oracle combined=0.172
below v19 baseline=0.228
```

Therefore, without true human records, the next direction should not be "more teacher imitation"
from the same search labels. The bottleneck is not only label quantity; it is the mismatch between
hidden-information policy learning and labels produced from brittle search/determinization.

## Research Direction

### P0: Make Evaluation Reliable And Cheap Enough

Before more model training, improve measurement.

Required:

- Keep promotion-grade evaluation at `100 games x seeds 0,50,100`.
- Treat 5/10-game runs only as smoke.
- Add staged evaluation scripts that can resume from partial `.jsonl` rows.
- Add confidence intervals or paired seed deltas in reports.
- Maintain separate scoreboards:
  - primary: `heuristic + oracle`
  - hard: `oracle_search + oracle`
  - cross-play: v3 population

Reason: previous 5-game signals repeatedly inverted under 100-game evaluation.

### P1: Policy Improvement From V19, Not ResNet Imitation

Use `v19_bigmlp_v3` as the current best policy and continue improving it directly.

Preferred route:

```text
v19 checkpoint
-> short PPO continuation against oracle_mix / oracle_search_mix
-> promotion-grade eval
```

Constraints:

- Start from v19, not from ResNet BC checkpoints.
- Use low learning rate and short patience.
- Keep evaluation anchors fixed.
- Do not mix v2/v3 observation contracts.

Rationale: all ResNet imitation routes have failed to surpass v19. The best available policy is
still v19, so improvement should be policy-gradient continuation or league/self-play around v19.

### P2: Build A Stronger Non-Human League

Construct a small v3 league instead of one teacher.

Initial population:

```text
v19_bigmlp_v3
v19_transformer_v3
oracle
oracle_search(depth=2)
heuristic
random
```

Training opponent should be a weighted mixture, for example:

```text
v19 self/response: high weight
oracle_mix: medium weight
oracle_search(depth=2): low weight, pressure only
random/heuristic: low stabilizer
```

Goal: improve robustness without letting any single full-info teacher dominate the policy.

Important: this is not multi-teacher BC. It is online interaction against a controlled opponent
pool, where hidden-information feedback comes from actual game outcomes.

### P3: Use Belief-Consensus Search As Critic, Not Teacher

Belief-consensus search is useful but too sparse as a direct imitation source.

Use it for:

- filtering obviously bad generated labels;
- annotating states with tactical risk;
- selecting evaluation positions;
- weighting future human records if they become available;
- offline analysis of where v19 disagrees with stable belief-search actions.

Do not use it as the primary BC target unless accepted-state coverage becomes much larger and
100-game evaluation confirms benefit.

### P4: Generate Better Synthetic Data Only From Policy Trajectories

If synthetic data is needed, generate from v19 or league policies, not from search alone.

Useful datasets:

- v19 deterministic top-k over more seeds/opponents;
- v19 exploratory top-k with legal logits;
- response-policy trajectories after short PPO continuation;
- disagreement slices where v19, transformer, and belief-consensus differ.

Training use:

- distillation for architecture transfer only;
- validation and error analysis;
- initialization before PPO, not final promotion evidence.

### P5: Architecture Work Only After Policy Signal Improves

ResNet implementation is valid, but no ResNet checkpoint has surpassed v19.

Pause large ResNet sweeps unless:

- a stronger data source appears;
- v19 continuation produces a better checkpoint to distill;
- architecture transfer is needed for inference or future scalability.

Transformer route can be revisited only with larger capacity and better stabilization, but it
should also be gated by 100-game evaluation.

## Immediate Next Experiment

Run a conservative PPO continuation from v19.

Candidate name:

```text
v48_v19_ppo_continuation_oraclemix
```

Suggested command shape:

```powershell
python -u scripts\train_rllib_ppo.py --config configs\junqi_full_belief_v3.yaml --iterations 10 --opponent oracle_mix --action-mask --explore --train-batch-size 4096 --minibatch-size 512 --num-epochs 2 --learning-rate 0.000003 --entropy-coeff 0.001 --seed 480 --init-checkpoint runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --out-dir runs\retrain_v48_v19_continuation_oraclemix_seed480 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --eval-anchors heuristic oracle --best-checkpoint-metric combined --early-stop-patience 1
```

Promotion gate:

```powershell
python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 100 --seeds 0 50 100 --anchors heuristic oracle --names v19 v48 --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint runs\retrain_v48_v19_continuation_oraclemix_seed480\best_checkpoint --out runs\eval_league\v19_vs_v48_100g_primary.jsonl

python -u scripts\eval_rllib_league.py --config configs\junqi_full_belief_v3.yaml --action-mask --explore --games 100 --seeds 0 50 100 --anchors oracle_search oracle --names v19 v48 --checkpoints runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint runs\retrain_v48_v19_continuation_oraclemix_seed480\best_checkpoint --out runs\eval_league\v19_vs_v48_100g_hard.jsonl
```

Stop condition:

- If v48 fails primary 100-game, discard regardless of hard benchmark.
- If primary improves but hard regresses, keep as league member but do not promote default.
- Promote only if primary improves and hard does not regress meaningfully.

## First Continuation Results

### V48: Invalid Continuation Trial

V48 accidentally omitted `--fcnet-activation relu`. The v19 checkpoint was loaded into a model
with the same layer shapes but a different activation function (`tanh` default), so this was not a
valid continuation of v19.

100-game primary result:

```text
v19_bigmlp_v3:
  heuristic_mean=0.767 oracle_mean=0.280 combined_mean=0.523

v48_v19_continuation_oraclemix:
  heuristic_mean=0.328 oracle_mean=0.067 combined_mean=0.198
```

Readout: V48 is a configuration error and should not be used to judge the continuation route.

### V49: Valid ReLU Continuation

V49 reran the same idea with the original v19 architecture settings:

```text
fcnet_hiddens=1024,1024,512
fcnet_activation=relu
learning_rate=0.000003
num_epochs=2
opponent=oracle_mix
```

Training eval:

```text
eval@5:  heuristic=0.833 oracle=0.300 combined=0.567
eval@10: heuristic=0.683 oracle=0.167 combined=0.425
best_checkpoint=checkpoint_5
```

100-game primary result:

```text
v19_bigmlp_v3:
  heuristic_mean=0.738 oracle_mean=0.323 combined_mean=0.531 std=0.022

v49_v19_continuation_relu:
  heuristic_mean=0.750 oracle_mean=0.320 combined_mean=0.535 std=0.025
```

Readout: V49 is not clearly better than v19 on primary, but it is a valid continuation candidate.
It must pass the hard `oracle_search + oracle` 100-game comparison before it can be considered for
promotion or league inclusion.

100-game hard result:

```text
v19_bigmlp_v3:
  oracle_search_mean=0.172 oracle_mean=0.283 combined_mean=0.228 std=0.034

v49_v19_continuation_relu:
  oracle_search_mean=0.153 oracle_mean=0.300 combined_mean=0.227 std=0.019
```

Output:

```text
runs\eval_league\v19_vs_v49_100g_hard.jsonl
```

Readout: V49 does not meaningfully regress on the hard benchmark, but it also does not clearly
improve over v19. Keep it as a useful v3 league member or future starting point; do not promote it
as the default.

## Engineering Updates

- `scripts/train_rllib_ppo.py`
  - `--device auto` now resolves through `resolve_device()` and can allocate `num_gpus=1`.
  - Added `--num-env-runners` for optional parallel rollout workers/env runners.
  - Added `--num-cpus` and fixed Ray initialization so env runners can actually be scheduled.
- `scripts/eval_rllib_league.py`
  - Added `--resume` to skip completed rows already present in the output `.jsonl`.
  - Existing rows tolerate Windows UTF-8 BOM.
  - Added process-level `--workers` evaluation over checkpoint/seed rows.
  - Added lightweight checkpoint loading for env-runner-trained checkpoints so evaluation does not
    restore rollout workers unnecessarily.
- `junqi/agents/recovered_search.py`
  - Added recovered-engine-style PVS alpha-beta search with TT, move ordering, and positional eval.
- `junqi/agents/belief_search.py`
  - Added `RecoveredBeliefSearchAgent`, which wraps the recovered search core behind
    observation-consistent belief sampling and consensus filtering.
- `scripts/train_oracle_bc.py`
  - Added `--dataset-weights` for per-source loss weighting.

GPU note: PPO rollout and search-heavy evaluation remain CPU-bound unless parallel env runners are
enabled. The current recommended recovered-main throughput setting is `--num-env-runners 8
--num-cpus 10 --train-batch-size 4096 --minibatch-size 512 --num-epochs 8`; measured GPU utilization
rose to 14.5% average / 94% peak, with much better rollout throughput than the single-runner setup.
See `docs/gpu_utilization_notes.md`.

v62 tested the high-throughput setting as a real training branch:

```text
v62:
  init=v57
  env_runners=8 batch4096 minibatch512 epochs8
  recovered_depth1_time80:
    seed0=0.215
    seed50=0.300
    seed100=incomplete/stalled
```

Readout: the throughput configuration is useful operationally but not yet a better model. Keep v57
as the recovered-main best.

## Recovered-search trials

100-game x seeds `0, 50, 100` with primary `oracle_search + oracle` and hard
`recovered_search:depth=1,top_k=4,time_limit_ms=80,tt_size=50000`:

```text
v19_baseline:
  oracle_search_mean=0.198 oracle_mean=0.323 combined_mean=0.261 recovered_mean=0.163

v50_recoveredbelief_bc:
  oracle_search_mean=0.153 oracle_mean=0.323 combined_mean=0.238 recovered_mean=0.212

v51_recoveredsearch_mix:
  oracle_search_mean=0.175 oracle_mean=0.292 combined_mean=0.233 recovered_mean=0.172

v52_recoveredbelief_w025:
  oracle_search_mean=0.178 oracle_mean=0.268 combined_mean=0.223 recovered_mean=0.185
```

Readout:

- The recovered search method is a real hard benchmark: v50 improved specifically against it.
- Direct recovered-belief BC and direct PPO pressure both regressed the established hard score.
- The useful role is therefore hard benchmark + active-learning filter, not direct promotion
  training until we have broader high-confidence accepted states.

### Recovered-main pivot

After switching the primary objective to learning recovered search itself, deterministic evaluation
became the right readout. Stochastic `--explore` underreports recovered-response strength.

Direct recovered-search BC remained weak:

```text
v53_recovered_bc:
  source: recovered_search top-4 labels vs oracle_mix, 1500 samples
  recovered_depth1_time80_mean=0.143

v55_recovered_selfplay_bc:
  source: recovered_search vs recovered_search top-4 labels, 1500 samples
  recovered_depth1_time80_mean=0.137
```

Online PPO response worked:

```text
v54_recoveredsearch_response:
  init=v50
  opponent=recovered_search:depth=1,top_k=4,time_limit_ms=80,tt_size=50000
  iterations=5

  deterministic recovered depth1/time80:
    v50_det mean=0.215
    v54_det mean=0.252

  deterministic recovered depth2/time160:
    v50_det mean=0.148
    v54_det mean=0.223
```

Readout: for the recovered-main goal, v54 is the best current checkpoint and should be the next
starting point. Offline top-k imitation is not enough; the recovered-search tactical plan has to be
learned through interaction.

Zero-entropy continuation improved further:

```text
v56:
  init=v54
  lr=3e-6 entropy=0.001 iterations=6
  recovered_depth1_time80_mean=0.247

v57:
  init=v54
  lr=1e-6 entropy=0.0 iterations=6
  recovered_depth1_time80_mean=0.267
  recovered_depth2_time160_mean=0.330

v58:
  init=v57
  lr=5e-7 entropy=0.0 iterations=4
  recovered_depth1_time80_mean=0.243

v59:
  init=v57
  opponent=recovered depth1 top_k6/time120
  lr=1e-6 entropy=0.0 iterations=4
  recovered_depth1_time80_mean=0.247

v60:
  init=v57
  train_batch_size=4096 minibatch_size=512
  lr=1e-6 entropy=0.0 iterations=4
  recovered_depth1_time80_mean=0.260
```

Readout: the useful continuation recipe is not simply "more training"; it is a narrow low-LR,
zero-entropy response window. Strengthening the shallow search opponent or increasing batch size did
not beat v57. V57 remains the current recovered-main best and should be the next base.

## Decision

In the absence of real human records, the best next research path is:

```text
measurement discipline
-> recovered-search-centered PPO response
-> deterministic recovered-search 100-game gates
-> use recovered-search depth2/time-limited checks as slower confirmation
-> use recovered/recovered-belief labels only as auxiliary diagnostics or curriculum seeds
```

Do not spend major compute on direct BC from recovered-search top-k labels as the main method.
Continue from v57 with careful online recovered-search response sweeps. Avoid blind continuation:
v58 shows that smaller LR after v57 can still regress; v59/v60 show that stronger shallow opponents
and larger PPO batches are not sufficient.

## Follow-up: V63-V65

Later recovered-main attempts did not replace v57:

```text
v63:
  init=v57
  opponent=recovered depth2 top6/time160
  result=regressed; best checkpoint depth1 mean 0.253, depth2 seed0 0.245

v64:
  init=v54
  replayed v57 recipe with seed640 and checkpoint_every=1
  chunked smoke selected checkpoint_5, but unchunked depth1 mean=0.258

v65:
  init=v64 checkpoint_5
  opponent=recovered depth2 top6/time160
  lr=2e-7
  result=failed repair; unchunked depth1 mean=0.232, depth2 seed0=0.215
```

Important evaluation correction:

- Chunked evaluation preserves game seeds and side alternation, but it resets stochastic/tie-breaking
  agents at chunk boundaries.
- Recovered search uses RNG for tie-breaking, so chunked rows are useful for smoke and failure
  recovery but are not final promotion evidence.
- Promotion comparisons against recovered search must use unchunked 100-game rows.

Current conclusion remains: v57 is still the best recovered-main hard default. A useful future route
is not direct depth2 pressure. The next plausible route is to search around the v54 -> v57 transition
with independent seeds and saved per-iteration checkpoints, then promote only on unchunked 100-game
evaluation.

## Follow-up: V66-V68

Additional attempts reinforced the same conclusion:

```text
v66:
  init=v54
  recipe=v57 low-LR zero-entropy replay
  seed=660
  best unchunked seed0 depth1=0.225

v67:
  init=v54
  recipe=v57 low-LR zero-entropy replay
  seed=570, checkpoint_every=1
  best unchunked seed0 depth1=0.230
  note=same seed did not reproduce v57, so training is materially nondeterministic

v68:
  init=v57
  opponent league=0.7 recovered_search + 0.3 frozen v57
  lr=5e-7
  best unchunked seed0 depth1=0.235
```

Readout:

- More online PPO around v57 is not producing reliable gains.
- Replaying the v57 recipe does not reliably reproduce v57, even with the same seed.
- Adding frozen-v57 league pressure did not prevent policy drift enough to improve recovered play.

Next direction should change the learning signal rather than continue seed sweeps. Candidate routes:

1. Add an explicit policy-retention term or distillation regularizer to keep the candidate close to
   v57 while training against recovered search.
2. Use v57/recovered-search disagreement states for targeted analysis or supervised auxiliary
   losses, but keep promotion based on unchunked online evaluation.
3. If architecture work resumes, transfer from v57 as a stabilizing teacher first, then use PPO only
   after the transferred policy matches v57 under recovered anchors.

## Follow-up: V69-V71

Policy-retention and deterministic-search attempts:

```text
v69:
  init=v57
  BC data=v57 soft top-k 5k + full recovered-search rank 1500 at weight 0.05
  result=failed; unchunked seed0 depth1=0.215

v70:
  init=v57
  recovered labels filtered by v57 top-8 agreement
  kept=357/1500 rows
  result=failed; best unchunked seed0 depth1=0.230

v71:
  init=v57
  PPO opponent=recovered_search depth1/top4/time80 with tie_break=first
  lr=5e-7
  depth1 unchunked mean=0.270 vs v57 0.267
  depth2 unchunked seed0=0.265 vs v57 0.315
```

Readout:

- Most recovered-search labels are off-policy relative to v57: only 23.8% of recovered top actions
  were inside v57 top-8 on the available 1500-row dataset.
- BC retention plus recovered auxiliary labels still damages recovered benchmark performance.
- Deterministic tie-break training slightly improved the shallow depth1 mean, but it regressed the
  stronger depth2 check. Keep v71 as a shallow candidate, not as a hard default.

Engineering note:

- `RecoveredSearchAgent` now supports `tie_break=random|first`.
- Existing experiments remain comparable because the default is still `random`.
- Use `tie_break=first` only when intentionally reducing search-opponent stochasticity.

## Follow-up: Explicit PPO KL Regularization

Implemented PPO-time policy distillation:

- `scripts/train_rllib_ppo.py` supports:
  - `--distill-checkpoint`
  - `--distill-kl-coeff`
  - `--distill-temperature`
- `JunqiActionMaskModel.custom_loss()` adds `KL(teacher || student)` to the PPO loss.
- The teacher is a frozen, non-registered masked-MLP copy, so teacher weights are not saved into
  candidate checkpoints and do not interfere with normal v57 weight initialization.
- This currently supports the masked MLP path, which is the active v57 architecture.

Results:

```text
v72:
  init=v57
  teacher=v57
  opponent=recovered depth1/top4/time80
  lr=5e-7
  kl=0.05
  depth1 mean=0.267
  readout=tied v57, stabilized but no improvement

v73:
  init=v57
  teacher=v57
  kl=0.02
  best seed0 depth1=0.230
  readout=too little retention

v74:
  init=v57
  teacher=v57
  opponent=recovered depth1/top4/time80,tie_break=first
  kl=0.05
  best seed0 depth1=0.230
  readout=deterministic tie-break and KL did not combine constructively

v75:
  init=v54
  teacher=v57
  kl=0.05
  best seed0 depth1=0.220
  readout=KL to v57 did not reproduce the v57 transition

v76:
  init=v57
  teacher=v57
  opponent=recovered depth1/top4/time80
  kl=0.10
  depth1 mean=0.255
  readout=stronger retention did not improve, and repeated time-limited seed0 eval was unstable

v77:
  init=v57
  teacher=v57
  opponent=recovered depth1/top4/tie_break=first/no-time-limit
  kl=0.05
  stable seed0 no-time benchmark=0.235
  v57 stable seed0 no-time benchmark=0.230
  readout=tiny positive signal only, too small to promote
```

Readout:

- Explicit KL is useful as a stabilizer: v72 avoids the large degradation seen in several plain
  continuations.
- It has not yet produced a stronger policy than v57.
- Coefficients below 0.05 appear too weak for this setup.
- Raising retention to 0.10 also did not open a new window.
- The next KL route, if pursued, should tune around v57 directly with deterministic anchors and
  early stopping, not restart from v54.

Evaluation caveat discovered during v76:

- Re-running the same checkpoint/seed against `recovered_search:...,time_limit_ms=80` produced
  materially different seed0 scores (`0.250` then `0.180` for v76 checkpoint 3).
- The cause is not only random tie-breaking. Wall-clock search cutoffs make the opponent depend on
  machine timing.
- Time-limited recovered scores remain useful as stress tests, but promotion decisions should prefer
  deterministic recovered anchors such as `tie_break=first` with no wall-clock cutoff, or require
  repeated runs under the time-limited anchor.

Current decision:

- Do not promote any explicit-KL PPO checkpoint yet.
- Keep v57 as the recovered-main hard default.
- Use no-time-limit `tie_break=first` recovered search as the stable diagnostic benchmark, and keep
  time-limited recovered search as a secondary robustness stress test.

Added diagnostic tooling:

- `scripts/diagnose_policy_kl.py` compares two RLlib action-mask checkpoints on the same fixed
  `obs/action_mask` dataset.
- It reports `KL(teacher || student)`, reverse KL, JS divergence, entropy, top-1 agreement,
  top-k containment, and optional label NLL if the dataset contains an `action` column.
- Use this before long game evaluation to separate "the policy actually moved away from the
  teacher" from "the game benchmark is noisy."

## Follow-up: Offline Drift Diagnosis

The fixed-state diagnostics changed the interpretation of the explicit-KL runs:

```text
dataset A: 5000 deterministic v57 trajectory states
dataset B: 1500 recovered-search trajectory states

v72 on dataset A:
  KL(v57 || v72)=0.0000405
  top1 agreement=99.66%

v57 on dataset B:
  recovered-label top1=4.33%
  recovered-label top8=23.8%
  recovered-label NLL=7.427
```

All short PPO continuations stayed very close to v57. More importantly, none materially increased
the recovered action's probability on dataset B. Explicit KL was not the main bottleneck; the PPO
return signal was too weak or too indirect to move the actor toward a stronger response.

`scripts/diagnose_policy_kl.py` now also reports label probability and label top-k accuracy. These
metrics are required before spending the deterministic-search budget on a candidate.

## Follow-up: Recovered Potential Shaping (V78-V79)

Implemented an optional training-only potential based on the recovered static evaluator:

```text
Phi(s, player) = tanh(recovered_static_value(s, player) / normalizer)
reward_delta = coeff * (gamma * Phi(s') - Phi(s))
```

The actor still receives only the belief-v3 observation. The potential may use the full simulator
state during training, but its discounted difference telescopes and does not replace the terminal
objective. Evaluation environments leave it disabled.

Engineering:

- `RecoveredSearchAgent.evaluate()` exposes the static evaluator without running the search tree.
- `RecoveredRewardPotential` bounds the value with `tanh`; calibrated default normalizer is 3000.
- `scripts/train_rllib_ppo.py` adds `--recovered-potential-coeff` and
  `--recovered-potential-normalizer`; the default coefficient is zero.
- Calibration over 2000 sampled positions found absolute raw-value median 736, P95 2758. With the
  3000 normalizer, absolute one-ply potential delta median was 0.0087 and P95 was 0.093.

V78 recipe and result:

```text
init=v57
opponent=recovered depth1/top4/tie_break=first/no-time-limit
lr=1e-6
teacher KL=0.02
potential coeff=0.5, normalizer=3000
iterations=6, checkpoint every iteration

seed0 100-game stable anchor:
  v57=0.230
  v78_c1=0.230
  v78_c4=0.245
  v78_c6=0.210

three-seed 100-game anchor, v57 vs v78_c4:
  seed0:   0.230 vs 0.245
  seed50:  0.285 vs 0.290
  seed100: 0.275 vs 0.265
  mean:    0.263 vs 0.267
```

The aggregate difference is only one game point over 300 games. Treat this as a tie and keep v57
as the hard default. V78 does show a useful early-stop shape: checkpoint 4 was best, while continued
training to checkpoint 6 regressed.

Offline readout for V78:

- KL from v57 increased gradually from 3.6e-5 at c1 to 1.74e-4 at c6 on v57 states.
- Recovered-label top8 stayed at about 23.8% for every checkpoint.
- The potential changed behavior without making the policy imitate recovered actions directly.

V79 controlled the teacher KL coefficient at 0.005 while keeping the v78 seed and all other
settings fixed. Its four training trajectories matched v78 exactly. The policy weights differed by
at most 2.8e-6, but direct comparison over all 6500 fixed states gave top1 agreement 100% and KL
about 3e-10. Lowering this KL coefficient is therefore not a useful next sweep.

Current decision:

- Do not promote v78 or v79; v57 remains the recovered-main hard default.
- Keep recovered potential shaping as a supported research tool, but stop micro-sweeping its KL
  coefficient. The current effect is real enough to study but too small for promotion.
- The next architecture-level experiment should use centralized training with a privileged value
  critic: actor logits consume only belief-v3 observation, while a separate training-only critic
  consumes full-state/recovered features. This targets variance reduction directly without forcing
  the fog-of-war actor to imitate full-information actions.
- Gate that route first on value-target correlation and fixed-state policy drift, then use the same
  deterministic 100-game x 3-seed recovered benchmark.

## Follow-up: Privileged Critic (V80-V84)

Implemented centralized training with decentralized execution:

```text
actor input:
  current player's belief-v3 observation + legal mask

training-only critic input:
  current player's belief-v3 observation
  + opponent's belief-v3 observation
  + tanh(recovered static value / 3000)
  = 5521 values

evaluation critic input:
  all zeros
```

The two player observations together expose the true board and both information sets to the value
network. They are never read by the actor branch. Tests swap two unrevealed enemy identities and
verify that public observation and actor logits remain bitwise unchanged while critic observation
and value may change.

Engineering additions:

- `JunqiRLlibMaskedEnv` optionally emits `critic_obs`.
- `JunqiActionMaskModel` has an independent `privileged_value` network.
- Direct-inference scripts automatically supply zero critic vectors outside training.
- `--freeze-actor` enables critic-only warmup.
- `--privileged-critic-hiddens` controls critic capacity.
- `train_metrics.jsonl` records value loss, explained variance, policy loss, KL, entropy, reward,
  and episode length for every iteration.
- A dedicated value-transfer path can reproduce the v57 value network exactly: old public columns
  are copied and every added privileged column is initialized to zero.

Experiments:

```text
v80:
  critic=[512,256], random init, joint lr=1e-6
  EV range=-0.0014 to 0.0006
  result=critic did not learn; no game evaluation

v81 warmup:
  critic=[1024,1024,512], 7.2M trainable critic parameters
  exact v57 value transfer, actor frozen, critic lr=1e-4
  EV=0.072, 0.139, 0.005
  actor KL=0 exactly

v82:
  actor unfrozen from v81 checkpoint 2
  EV=-0.214, -0.234, -0.367, 0.080
  result=large critic overfit batches; no game evaluation

v83 warmup:
  critic=[256,128], 1.45M trainable critic parameters
  random critic, actor frozen, critic lr=1e-4
  EV=0.102, 0.075, 0.210, 0.107
  actor KL=0 exactly

v84:
  actor unfrozen from v83 checkpoint 3
  actor lr=1e-6, teacher KL=0.02
  EV=0.063, 0.041, 0.127, 0.032
  fixed-state c3 KL(v57 || v84)=0.000282
  recovered-label top8 remained 23.8%

stable seed0, 100 games each:
  v57=0.230
  v84_c1=0.210
  v84_c3=0.200
  v84_c4=0.215
```

Readout:

- The CTDE implementation works and private information does not leak into actions.
- Critic-only warmup is necessary because the actor's 1e-6 learning rate is too small for a new
  value network.
- The large critic overfit; the small critic generalized and kept positive EV after actor unfreezing.
- Better and more stable value estimates did not improve policy strength. All evaluated v84
  checkpoints regressed against recovered search.
- Therefore the current bottleneck is not value-estimation variance. The PPO objective is producing
  a locally consistent but strategically worse response to the recovered opponent.

Current decision:

- Keep v57 as the recovered-main hard default.
- Keep privileged critic support and tests, but stop critic-size and warmup sweeps.
- Do not spend seed50/100 evaluation on v84 because all three seed0 checkpoints lost the required
  100-game gate.
- Next research should analyze paired action divergences rather than change PPO plumbing: replay the
  same v57/recovered states, compare v57's action against alternatives using belief-consistent
  recovered Q margins, retain only robust positive counterfactual pairs, and optimize a KL-anchored
  pairwise ranking objective. This targets specific tactical errors without imitating every
  full-information recovered action.

## Follow-up: Anti-Stall Rewards and Scratch Retraining (V85-V89)

Deterministic mirror evaluation exposed a separate failure mode: recent policies drew 92%-95% of
100 games, and every draw reached the 400-ply limit. A v85 mirror probe contained only 3 combats,
397 quiet moves, and 339 repeated-position moves.

Engineering additions:

- `GameConfig.repetition_penalty` charges the mover when a physical position plus side-to-move has
  already occurred. Hidden belief bookkeeping is excluded from the key and observations are
  unchanged.
- `GameConfig.quiet_move_penalty` charges moves to empty cells while leaving combat moves exempt.
- `configs/junqi_full_belief_v3_antistall.yaml` sets draw=-0.8, step=0.002, quiet=0.003, and
  repetition=0.005. A synthetic 400-ply loop returns about -2.79 per player.
- `--deterministic-rollouts` makes RLlib collect PPO actions with `explore=False`, so deployment
  argmax trajectories can receive the anti-stall rewards. The default remains stochastic.

Experiments and 100-game deterministic mirror results:

```text
v85: random init -> recovered depth1/top4, no quiet penalty
  result: 100% draw, mean_moves=400

v86: new random init -> heuristic, quiet penalty enabled
  result: 98% draw, mean_moves=396.82, mean_combats=5.35, mean_repeats=307.88

v87: v86 -> one frozen deterministic v86 opponent, stochastic PPO
  c6: 100% draw, mean_combats=1.38
  c12: 99% draw, mean_combats=5.17

v88: v86 -> frozen v86, deterministic PPO, lr=5e-5
  result: unstable; KL=0.080 at iteration 2 and entropy collapsed by iteration 3

v89: v86 -> frozen v86, deterministic PPO, lr=1e-5
  c7: 97% draw, mean_combats=5.30, mean_repeats=325.72
  c8: 97% draw, mean_combats=5.46, mean_repeats=325.42
```

Readout:

- Terminal and trajectory penalties improved sampled PPO return but did not reliably reorder the
  deterministic top-1 action at cycle states.
- Direct scratch training against recovered search was too difficult: episodes ended before the
  anti-stall signal appeared. A heuristic curriculum lengthened games but did not solve mirror
  cycles.
- A fixed mirror best response exploited the frozen opponent without transferring to its own
  mirror. Deterministic rollouts reduced this mismatch only marginally.
- Do not increase reward magnitudes further. The next anti-draw route should be an explicit
  action-level constraint: collect deterministic cycle states, identify actions that recreate
  recent positions, rank belief-consistent recovered alternatives above them, and train the top-1
  ordering directly with a KL anchor. Keep v57 as the default model.
