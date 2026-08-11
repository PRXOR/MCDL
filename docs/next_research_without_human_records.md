# Next Research Without Human Records

> Superseding result (2026-07-15, information-set CFR): the new sampled CFR+ resolver merges
> decisions by acting-player observation and legal mask across count-consistent chance roots. It
> passes matching-pennies convergence, legal-action, and hidden-truth permutation tests. With a
> two-ply, root-4/deeper-3 abstraction and a non-leaky recovered heuristic boundary it scored
> 51/57/53 = 161 wins, 138 losses, and one draw against the corrected recovered benchmark. Its
> score is 161.5/300 = 53.83%, with zero illegal actions; the decisive Wilson 95% interval is
> [48.18%, 59.41%], so this passes the research point-estimate gate but is not deployment-level
> evidence. A three-ply/deeper-2 variant reached only 52/100 at over twice the decision-node cost,
> and the active neural leaf reached 49/100. Keep the two-ply heuristic CFR as the primary online
> research teacher, not the GUI default.
>
> A 100-game CFR behavior shard retained 3,822 exact mixed-strategy targets with zero leakage and
> zero duplicate game/move/player keys. Cumulative scratch distillation changed 94.4% of budgeted
> supports and scored 32/100. Frozen-support forward-KL distillation passed its KL=0.001 contract
> but scored 28/100. CFR-only training overfit (87.3% train versus 18.0% validation top1). Therefore
> average-policy behavior cloning is closed at this data scale. Next expose per-information-set
> CFR regrets and sampled ranges, train a range-conditioned advantage/value model with reservoir
> replay, and use it inside iterative CFR candidate and boundary evaluation. Do not generate a
> larger behavior-only shard or sweep distillation KL/temperature.

> Superseding result (2026-07-14, public-belief re-solving): a tested ReBeL-style resolver now uses
> common root truths, acting-player re-determinization, and batched four-ply leaves without hidden
> truth leakage. The original convolutional leaf scored 145/300 (48.33%) against the corrected
> recovered benchmark. Transformer, game-balanced recovered-outcome, and runtime-aligned sibling
> ranking leaves scored only 44, 43, and 46 wins in their seed0 screens. A non-neural recovered
> heuristic leaf reached only 49/100, below the convolutional screen of 52/100. Therefore fixed
> top-4/horizon-4 leaf expansion is closed: do not scale these value datasets or sweep leaf scales.
> Retain the resolver and counterfactual tooling, but the next method must improve the sequential
> information-set policy or candidate/backup operator end to end. Gate v3 remains provisional and
> the GUI default; no new checkpoint is promoted.

> Superseding result (2026-07-14): sequential action-context FQI, on-policy binary meta-PPO, a
> 3.40M spatial Transformer, expected-value recovered search, 20,940-state nine-sample vote
> distillation, confidence-weighted hard votes, anchored ranked-vote DPO, and eagerness-aligned
> retraining all failed the 300-game promotion gate. Best totals were 97, 92, 93, 81, and 100 wins
> for the relevant standalone candidates versus the frozen backbone's 112. The DPO audit exposed
> the decisive deployment mismatch: raw KL 0.000040 became exact 16-bin KL 0.0815 with 6.71%
> support change. Static search labels and raw-policy trust regions are now closed directions.
> Keep residual gate v3 and its original backbone unchanged. Next implement a public-belief
> re-solving/search method with learned leaf values and one end-to-end deployment policy, following
> ReBeL/Student-of-Games principles; do not return to determinization votes, label-temperature
> sweeps, larger imitation networks, terminal-only PPO/GRPO, or binary treatment gates.

> Superseding result (2026-07-12): the corrected joint-belief recovered-search teacher enforces
> live/dead piece-count conservation and no longer falls back to true-board search. It drew 2/300
> mirror games. Search distillation plus one on-policy DAgger iteration produced the active
> `rnad_v4_minefix_value01_7179` candidate. It was retrained entirely from corrected-rule data,
> drew 0/300 mirror games, and won 112/300 games against the teacher versus the previous candidate's
> 75/300 under identical seeds and rules. A second cumulative DAgger iteration regressed; the next
> sweep found no stronger depth/width/sample teacher and no static weighting improvement. The next
> step is conservative outcome optimization against the fixed teacher with a policy anchor, while
> preserving the 0/300 mirror gate; do not append more static labels.
> See `docs/rnad_v4_experiment_log.md`.

> Superseding result (2026-07-12, outcome-optimization sweep): anchored PPO, recovered-ranking DPO,
> and policy-guided recovered search all failed the 100-game seed0 strength screen. The strongest
> new point was only 45/100 for soft-prior hybrid search; no candidate replaced the active model.
> Deployment threshold/bin transforms were also shown to be highly discontinuous: raw KL 0.00093
> changed deployed support on 20.1% of states. The next experiment is paired long-horizon
> counterfactual labeling: from one public belief state and common determinizations, compare the
> student and teacher first actions by terminal rollout return. Train only on confidence-qualified
> paired advantages. Do not run more terminal PPO, static top-k imitation, or root-prior sweeps.

> Superseding result (2026-07-12, paired counterfactual sweep): the long-horizon generator was
> implemented and produced 126 strict top_k4 preferences. DPO reached 36 wins at seed0 but only
> 107/300 overall versus the active model's 112/300. A 15-sample sequential confirmation audit
> rejected 65.1% of labels that had passed the initial five-sample screen. Full-network DPO,
> policy-head-only updates, mirror augmentation, late-state oversampling, and confirmed-row replay
> all failed. Next build a separate ensemble residual gate over frozen active/teacher candidates;
> fail closed to active unless the gate is confident. Do not modify the active policy with the
> current sparse pair dataset.

> Superseding result (2026-07-13, residual-gate bootstrap): the frozen-policy ensemble gate was
> implemented and reached 43/31/36 = 110/300 wins with only 5.3%-6.6% teacher overrides, two wins
> below the active policy. A complete online bootstrap iteration generated 13 new 15-sample labels
> from gate trajectories and trained gate v2, which scored 35/100 at seed0. The mechanism is viable,
> but calibration on one 25-row validation split overfit badly. Next implement game-level K-fold
> out-of-fold calibration and seed-diverse gate-policy replay; do not tune thresholds on gameplay.

> Superseding result (2026-07-13, OOF gate promotion): five-fold game-level OOF calibration produced
> residual gate v3. It won 45/35/38 = 118/300 against the corrected teacher versus the standalone
> backbone's 112/300, then passed gate-vs-gate mirror at 0/300 draws with zero illegal actions.
> Gate v3 is now the GUI default. Next distill only gate-approved interventions into a standalone
> actor and require it to independently pass the same 300-game strength and draw gates before
> resuming R-NaD self-play.

> Follow-up (2026-07-13, first distillation audit): 400-game intervention DPO scored 108/300 and
> exact gate-behavior distillation scored 99/300 versus the standalone backbone's 112/300. Both had
> zero draws but failed strength promotion; policy-head-only also failed seed0. The active gate is
> unchanged. The current experiment expands to 1600 gate-policy games and batch 512 so update count
> stays comparable while state/layout coverage and gradient variance improve.

> Follow-up (2026-07-13, scaled distillation and sequence RL): 1600-game exact behavior
> distillation scored at best 100/300, still below the 112/300 backbone. Full terminal gate-rollout
> R-NaD also failed: a default update scored 33/100, a low-LR update 26/100, and an average of four
> independent balanced replicas 24/100 at seed0. Static gate imitation and symmetric gate-mirror
> terminal RL are now rejected. Next freeze the backbone and train a separately initialized
> nonlinear residual policy adapter; retain gate v3 as the active algorithm and benchmark.

> Follow-up (2026-07-13, residual adapter): a zero-initialized nonlinear h64/b2 adapter kept the
> backbone frozen and matched it exactly before training. At validation KL 0.000178 it scored only
> 32/100 against the corrected teacher. This rules out insufficient standalone adapter capacity as
> the main explanation. Stop static gate-behavior cloning. Future work needs sequence-level labels
> aligned to the teacher benchmark, broader league/exploitability objectives, or real expert games.

> Superseding decision (2026-07-10): all earlier references to a current/best/default neural model
> are historical. This condition was satisfied on 2026-07-12 by the candidate above.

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

## R-NaD V4 Update: Retire Terminal-Only GRPO

Grouped common-layout policy optimization is now implemented with exact deployment behavior,
trajectory-balanced advantages, one synchronous optimizer step, recoverable rollout shards, and
trust-region backtracking. It still failed the promotion protocol:

```text
64 groups x 4:  38/41/30 = 109/300, 0 draws
128 groups x 4: 35/40/29 = 104/300, 0 draws
value-control:  35/40/29 = 104/300, 0 draws
standalone:     34/41/37 = 112/300, 0 draws
OOF gate v3:    45/35/38 = 118/300, 0 draws
```

The larger shard contained 512 games and 84 informative mixed-outcome groups. Therefore this is not
a five-game screen, minibatch-update bug, simple optimizer issue, or small-layout diagnostic. A
cross-fitted critic explained only 4.69% of held-out outcomes, and head-only warmup peaked at 5.52%,
so broadcasting terminal return or subtracting the current value estimate cannot identify which
tactical decision caused the result.

Next research unit: build a separate belief-consistent action-value dataset before touching the
actor again. At selected on-policy disagreements, reuse common hidden-piece determinizations and
identical recovered continuations for the deployed action and a small candidate set. Store every
paired utility difference and uncertainty, not only hard accepted labels. Train and OOF-validate a
separate action-value/ranking model; require positive held-out pairwise calibration and successful
gate-only evaluation before its advantages may update the standalone policy. This preserves
recovered search as the main learning object while avoiding full-policy imitation and terminal-only
credit. Genuine human expert records can enter the same state-action value schema later.

## Action-Value Audit Result

The soft action-value schema, five-fold OOF ranking model, strict fifteen-sample filtering, and a
deployment-matched continuation are now implemented and tested. None produced a promotable gate:

```text
soft 5-sample gate:            31/100 seed0
soft 15-sample gate:           36/100 seed0
strict confirmed-12 gate:      35/100 seed0
deployment-matched Q gate:     32/100 seed0
active gate v3:                45/100 seed0
```

The deployment-matched mode is important negative evidence: after the root action, the frozen model
continues against the formal recovered belief teacher, so it removes the old full-information
recovered-vs-recovered continuation mismatch. Its failure means root-only paired return is still too
high variance and too distribution-specific to supervise a global gate or actor.

A new alternating direct cross-play protocol also found active gate v3 tied with its own backbone:
148 wins versus 152 over 300 games, no draws, with a Wilson 95% score interval of 43.72%-54.96%.
The GUI default stays unchanged for continuity, but the six-win recovered benchmark point advantage
is not statistically sufficient for a new promotion standard.

Next algorithmic direction: stop branching whole games from isolated root actions. Collect complete
frozen-model-versus-recovered trajectories with exact deployment probabilities and fold opponent
turns into model-to-model transitions. Train a separate information-state Q/V critic with offline
IQL-style expectile value regression and conservative action support, then permit only
advantage-weighted actor updates inside the logged deployment support. This uses actual matchup
returns, avoids counterfactual continuation variance, and remains a single recovered learning
object. Require held-out trajectory calibration plus the draw, recovered, and direct-crossplay gates
before promotion.

## Deployment-Exact Update And Next Mainline

The exact runtime audit changed the baseline result without changing weights:

```text
continuous 82/300 < thresholded 87/300 < discrete 112/300 < budgeted 118/300
```

Budgeted deployment chooses support with the production 16-bin transform and preserves raw
probability ratios inside it. It ties residual gate v3 against recovered search, but direct
budgeted-versus-discrete cross-play was only 155/145 with Wilson lower bound 46.03%, so neither the
GUI default nor the promotion registry changes.

Frozen-support optimization removed the old discrete-boundary failure. Ranked-vote DPO, randomized
treatment IQL/AWR, conservative support selection, trajectory DPO, and grouped GRPO all passed exact
support gates and still failed seed0. The strongest screens were ties at 40/100; the only update
large enough to visibly alter behavior scored 31/100. Fixed recovered best response is therefore
closed as the actor mainline, not merely awaiting another optimizer sweep.

A cross-device audit found that CPU collection and GPU replay could disagree on rare 16-bin support
boundaries. Rollouts now store the actual canonical support mask. An identical behavior checkpoint
replayed across devices has KL 3.17e-7, zero clips, and zero support changes. All future policy
optimization datasets must store this field; old rollouts without it are legacy diagnostics only.

The next implementation is deployment-matched regularized self-play, warm-started from the current
belief-v4 backbone:

1. Extend `RNADTrajectory` with the sampled deployment support and validate action membership.
2. During an outer R-NaD iteration, use the frozen regularization policy to choose support; current
   policy mass is normalized inside that support for both players.
3. Derive source and conditional-destination policies from the same anchored joint distribution for
   behavior propensities, target/reference probabilities, regularized rewards, V-trace ratios, and
   NeuRD targets. Raw factorized softmax must not remain hidden in any one of those paths.
4. Preserve the support mask through decisive-suffix replay and reference transitions. A support
   refresh occurs only when the outer regularization policy advances.
5. Add CPU/GPU propensity identity tests and an unchanged-policy KL ceiling of 1e-6 before full
   training. Then run bilateral self-play promotion gates before the recovered benchmark.

Recovered search remains the primary external teacher and hard benchmark. It can label tactical
audits and measure exploitability, but it should no longer define every actor update; repeated local
best responses have consistently reduced cross-seed and direct-play strength.

## Update: Close Warm-Start R-NaD And Static Support Reordering

The deployment-exact warm-start experiment is complete. Five on-policy R-NaD updates were stable
but scored 31/23/26/33/35 out of 100 against the fixed recovered benchmark. Exact gradient
attribution and a controlled 128-game batch showed that both the actor and shared critic contribute
to policy drift, but neither removing the critic nor reducing actor variance produces an
improvement. The best large-batch screen was 36/100.

Dense recovered values also failed to transfer. A new 100-game dataset evaluates every public root
action on the same three count-consistent determinizations and retains top-16 rankings. It supplies
far denser within-support comparisons than nine-sample voting, yet anchored DPO scored 33/100. A
frozen-backbone support reranker then isolated the update to roughly four production candidates per
state. Held-out pair accuracy reached about 66% for both dense expected-value and standard-vote
labels, with validation KL fixed at 0.001. Gameplay was 27/100 and 36/100 respectively.

This closes three explanations: global representation drift, discrete support changes, and sparse
top-action labels. The remaining problem is strategic target validity. Expected-value and standard
vote search agree on only 54.49% of independent within-support pairs when weighted uniformly, and
confident disagreements are costly over a full game.

Next research contract:

1. Do not generate a larger shard or tune another actor/reranker on these static labels.
2. Build a genuine public-belief subgame solver with information-set regret matching. Sampled
   determinizations must share public histories, while actions remain functions of each player's
   information state rather than sampled truth.
3. Treat the solver as an online candidate first. It must beat the formal recovered teacher over
   100 games at seed0, then pass 300 games, before it can generate any student labels.
4. Use a fixed action abstraction and leaf boundary for the first test. Report solver convergence,
   range consistency, illegal actions, draw rate, and sensitivity to hidden-truth permutations.
5. Keep the current residual gate v3 GUI default and the budgeted backbone as the standalone
   comparison until a candidate passes the full promotion contract.

## Update: Replace Final CFR+ Regret With Traversal-Time Deep CFR Targets

The first amortized public-belief CFR cycle is complete. Exporting all unique tree information sets
raised supervision density by 8.35x, and a wider K8/K6 pool raised it by 15.12x. Role-specific
rankers passed held-out pair gates, but all four 100-game deployments failed the seed0 expansion
threshold: root prior 52/46/2, all-information-set prior 53/45/2, wide role compression 49/51/0,
and a conservative one-slot response residual 48/52/0.

The next unit must change the learning target rather than tune deployment mixtures:

1. Instrument synchronous CFR traversal to emit each iteration's counterfactual action regret
   before the CFR+ clamp, together with traverser role, iteration weight, opponent/chance reach,
   information-set observation, legal mask, and fixed proposal actions.
2. Use external-sampling traversals so the reservoir distribution matches Deep CFR rather than
   exhaustively duplicating every branch. Keep separate root-player and opponent advantage models;
   this is role separation inside one solver, not conflicting teachers.
3. Train on signed instantaneous regrets with reservoir sampling and iteration weighting. Evaluate
   regret sign/order and regret-matching policy KL on held-out complete games. Do not regress final
   cumulative CFR+ state again.
4. At inference, score only a recovered-labelled proposal pool and obtain the policy by regret
   matching. Require proposal recall and policy KL gates before any gameplay evaluation.
5. Run the fixed 100-game seed0 recovered screen, then seeds 50/100 only at 55/100 or better. Keep
   draw rate below 30%, illegal actions at zero, and residual gate v3 as the GUI default until full
   promotion.

The current all-information-set and wide-pool checkpoints remain rejected diagnostics. Their main
value is the verified non-leaky data contract and the evidence that offline cumulative-regret
ranking is not a sufficient proxy for online re-solving strength.
