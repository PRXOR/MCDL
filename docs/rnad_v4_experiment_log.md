# R-NaD V4 Experiment Log

Updated: 2026-07-12

This is the durable research record for the clean post-v57 line. Promotion authority remains
`scripts/check_draw_gate.py`; selected learner batches and training reward are never promotion
evidence.

## Implemented Foundation

- belief-v4: belief-v3 plus 40 public move planes, no-combat ratio, and repetition pressure;
- independent `max_no_combat_moves=100` draw rule and player-relative hidden-info tests;
- source and source-conditioned destination masks and policy heads;
- DeepNash deployment cleanup: threshold 0.03, play discretization 16, public repetition filter,
  eagerness transform, and seeded mixed sampling;
- exact zero-sum R-NaD reward transform, full-episode two-player V-trace, all-action Q estimator,
  NeuRD, target/reference networks, and resumable RNG/optimizer checkpoints;
- executable matching-pennies fixed point and Kuhn poker `-1/18`/Nash-gap tests;
- batched full-game collection and batched 100-game deployment evaluation.

## Corrections Found By Experiment

1. The first implementation factorized network probabilities but estimated a single 3600-action
   Q. This divided corrections by `mu(source)*mu(destination|source)` and amplified variance. It
   was replaced by two virtual decision records per physical move, each with a 60-action policy,
   reward transform, value, and Q target. Checkpoint format changed to `rnad-v4-stage2`.
2. DeepNash's `lr=5e-5`, target tau 0.001, NeuRD clip 10000, and batch 768 do not transfer
   numerically to batch 8/16. Lagged-target runs developed importance-ratio tails and collapsed
   toward no-attack draws. Batch-scaled pilots established `lr=7e-6`, NeuRD clip 200, and the
   on-policy target limit `tau=1.0` as the first stable local regime.
3. Threshold/discretization values were corrected from 32 to the paper's play-phase `ndisc=16`.

## Experiment Results

### Obsolete Joint-Action Pilot

```text
run: runs/rnad_v4_pilot32_nocombat100_u10_seed0
training: 10 updates, batch 2, 32 channels
gate: seed0 deployment mirror 95 draws / 100 games
status: failed and incompatible with current checkpoint format
```

### Two-Stage Lagged-Target Pilots

```text
batch8, lr=5e-6, tau=0.05:
  20 updates / 160 games / 95.0% learner draws
  stable through 20 updates, but no terminal-rate improvement

batch16, lr=7e-6, tau=0.05:
  stopped at update18 / 288 games / 91.0% learner draws
  importance P99 exceeded 3 for consecutive updates
  entropy fell to 2.20 and combat rate to 3.9%

batch16, same settings, NeuRD clip=200:
  stopped at update17
  tail gradients were smaller, but importance drift and defensive collapse remained
```

### Stable On-Policy Target Pilot

```text
run: runs/rnad_v4_stage2_128_b16_lr7e6_tau1_clip200_u15_seed0
network: 128-channel residual pyramid, two-stage policy/value heads
settings: batch16, lr=7e-6, tau=1.0, NeuRD clip=200
outer 0: 15 updates / 240 games / 90.8% learner draws
gate at update15: seed0 deployment mirror 98 draws / 100 games, zero illegal fallbacks
outer 1 transition: updates16-23 remained numerically stable but drew about 94.5%
status: failed gate; useful only as stable initialization/reproduction artifact
```

With `tau=1.0`, importance P99 stayed near 1.002, entropy stayed near 2.65-2.72, and combat rate
stayed near 5%-6%. This isolates the remaining problem as sparse long-horizon outcome learning,
not optimizer collapse.

### Outcome-Stratified Full-Episode Curriculum

```text
run: runs/rnad_v4_stage2_stratified64_b16_u10_seed0
completed: 5 updates
raw collection: 320 games, 294 draws (91.9%)
learner batch: 80 games, 54 draws (67.5%) after selecting recent decisive episodes
status: hypothesis failed; selected learner draw rate is not a model metric
```

Over-representing rare decisive full games raised supervision density but did not improve the raw
current-policy game distribution. Full 300-400-move credit assignment remains too diffuse.

## Current Decision

The decisive-suffix run remained at 95/100 seed0 mirror draws and was retired. It improved terminal
credit density but did not propagate initiative to normal initial states.

The replacement search-policy-iteration line first corrected two belief-search defects: independent
per-cell determinizations could violate global live/dead piece counts, and no-consensus fallback
searched the true hidden board. The corrected recovered-belief teacher jointly assigns all hidden
live and dead slots from the initial multiset and reuses sampled-belief rankings for fallback.

```text
corrected teacher mirror, depth1/top4/samples3:
  seed0/50/100 draws: 1/100, 0/100, 1/100
  aggregate: 2/300 (0.67%)

strict teacher-selfplay shard:
  1415 accepted, 3789 skipped low-consensus states

first search distillation candidate:
  checkpoint: runs/rnad_v4_search_distill_joint_1415_e15_seed602/best.pt
  mirror: 0/300 draws
  vs corrected teacher: 30 wins / 70 losses / 0 draws

on-policy DAgger shard:
  2344 accepted, 9780 skipped low-consensus states over 200 candidate games

second DAgger candidate:
  checkpoint: runs/rnad_v4_search_dagger_joint3759_e12_seed622/best.pt
  mirror: 0/300 draws
  vs corrected teacher: 36 wins / 64 losses / 0 draws
```

Current decision: make the second DAgger candidate the GUI default and active draw-qualified model.
Continue iterative on-policy search labeling from this candidate. R-NaD self-play remains available
for later equilibrium correction, but it must not erase the demonstrated low-draw search policy.

## Verification

```text
full test suite: 181 passed, 2 protobuf deprecation warnings, 474.01 seconds
GUI factory smoke: R-NaD Deployment loaded the active checkpoint and produced a legal action
draw-gate checker: passed=true, seeds=[0,50,100], games=300, draws=0
```

The warnings originate from protobuf's Python 3.14 compatibility path and do not affect current
training, evaluation, or checkpoint loading. The two slowest legacy NFSP tests account for about
414 seconds of the full-suite runtime.

## Standard Mine Rule Correction

The previous `mine_kills_both=true` behavior incorrectly removed both a landmine and an attacking
non-bomb piece. The standard rule is now unconditional: engineer wins and survives, bomb versus
mine removes both, and every other attacker dies while the mine remains. The legacy config field is
still parsed for checkpoint compatibility but cannot enable the invalid rule.

```text
active candidate corrected-rule mirror:
  seed0/50/100 draws: 0/100, 0/100, 0/100
  draw gate: PASS, 0/300

active candidate vs corrected-rule recovered-belief teacher:
  29 wins / 71 losses / 0 draws
```

The old teacher-selfplay and DAgger shards encode tactics from the invalid mine rule and are retired
for future training. Regenerate both datasets before the next DAgger generation. The existing
checkpoint remains the GUI default because it independently passed the corrected-rule draw gate,
but its corrected-rule teacher score is 0.29 rather than the historical 0.36.

## Corrected-Rule Retraining

The corrected teacher was requalified before generating any replacement data:

```text
teacher mirror seed0/50/100 draws: 0/100, 2/100, 0/100
aggregate: 2/300
```

Fresh standard-rule datasets:

```text
teacher selfplay: 2579 accepted / 8325 skipped states over 200 games
candidate DAgger: 4600 accepted / 16433 skipped states over 300 games
combined: 7179 accepted labels; no retired-rule rows
```

The same initialization seed and data compared policy-only distillation with a small outcome-value
auxiliary. Both drew 0/100 in seed0 mirror play, but value weight 0.1 improved teacher play from
27/100 to 34/100. The value-assisted model then passed the full mirror gate at 0/300 draws.

```text
active checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
mirror: 0/300 draws
corrected teacher seeds 0/50/100: 34/100, 41/100, 37/100 wins
aggregate: 112 wins / 188 losses / 0 draws (37.3%)
previous GUI candidate aggregate: 75 wins / 225 losses / 0 draws (25.0%)
```

A second corrected DAgger shard added 4811 accepted states, but every tested aggregation regressed:

```text
cumulative teacher + DAgger1 + DAgger2: 28/100 teacher wins
teacher repeated to about 35% of rows: 29/100
teacher + DAgger2 only: 22/100
```

Decision: promote the 7179-row value-assisted model and retire all DAgger2 variants. More labels are
not monotonically useful. The next improvement should use deeper search on disagreement states,
calibrated per-source weighting, or paired policy comparisons rather than a third blind aggregation.

## Post-7179 Ablation Sweep

The next sweep tested whether DAgger2 could be absorbed gradually. The trainer now supports explicit
per-dataset replay weights and per-epoch deployable checkpoints. A policy filter can also select
rows by the active student's probability of the teacher's top action.

```text
DAgger2 full weight:             28/100 teacher wins
DAgger2 weight 0.50:            33/100
DAgger2 weight 0.25:            25/100
moderate disagreement [0.1,0.5]: 23/100
```

The active model agreed with teacher top1 on about 70% of teacher/Dagger1 rows but only 42.5% of
DAgger2 rows; 28.2% of DAgger2 rows assigned under 0.1 probability to the teacher action. Filtering
or globally downweighting this conflict did not improve play.

Per-epoch gameplay selection also failed to beat the active checkpoint across seeds. Epoch3 looked
better at seed0 (37/100) but finished at only 98/300 versus the active model's 112/300. Sharper
top-k targets reduced strength (`T=0.5`: 31/100; `T=0.25`: 29/100), indicating that mixed-action
diversity is useful rather than an avoidable distillation error.

Deployment-only changes did not improve aggregate strength. Eagerness alpha1 scored 31/100 at
seed0. Threshold 0.01 scored 30/100; threshold 0.05 looked better at seed0 but finished at 92/300,
below the default threshold 0.03 result of 112/300.

Teacher scaling was checked directly before spending on new labels:

```text
depth2 time80  vs depth1: 45 wins / 54 losses / 1 draw
depth2 time200 vs depth1: 44 wins / 56 losses / 0 draws
top_k8         vs top_k4: 49 wins / 50 losses / 1 draw
samples5       vs samples3: 46 wins / 53 losses / 1 draw
```

A new generator mode records both sides of identical teacher selfplay without an extra search call.
It produced 3713 non-leaky rows, but the resulting model reached only 94/300 teacher wins; combining
both teacher shards scored 27/100 at seed0. More depth1 teacher coverage is therefore not the next
bottleneck.

Current decision: retain `rnad_v4_minefix_value01_7179` and its deployment parameters. The next
meaningful experiment should optimize game outcomes against a fixed teacher while anchoring the
qualified policy, rather than continue static imitation. Any policy-gradient continuation must use
paired 100-game checkpoints and preserve the 0/300 mirror gate.

## Anchored Outcome And Preference Optimization

Anchored PPO against the fixed corrected teacher was implemented with alternating seats, terminal
GAE, clipped ratios, explicit forward KL, and complete rollout/checkpoint records. The first version
also exposed a train/deploy mismatch: rollout ratios used the raw network policy while evaluation
used threshold `0.03` and 16-bin discretization.

```text
raw PPO, 32 games/update, lr1e-5, value0.5, anchorKL0.1:
  update1: 32/100 teacher wins, 0 draws
  update2: 31/100 teacher wins, 0 draws

raw PPO, 128 games, lr3e-6, value0.05, anchorKL1.0:
  raw KL: 0.00079
  coarse deployment: 20/100 teacher wins, 0 draws
  smooth deployment baseline/candidate: 30/100 versus 28/100

deployment-aware PPO diagnostic:
  rollout: 37 wins / 91 losses / 0 draws
  raw anchor KL: 0.00093
  deployment behavior KL: 0.267
  states with changed deployment support: 20.1%
  status: rejected before strength evaluation
```

The deployment-aware trainer now samples and computes PPO ratios under the same threshold/bin
policy as evaluation. It automatically rejects and rolls back updates whose deployment support
change exceeds 2% or whose behavior KL exceeds the configured target. Aggressive discretization is
therefore treated as a separate non-smooth deployment layer, not as a harmless policy cleanup.

Recovered-search DPO was then tested. It compares top-ranked search actions to lower-ranked actions
relative to a frozen active-policy reference, adds explicit forward KL, and never assigns zero mass
to unsearched actions.

```text
old 7179 states, lr1e-6, validation KL 0.0417: 32/100 teacher wins
old 7179 states, lr1e-7, validation KL 0.00081: 30/100 teacher wins
online DAgger2 states, lr1e-7, validation KL 0.00043: 29/100 teacher wins
```

The active model already ranked about 90% of old preference pairs correctly. DAgger2 reduced this
to 74.5%, proving that it contained real disagreements, but improving those one-step rankings still
did not improve complete games. The bottleneck is sequence-level utility, not another supervised
loss or more static rank labels.

## Policy-Guided Search Check

A non-leaky hybrid added observation-only R-NaD root priors to recovered belief search while keeping
the recovered PVS evaluator and belief consensus. It was evaluated directly against the corrected
teacher for 100 games.

```text
hard model candidate injection, top_k6/prior_top_k2: 37 wins / 63 losses / 0 draws
soft move-order bonus 5000, top_k6/prior_top_k2:   45 wins / 55 losses / 0 draws
```

The soft prior recovered most of the search strength but did not exceed the teacher. Neural root
recall is not the current search bottleneck, so the hybrid is a research artifact rather than a new
teacher or GUI default.

Current decision: keep `rnad_v4_minefix_value01_7179` unchanged. The next data source must use paired
long-horizon counterfactual rollouts from the same belief state and the same determinizations. Compare
the teacher and student first actions by terminal outcomes under a fixed continuation policy, and
emit a preference only when the paired advantage is statistically credible. This directly targets
the sequence-level mismatch found above.

## Paired Long-Horizon Counterfactuals

The counterfactual generator now visits active-policy states, keeps only active/teacher root-action
disagreements, jointly samples hidden live/dead pieces from the root player's public belief, and
reuses each sampled board for both root actions. Both branches use identically seeded recovered
depth1 continuation until the environment terminates. Labels are therefore observation-consistent
and use common random numbers rather than the true hidden board.

Pure win/loss return was too sparse: a 30-candidate, five-determinization pilot accepted no rows.
The final utility remains lexicographic in the real outcome: win/loss contributes +/-1; a bounded
0.1 secondary term prefers faster wins, slower losses, and recovered static value only between
draws. The secondary term cannot reverse two different terminal outcomes.

```text
top_k2 pilot: 41 accepted / 300 candidates
strict top_k4 seed835: 28 accepted / 292 candidates
strict top_k4 seed836: 98 accepted / 1000 candidates
strict combined: 126 rows, 77 teacher-preferred / 49 student-preferred
late move>=30: 92 accepted / 999; decisive fraction fell from 0.408 to 0.322
```

The first strict 126-row DPO candidate was the only new line to pass the seed0 screen, but it did
not beat the active model across seeds:

```text
counterfactual DPO epoch5: 36/36/35 = 107/300 wins, 0 draws
counterfactual DPO epoch3: 36/33/35 = 104/300 wins, 0 draws
active checkpoint:          34/41/37 = 112/300 wins, 0 draws
```

Additional ablations all failed the seed0 screen: teacher-preferred-only `34/100`, late/full mixed
`29/100`, horizontal mirror augmentation `25/100`, and policy-head-only `29/100`. Mirror symmetry
is valid at the rule level, but duplicating sparse noisy preferences amplified their error.

A sequential confirmation mode was added. Five samples perform the cheap screen; passing states
receive ten more common determinizations and are reclassified over all 15 samples. In a 300-state
pilot, 43 passed the initial screen, 28 were rejected by confirmation, and only 15 survived. The
65.1% confirmation rejection rate explains why five-sample DPO did not generalize. Upweighting the
15 confirmed rows produced only `33/100` wins and was rejected.

Current decision: retain the active `112/300` checkpoint. Counterfactual rollouts are a useful label
audit and show that the one-step teacher is not uniformly correct, but sparse pairs must not update
the full policy. The next implementation should freeze both active and teacher and train a small
uncertainty-aware residual gate that chooses between their two actions. It may override active only
when an ensemble agrees with sufficient margin; otherwise it must fail closed to active.

## Residual Gate And Active RL Bootstrap

The residual gate freezes the active R-NaD model and corrected teacher. Five bootstrapped MLPs use
the frozen torso's global feature plus teacher/student source and destination features, policy
probabilities, values, and coordinates to predict long-horizon teacher advantage. The gate can only
override active with the teacher action. A failed margin, uncertainty, or member-vote check samples
the unchanged active deployment distribution.

Gate v1 used the 126 five-sample rows plus 15 confirmed rows at weight four. Its game-level
validation sign accuracy was 75.8%; the calibrated override subset reported 78.9% weighted precision.

```text
gate v1 vs corrected teacher:
  seed0:   43 wins, override 6.56%
  seed50:  31 wins, override 5.30%
  seed100: 36 wins, override 5.69%
  aggregate: 110/300 wins, 0 draws

active comparison: 112/300 wins, 0 draws
```

This is the strongest post-active research result, but it misses promotion by two wins. A stricter
validation-selected threshold (`mean>=0.30`, unanimous members, `std<=0.25`) overfit the 25-row
validation set and scored only 29/100 at seed0.

The counterfactual generator was extended to run the gate policy online and record gate mean,
uncertainty, vote fraction, and override state. One full active-learning iteration completed:

```text
gate-policy disagreements: 298
15-sample confirmed labels: 13 (11 teacher / 2 student)
confirmation rejections after initial pass: 22
trajectory teacher overrides: 128
confirmed override rows: 5/6 teacher-preferred, 98.0% utility-weighted precision
```

Gate v2 replayed these online labels at weight four. It calibrated to a smaller 3.65% online
override rate but scored 35/100 at seed0, so it did not receive a 300-game evaluation.

Current decision: keep both gates as research artifacts and retain the active standalone policy as
GUI default. The gate mechanism and one-step online RL bootstrap are complete, but calibration from
one small validation split is not robust across seeds. Next use out-of-fold predictions from several
game-level folds and seed-diverse online replay to calibrate one threshold without manual sweeps.

## OOF Residual Gate Promotion

Gate v3 replaced the single validation split with five-fold game-level out-of-fold calibration.
Each row's calibration prediction came from five bootstrap members that had never trained on that
row's game. Thresholds were selected once from all 154 OOF predictions; the final five deployment
members then trained for a fixed five epochs on all data.

```text
OOF calibration:
  rows: 154
  calibrated overrides: 88 (57.1%)
  utility-weighted precision: 78.8%
  sign accuracy: 65.8%

gate v3 vs corrected teacher:
  seed0:   45/100 wins, 7.23% overrides
  seed50:  35/100 wins, 7.02% overrides
  seed100: 38/100 wins, 6.66% overrides
  aggregate: 118/300 wins, 0 draws

gate-v3 mirror:
  seed0/50/100 draws: 0/100, 0/100, 0/100
  aggregate: 0/300, zero illegal actions
  override rates: 6.88% / 5.55% / 6.45%
```

Gate v3 is promoted as the active algorithm and GUI default. The previous 112/300 standalone model
remains its immutable backbone and pure-policy baseline. The next RL step is to distill only OOF-gate
approved interventions back into a standalone actor, re-run the same 300-game gates, and then resume
R-NaD self-play from the improved standalone policy rather than making search mandatory forever.

## Gate-To-Standalone Distillation

The first standalone pass collected 400 complete gate-policy games. It retained every approved
override and 10% of fallback states, producing 4366 rows: 1813 overrides and 2553 fallbacks. The
trajectory override rate was 6.54%; 380 games contained at least one approved intervention. A
game-level split left 180 overrides in validation with no leaky or illegal rows.

The first objective used DPO only on approved teacher/student pairs and forward KL on every row.
It exposed a very narrow useful update window:

```text
epoch1: validation KL 0.00021; 40/31/37 = 108/300 wins, 0 draws
epoch2: validation KL 0.00080; seed0 26/100 wins
epoch3: validation KL 0.00171; seed0 29/100 wins
backbone:                         112/300 wins, 0 draws
```

Although relative teacher/student margin improved, only about 5% of approved validation pairs
actually changed absolute top-action ordering. The candidate changed long trajectories without
faithfully reproducing the 118/300 gate and was rejected.

A second independent 400-game shard stored the gate's final behavior distribution as at most 16
sparse actions per state. Override targets were teacher one-hot; fallback targets were the active
deployment distribution. Inverse-propensity weighting corrected the collection policy's 100%
override retention and 10% fallback sampling:

```text
rows: 4476 (1816 override / 2660 fallback)
trajectory override rate: 6.462%
IPW effective override rate: 6.391%
support size: 1..9; every target summed exactly to 1

full-network epoch1: 40/28/31 = 99/300 wins, 0 draws
full-network epoch2/3 seed0: 32/29 wins
policy-head-only epoch1/2/3 seed0: 32/29/29 wins
```

The behavior objective removed the sampling bias and reduced first-epoch KL to 0.00010, but did not
generalize across layout seeds. Freezing the belief torso did not help, so representation drift is
not the sole failure mode. The current hypothesis is coverage and gradient variance: roughly 4500
recorded states are too few for a 3600-action hidden-information policy. The next controlled run
combines this 400-game shard with 1200 new games and uses batch size 512, keeping about the same
number of optimizer steps per epoch while quadrupling layout coverage. Gate v3 remains active and
none of these standalone checkpoints is promoted.

The coverage hypothesis was tested directly with 1200 additional independent gate games. The two
shards agreed closely (6.462% and 6.481% trajectory overrides). Together they contained 17,831
recorded states and 7290 overrides. Batch size 512 kept training at 32 updates per epoch, matching
the 31 updates used by the 400-game run while quadrupling state diversity.

```text
1600-game behavior distillation:
  epoch1 seed0/50/100: 39/28/27 = 94/300, 0 draws
  epoch2 seed0/50/100: 37/36/27 = 100/300, 0 draws
  epoch3 seed0:        36/100, 0 draws
```

More data widened the locally useful seed0 window but did not improve cross-seed strength. Static
gate behavior distillation is therefore rejected as a research direction, not merely as one bad
hyperparameter point.

The next experiment replaced static labels with full gate-vs-gate terminal trajectories. A new
collector records exact source/destination behavior probabilities, terminal zero-sum returns, and
complete pre-action observations. R-NaD then computes off-policy V-trace/Q targets and NeuRD updates.

```text
32 gate games, default lr7e-6:
  importance ratio p99/max: 1.35 / 3.43
  Q abs p99/max: 0.52 / 15.39
  fixed-state mean KL / p99: 0.00578 / 0.0211
  strength: 33/100 at seed0

32 gate games, lr1e-6:
  importance ratio p99/max: 1.32 / 2.16
  strength: 26/100 at seed0

four independent lr1e-6 replicas, 128 games total:
  gate rollout seats: exactly 64/64 wins, 0 draws
  averaged model strength: 24/100 at seed0
```

The replica average removes the single-batch and seat-imbalance explanation but worsens strength.
Gate-mirror terminal improvement is systematically misaligned with best response to the corrected
teacher, so this R-NaD route is also rejected. Keep gate v3 active. The next standalone design should
freeze the qualified backbone and add a separately initialized nonlinear residual policy adapter;
it must gain conditional tactical capacity without globally rewriting the backbone policy heads.

That residual-adapter hypothesis was implemented and tested. The adapter freezes every backbone
parameter and inserts a two-block, 64-channel convolutional residual in spatial feature space. Its
final projection is zero-initialized, so untrained source/destination logits and values match the
backbone exactly. Checkpoints contain only the adapter and an immutable backbone reference; normal
evaluation loads them without search.

```text
adapter lr1e-4 epoch1 validation KL: 0.00820 (rejected without gameplay)
adapter lr1e-5 epoch1 validation KL: 0.000178
adapter lr1e-5 epoch1 seed0: 32/100 wins, 0 draws
```

The isolated nonlinear adapter also failed the seed0 screen. This closes the static-distillation
failure analysis: data volume (400/1600 games), exact target distributions, propensity correction,
full-network versus frozen-backbone optimization, and added nonlinear residual capacity all fail.
The learning objective, not model capacity, is the remaining bottleneck. Do not run more behavior
cloning variants on these shards. Keep the search-backed OOF gate active until genuinely stronger
sequence-level supervision or real expert records become available.

## Grouped Teacher Policy Optimization

The next branch optimized complete model-vs-recovered trajectories without imitating every search
action. Replicas in one group share the initial layout, model seat, and teacher RNG; only model
sampling differs. Terminal outcomes are standardized within each group, zero-advantage is assigned
to all-same groups, and every trajectory has unit total weight regardless of length.

The first implementation updated parameters after every minibatch. Exact replay showed that later
minibatches were no longer on-policy: 64 groups x 4 replicas at lr5e-8 reached behavior KL 0.03495
and changed deployment support on 2.52% of trajectories. Accumulating the same minibatch gradients
into exactly one optimizer step reduced the same-data result to KL 0.00712 and support change 0.73%.

```text
32 groups x 4, sequential lr1e-7: 33/100 seed0
32 groups x 4 continuation lr5e-8: rejected KL 0.01527; 33/100 diagnostic
64 groups x 4, synchronous lr5e-8: 38/41/30 = 109/300, 0 draws
backbone comparison:                    34/41/37 = 112/300, 0 draws
```

The larger controlled run collected 128 groups x 4 replicas: 512 games, 128 layouts, 17,186 model
decisions, 84 mixed-outcome groups, 158 wins, 354 losses, and no draws. The original lr5e-8 proposal
was rejected at KL 0.01113. Exact replay at lr4e-8 passed at KL 0.00925 and support change 0.73%, but
scored only 35/40/29 = 104/300. More independent layouts therefore reduced gradient noise without
fixing the strategic direction.

Fresh AdamW and full-batch SGD were compared on the same 512 games. SGD required lr1e-5 to pass the
same deployment trust region (KL 0.00937, support change 0.51%) and scored 35/100 at seed0. Across
17,186 fixed states, its deployment distribution exactly matched the AdamW candidate on 99.06% of
rows and top-1 agreed on 99.89%, so duplicate seed50/100 evaluation was skipped.

A cross-fitted value control variate then replaced the trajectory-constant advantage. Five group
folds linearly calibrated the frozen behavior value, formed per-step outcome-minus-value returns,
and normalized them inside each mixed layout group. Held-out explained variance was only 4.69%; a
separate frozen-torso value-head prototype peaked at 5.52% EV. The accepted candidate scored the
same 35/40/29 = 104/300, with zero draws. The current critic cannot supply useful tactical credit.

Engineering outcomes retained from this branch:

- exact deployment discretization is batched in Torch with stable-tie fallback and matches NumPy
  element-for-element; the 512-row probability transform improved from 0.120 s to 0.0043 s;
- grouped rollout replay materializes each compressed NPZ field once. The 512-game shard now loads
  in 1.12 s instead of repeatedly expanding a 346 MiB observation array until OOM;
- post-update diagnostics use a fixed contiguous order and recompute behavior KL/support after the
  optimizer step;
- trust-region backtracking interpolates behavior-to-proposal parameters and rechecks the actual
  discretized deployment distribution at every scale. A strict smoke target of KL <= 1e-4
  backtracked twice and accepted scale 0.25 at KL 5.86e-5 with 1.25% support change;
- every formal candidate still uses at least 100 games per seed and the three-seed promotion gate.

Decision: reject every grouped terminal/value candidate and keep OOF residual gate v3 active at
118/300 with zero draws. Do not spend more compute on terminal-return GRPO, fresh-optimizer sweeps,
or the current value head. The next learning signal must estimate belief-consistent action value at
the decision being changed, using common-determinization recovered continuations or real expert
records, before another standalone actor update is allowed.

## Soft Action Values And Deployment-Matched Counterfactuals

The paired generator previously discarded every candidate that missed a hard five-sample threshold.
It now supports `soft_all`: every root comparison is retained with mean advantage, sample standard
deviation, standard error, sign agreement, decisive fraction, and a bounded signal-to-noise weight.
The old accepted-only format remains compatible. The OOF gate loader now rejects non-finite or
negative weights and reports weighted correlation, decisive sign accuracy, and effective sample
size rather than treating row count as information content.

The first independent gate-boundary shard used 300 candidates x 5 common determinizations. Only 61
would have passed the old hard filter. The 300 rows had ESS 102.5, but active gate v3 predictions had
approximately zero weighted correlation with their paired values and only 52.9% weighted precision
on overrides. A combined soft OOF gate looked credible offline (correlation 0.282, calibrated
precision 80.5%) but scored only 31/100 at seed0 with a 3.65% override rate.

A higher-precision shard used 120 candidates x 15 determinizations. Standard error improved and the
active gate's weighted correlation rose to 0.183, but only 12 rows survived strict confirmation.
Two controlled candidates were rejected:

```text
v5, all 120 soft labels:        36/100 seed0, 3.01% overrides
v6, 12 strict labels at 4x:     35/100 seed0, 7.44% overrides
active gate v3 comparison:      45/100 seed0, 7.23% overrides
```

The old paired continuation was then audited. After the root action it gave both players recovered
full-information search on the sampled true board, while deployment is an observation-only model
against recovered belief search. A new `deployment_matchup` mode keeps the root player's frozen
deployment policy and the formal belief teacher for the opponent, with common root determinizations
and matched RNG seeds across branches. Unit and real-environment smoke tests cover this path.

The first deployment-matched shard retained 120 x 5 labels. Its active-gate correlation was -0.371
and override precision was 51.1%, showing that recovered-selfplay Q and actual matchup Q disagree.
The only OOF gameplay candidate scored 32/100 at seed0 and was rejected. No soft, strict, or
deployment-matched action-value artifact was allowed to update the actor.

Finally, a direct residual-gate-versus-backbone evaluator was added. It alternates gate seats and
reports Wilson 95% intervals. Active gate v3 produced:

```text
seed0:   47 gate / 53 backbone
seed50:  47 gate / 53 backbone
seed100: 54 gate / 46 backbone
aggregate: 148 / 152, 0 draws
gate score: 49.33%; Wilson 95% CI [43.72%, 54.96%]
```

The 118/300 versus 112/300 recovered result is therefore not proof of general improvement and may
be a small matchup-specific effect inside evaluation noise. Gate v3 stays as the GUI default for
continuity, but its status is provisional. Future promotion requires all three: under-30% draw rate,
recovered benchmark improvement, and a direct cross-play confidence lower bound above 50%.

## Offline Matchup IQL And Randomized Recovered Treatment

The root counterfactual experiments did not estimate the value of the deployed matchup policy.
A new sharded trajectory contract therefore folds the fixed recovered opponent into a semi-MDP
transition from one model decision to the next. It records canonical information states, exact
behavior propensities, deployment support, terminal rewards, same-game next indices, and complete
game IDs. Validation rejects cross-game pointers, malformed terminal rewards, and unsupported
actions. The first formal gate-vs-recovered dataset contained 500 games and 17,386 decisions:
162 wins / 338 losses / 0 draws, 1,123 gate overrides, and 20 explicitly marked support escapes.

A frozen-torso twin-Q/expectile-V critic was cross-fitted over five 100-game validation folds.
Pure Bellman IQL reached only 0.091 OOF Q/outcome correlation and a 0.006 advantage top/bottom
outcome gap. A 50/50 Monte Carlo/TD target trained for ten epochs improved those to 0.147 and
0.230, but the signal existed only after timestep 10. A phase-restricted synchronous AWR adapter
passed deployment trust-region backtracking yet scored 31/100 at seed0 versus the recovered
benchmark, below the 34/100 backbone, and was rejected.

The next dataset randomized the only learning treatment: with probability 0.30 the model executed
the recovered belief teacher's actual proposal, otherwise it sampled the frozen deployment policy.
The saved propensity is the complete mixture probability, including overlap between teacher and
student actions. All proposals stayed inside deployment support. The 500-game shard contained
16,476 decisions, exactly 4,951 teacher-component samples (30.05%), and scored 181/319/0.

On this randomized coverage, the identical OOF critic improved to 0.213 Q/outcome correlation,
0.154 advantage/outcome correlation, and a 0.391 advantage top/bottom gap. This proves action
coverage was a material critic bottleneck. It did not make the continuous actor update valid:
AdamW and SGD proposals, including teacher-positive-only AWR, could not simultaneously increase
the exact deployed probability of selected actions, keep mean deployment KL <= 0.005, and keep
support change <= 0.5%. The 16-bin transform reversed the objective after safe backtracking, so no
mix30 AWR checkpoint reached gameplay evaluation.

The executed-action Q predicted outcomes but did not support counterfactual action comparison:
on 4,951 OOF teacher-treatment rows, `Q_teacher - Q_student` had -0.009 correlation with outcome.
A cross-fitted gradient-boosted causal T-learner used the known 0.30 propensity instead. Its top-20%
state subset covered 483 games and 965 treated rows, with doubly robust effect +0.123 and a
game-cluster bootstrap 95% interval [+0.052, +0.200]. This was a real one-step causal result, but
not a dynamic-policy guarantee. A 4/5-vote runtime gate selected 6.97% of decisions and scored
33/100; a coverage-calibrated 3/5 gate selected 15.8% and scored 29/100. Both had zero draws and
were rejected.

Decision: retain the randomized binary-treatment dataset and causal audit machinery, but do not
deploy either causal gate. The next method must solve the sequential binary control problem where
actions are `student policy` and `recovered proposal`. Fitted Q iteration can use the complete
0.70/0.30 behavior support to value the current treatment together with future gate decisions;
one-step CATE must not again be interpreted as the value of a repeated dynamic policy.

## Sequential Gate, Capacity, And Belief-Vote Audit

Action-conditioned twin-Q fitted iteration confirmed a static treatment subgroup on an independent
1000-game holdout: the selected states had estimated effect +0.127 with a game-cluster 95% interval
[+0.020, +0.237]. Repeating that decision as a runtime policy scored only 34/33/30 = 97/300.
An on-policy binary meta-controller then used three updates of 256 games while freezing the
backbone and recovered proposal generator. Its teacher probability increased from 10.0% to 12.0%,
but the independent seed0 result was 33/100. Both sequential-gate branches were rejected.

A 3.40M-parameter spatial Transformer was trained on exactly the corrected 7179-row recipe. It
improved best validation policy loss from 2.159 to 2.040, yet scored 37/35/25 = 97/300. Epoch3,
chosen to test early stopping before the train/validation gap widened, scored only 30/100 at seed0.
Global model capacity is therefore not the current bottleneck.

The recovered belief search itself was audited. A new expected-value variant evaluates every
public legal root action on every globally count-consistent determinization instead of electing the
most common per-sample argmax. Risk-neutral search scored 55/51/40 with two draws, or 147/300 score,
against the fixed teacher. A one-standard-error lower-confidence version scored 54/100 at seed0.
Neither became a stronger teacher, and all-action evaluation cost roughly four times the baseline.

The teacher previously discarded every non-unanimous three-sample state and stored only synthetic
rank scores. A new 300-game on-policy shard retained nine-sample vote distributions for 20,940
unique states. It had no exact overlap with the old shards, 93.7% of rows were non-unanimous, mean
sparse support was 3.37 actions, and mean target entropy was 0.969.

```text
soft vote distribution, epoch8:       35/26/31 = 92/300, 0 draws
confidence-weighted hard vote, ep5:   37/34/22 = 93/300, 0 draws
anchored ranked-vote DPO, lr3e-8:     36/23/22 = 81/300, 0 draws
standalone backbone:                  34/41/37 = 112/300, 0 draws
```

The soft target incorrectly turned belief uncertainty into behavioral randomness. Hard plurality
targets preserved the seed0 gain but still collapsed on seed100. Anchoring did not repair this:
raw validation KL was only 0.000040, while the exact 16-bin deployed KL was 0.0815 and 6.71% of
states changed support. The DPO trainer now computes exact deployed KL, total variation, support
change, and top1 change. It emits `rejected.pt` instead of `best.pt` unless deployed KL is at most
0.005 and support change is at most 0.5%.

Finally, policy distillation had trained on the raw no-combat ratio while deployment replaced that
plane with the alpha=2 eagerness transform. Canonicalization now applies the configured transform.
A controlled retrain improved validation loss slightly but scored only 35/33/32 = 100/300. Removing
the deployment transform from the old backbone scored 34/100 at seed0, and deterministic argmax
deployment scored 42/38/33 = 113/300. These are useful contract diagnostics, not promotions.

Decision: keep residual gate v3 and the original 7179-row backbone unchanged. Retire further static
search-label expansion, vote-temperature sweeps, policy-capacity sweeps, binary meta-controllers,
and raw-KL-only actor updates. The next algorithm must optimize a single, differentiable deployment
policy end to end or use an information-set re-solving/search policy whose training and runtime
semantics are identical. A ReBeL/Student-of-Games style public-belief search with learned leaf values
is the preferred no-human-data direction; root determinization voting is exhausted.

## Public-Belief Re-Solving And Leaf-Value Audit

A ReBeL-style pilot now separates one sampled private truth from every acting policy's information
set. Root candidates share three count-consistent truth samples and rollout RNG. After each action,
the next actor receives a newly sampled opponent assignment from that actor's public belief before
a depth-1 recovered search chooses the next move. Four-ply branches are evaluated in one leaf batch.
Swapping two unrevealed opponent truth pieces leaves both the resolver and the recovered heuristic
leaf unchanged in tests.

The original convolutional value leaf was evaluated first against the fixed corrected recovered
teacher:

```text
active convolutional leaf:
  seed0:   51/47/2, score 52/100
  seed50:  46/52/2, score 47/100
  seed100: 46/54/0, score 46/100
  aggregate: 143/153/4, score 145/300 = 48.33%
```

The resolver is structurally valid and has zero illegal actions, but it is not a stronger teacher.
An independent 20,940-state calibration audit then showed that the rejected spatial Transformer
had better bounded value EV than the convolutional model (13.21% versus 7.13%) and much less bias.
Replacing only the leaf checkpoint nevertheless scored 44/100 at seed0. Better global value
calibration did not improve sibling action ordering.

A dedicated outcome value route corrected the policy-distribution mismatch. It generated 300
complete recovered-belief-search mirror games with 19,125 states, only three draws, no duplicate
game/move keys, and no leaky rows. A frozen-torso, 16.6K-parameter value head used a 240/60
game-level split and equal total weight per game. Holdout MSE improved from 1.0100 to 0.9006,
explained variance from 5.71% to 9.93%, and sign accuracy from 52.70% to 61.39%. Its resolver still
scored only 43/100 at seed0.

The next dataset targeted the actual root decision. The resolver exposes its exact common-truth
candidate branches as a tested API. Sixty independent recovered games supplied 116 roots. After
removing branches already terminal inside the four-ply horizon, 221 decisive sibling groups and
872 non-leaky leaves produced 1,035 group-balanced preference pairs. Frozen-head ranking improved
held-out pair loss from 0.7053 to 0.6999 and weighted accuracy from 51.52% to 54.15%, but gameplay
reached only 46/100.

Finally, a non-neural upper-bound diagnostic replaced the learned leaf with the recovered static
evaluator averaged over three fresh actor-belief samples. The legacy score normalization was fixed
at 3000 and not swept. It scored 49/100 at seed0. This is below the original convolutional leaf's
52/100 screen, so larger sibling datasets are not justified under the same top-4 candidate and
four-ply backup semantics.

Decision: reject all learned leaves and the heuristic leaf as stronger policies; do not run
seed50/100 for failed seed0 screens and do not change the GUI default. Keep the branch-generation,
value-calibration, and game-balanced tooling. Close fixed top-4/horizon-4 leaf expansion. The next
method must improve the sequential information-set policy itself or its candidate/backup operator,
with runtime and training semantics identical, rather than fitting another global terminal value.

## Exact Deployment Policy And Anchored Support

The original checkpoint was audited under four runtime probability contracts. `continuous` keeps
the masked raw policy, `thresholded` removes mass below 0.03, and `budgeted` uses the exact 16-bin
deployment transform only to choose support before renormalizing the raw policy inside that support.

```text
continuous:  30/24/28 =  82/300, 0 draws
thresholded: 32/22/33 =  87/300, 0 draws
discrete:    34/41/37 = 112/300, 0 draws
budgeted:    40/43/35 = 118/300, 0 draws
```

Budgeted deployment therefore recovered six games without changing weights and tied residual gate
v3 on the recovered benchmark. Direct budgeted-versus-discrete cross-play was 155/145 over 300
games, with Wilson lower bound 46.03%, so it was not promoted or made the GUI default. A head-only
dequantization distillation reduced holdout raw-policy KL from 0.2796 to 0.1815 but scored only
32/100 under continuous deployment and was rejected.

Dynamic budgeted-support GRPO and sequence DPO still crossed discrete support boundaries. A new
`anchored_budgeted` contract lets a frozen support checkpoint select the exact deployment action
set while the current network supplies differentiable mass inside it. The first replay updates had
zero support change and no line-search backtracking, but both scored 40/100 at seed0. A deployment-
matched ranked-vote DPO passed at KL 3.83e-5 and zero support change yet scored 35/100. Reopening the
randomized-treatment IQL/AWR actor update also worked mechanically: OOF-selected action probability
rose by 0.00572 at mean KL 0.000582, but gameplay scored 30/100. A conservative ranked-vote support
selector with the original network's mass scored 36/100. All were rejected.

Three on-policy grouped GRPO rounds then exposed a cross-device contract bug. CPU collection and
GPU training could make different 16-bin support choices on a tiny number of numerical boundary
states. Most action log-probability differences were below 0.003, but rare support mismatches
reached 25.6 and inflated measured behavior KL to 0.012. The rollout contract now stores the actual
canonical deployment support at collection time. GRPO, trajectory DPO, NPZ replay, and trust-region
diagnostics consume this immutable mask. A CPU-collection/GPU-replay smoke reduced identical-policy
behavior KL to 3.17e-7 with zero clip and support changes.

The corrected two-round on-policy run collected 1,024 games and 35,968 model decisions. Both
updates passed without backtracking:

```text
update1: 88/128 mixed groups, behavior KL 3.33e-7, seed0 38/100
update2: 87/128 mixed groups, behavior KL 3.45e-7, seed0 38/100
```

Because lr5e-8 was behaviorally tiny after removing the boundary artifact, a controlled replay at
lr2e-6 raised behavior KL to 4.89e-5 while preserving exact support. It regressed to 31/100. This
closes terminal-outcome grouped best response under the corrected deployment contract; no further
learning-rate sweep is justified.

Decision: retain budgeted deployment as a provisional tied runtime improvement and retain anchored
support plus support-exact rollouts as infrastructure. Reject every new actor checkpoint in this
section and keep residual gate v3 as the GUI default. The next mainline is deployment-matched R-NaD
self-play: behavior sampling, target/reference policies, regularized rewards, V-trace ratios, and
NeuRD updates must all use the same stored anchored joint distribution. Fixed recovered search
remains the primary external benchmark, not the sole best-response training objective.

## Deployment-Matched R-NaD And Support Reranking

Deployment-matched R-NaD was implemented end to end. Collection records the exact anchored support
seen by the actor; behavior, target, reference, V-trace, and both NeuRD stages use the same joint
distribution. A five-update warm start from the 7179-row backbone was numerically stable, with zero
collection draws, importance-ratio p99 below 1.002, and no illegal actions. It nevertheless scored
only 31/23/26/33/35 out of 100 against recovered search at updates 1-5.

Gradient attribution on an exactly repeated update found policy/value gradient norms of 22.80 and
16.44, with shared-torso cosine 0.05. Removing the value loss reduced fixed-state deployment KL
from 0.001249 to 0.000567 but worsened gameplay from 31/100 to 29/100. Increasing the batch from 16
to 128 complete games reduced policy-gradient norm to 7.72. The joint actor/critic update reached
36/100 and actor-only reached 34/100. Larger batches reduce estimator noise, but neither critic
decoupling nor the corrected deployment contract makes the self-play direction a recovered best
response. All checkpoints are rejected.

The implementation was compared to OpenSpiel v1.3's R-NaD reference. The first warm-start update
has identical current and regularization policies, so entropy-reward interpolation and off-policy
V-trace details are inactive. On 20,940 independent vote states, every tested self-play update
slightly reduced the recovered top-action probability; the large-batch joint update changed only
the objective more reliably, not toward the external teacher.

A dense label branch then evaluated every public legal root action on the same three globally
count-consistent determinizations. One hundred independent model games produced 6,747 states, zero
rejections, and top-16 expected-value rankings. On average 2.70 ranked actions were inside the
frozen deployment support, and 86.3% of validation states had at least one usable pair. Anchored
DPO passed at KL 5.07e-5 with zero support change but scored 33/100.

Finally, a frozen-backbone action-conditioned reranker changed only probability mass inside the
existing support. Its residual scale was calibrated on held-out games rather than swept:

```text
dense expected-value labels:
  validation pair accuracy 66.37%, target KL 0.001, top1 change 2.60%
  runtime KL 0.000873, result 27/100, 0 draws

standard nine-vote labels:
  validation pair accuracy 66.18%, target KL 0.001, top1 change 3.16%
  runtime KL 0.001000, result 36/100, 0 draws
```

The expected-value reranker had only 54.49% pair accuracy on the independent standard-vote states
and pair loss 0.784, exposing disagreement between two plausible recovered objectives. Matching
the benchmark labels directly improved the screen but still did not beat the 40/100 budgeted
backbone. Reject both rerankers and the dense DPO candidate; do not run seeds 50/100 or change the
GUI default.

Decision: close warm-start R-NaD, static recovered ranking, and support-only reranking as immediate
standalone improvement paths. Retain exact support rollouts, gradient-interference metrics, the
dense common-determinization dataset, and the reranker code as diagnostics. The next teacher must
first prove stronger as an online information-set policy. A real public-belief CFR/re-solving
operator, with regret matching over sampled ranges and a tested leaf boundary, should be evaluated
against recovered search before any further distillation.

## Sampled Information-Set CFR And CFR Behavior Distillation

The previous resolver averaged root actions over determinizations but followed one recovered-search
continuation per branch. It did not share decisions or accumulate counterfactual regret at later
information sets. `PublicBeliefCFRResolverAgent` now builds an explicit sampled extensive-form tree:

- count-consistent root truths are chance outcomes;
- every decision key is derived from the acting player's observation and legal mask;
- equal information sets share one action abstraction, cumulative CFR+ regret, and average policy;
- terminal leaves are exact and boundary leaves use a non-leaky batch evaluator;
- root actions are sampled from the converged average behavioral strategy.

The standalone solver converges to 50/50 for both players in matching pennies. Military-chess tests
verify legal actions, normalized root strategies, and exact invariance when two unrevealed opponent
truth pieces are swapped. The formal two-ply configuration was fixed before evaluation:

```text
horizon=2, roots=3, root K=4, deeper K=3, CFR+=64
leaf=recovered heuristic, belief samples=3, normalization=3000

seed0:   51/49/0
seed50:  57/43/0
seed100: 53/46/1
total:   161/138/1, score 161.5/300 = 53.83%
```

There were zero illegal actions. Across seeds, root entropy was about 0.358 and mean positive regret
about 0.00351. The decisive-game Wilson 95% interval is [48.18%, 59.41%], so the point estimate
passes the research gate but does not establish deployment superiority. It does exceed the old
rollout resolver's 145/300 score under the same opponent. The GUI remains residual gate v3.

Two boundary/depth checks were formal 100-game screens:

```text
active convolutional network leaf, h2:       49/100, rejected
recovered heuristic leaf, h3/deeper K2:      52/100, rejected on cost/strength
```

The h3 tree averaged 22.59 decision nodes and 18.58 information sets per solve, versus 9.59 and
7.59 for h2. It needed about 21 minutes with 16 workers for one seed and gained only one seed0 win.
No seed50/100 expansion is justified.

A dedicated generator then played the accepted h2 CFR policy against recovered search and stored
the exact root behavior distribution as log probabilities. The resulting artifact is:

```text
runs/policy_dataset/public_belief_cfr_h2_s3_rootk4_actionk3_i64_g100_seed1490_nonleaky.npz
100 games, 3,822 rows, 53/47/0
3,822 unique (game, move, player) keys, zero leakage, zero illegal sampled actions
mean support 3.997, mean entropy 0.3339, mean positive regret 0.003625
```

The active backbone agreed with the CFR top action on only 20.28% of these states. Three transfer
routes were audited rather than treating the stronger online teacher as automatically learnable:

```text
cumulative scratch distillation, 11,001 rows:
  heldout CFR CE 2.543 -> 2.476, support change 94.4%, seed0 32/100

frozen-support CFR forward-KL distillation:
  target coverage 60.1%, eligible rows 96.6%
  deployment KL 0.00099995, support change 0, seed0 28/100

CFR-only scratch distillation, 3,822 rows:
  best validation top1 17.96%; epoch10 train top1 87.33%
  rejected offline without gameplay evaluation
```

The frozen-support route includes a tested loss that projects behavior targets into the exact
reference support, weights by retained target mass, adds explicit reference forward KL, and
interpolates the trained parameter direction by binary search to a validation deployment-KL target.
Its gameplay failure is therefore not another raw/deployed support mismatch.

Decision: retain h2 sampled CFR as the primary online research teacher and hard opponent. Close
larger behavior-only shards, soft-target temperature sweeps, and smaller KL sweeps. The next unit is
iterative regret/value learning: expose action regrets and sampled ranges for every CFR information
set, train a range-conditioned advantage/value model with reservoir replay, and feed it back into
the same solver as candidate prior and boundary evaluator. This follows the Deep CFR/ReBeL pattern
without introducing multiple conflicting teachers.

## CFR Regret Reservoir And Candidate-Prior Result

The solver now exposes root action Q, centered advantages, cumulative CFR+ regrets, and a non-leaky
record for every unique information set in the sampled tree. Each record contains only the acting
player's observation, public legal mask, candidate actions, average strategy, regrets, depth, role,
and occurrence count. Tests require the occurrence sum to equal the solver's decision-node count.
Non-root Q/advantage fields remain missing rather than receiving synthetic labels.

Two 100-game root shards supplied 8,367 rows. A frozen-backbone ranker trained on root advantages
improved held-out pair accuracy from 53.48% to 55.95%, but the seed0 hard result was only 52/46/2
(score 53/100). The next reservoir exported all tree information sets:

```text
narrow all-information-set reservoir:
  100 games, 31,237 rows, 3,743 roots, 27,494 depth-1 states
  8.35x supervision amplification, 98.35% pair-eligible, zero leakage
  regret ranker pair accuracy 54.07% -> 58.58%, top1 36.92% -> 42.20%
  all-layer prior: 53/45/2, score 54/100
  non-root-only prior: 53/47/0, score 53/100
```

The aggregate offline gain was asymmetric: depth-1 pair accuracy improved by 5.22 points, while
root accuracy fell by 1.65 points. A full-legal deployment audit then exposed the larger contract
failure. The learned top-K changed the recovered expert support on 98.75% of root states and 99.60%
of depth-1 states. Mean expert-support recall was only 22.7% and 18.7%; best-regret action recall was
34.4% and 31.2%. The model had learned within-support ordering but was being used as an unsupported
global candidate-recall model.

A wider labelled proposal pool corrected that mismatch:

```text
wide recovered pool reservoir:
  horizon2, roots3, root K8, response K6, CFR+64
  50 games, 33,879 rows, 15.12x amplification, 98.84% pair-eligible
  root estimator:     pair accuracy 59.16% -> 62.67%
  opponent estimator: pair accuracy 57.17% -> 59.52%

deployment compression to K4/K3:
  role-specific full compression: 49/51/0
  keep recovered response top2 plus one learned pool slot: 48/52/0
```

All formal screens used 100 games at seed0 and had zero illegal fallbacks. No candidate reached the
pre-registered 55/100 expansion threshold, so none received seed50/100 evaluation or GUI promotion.
The low draw rates remained healthy, but offline cumulative-regret ranking did not improve the
online h2 policy.

Decision: retain the information-set reservoir, role filtering, supported-pool compression, and
diagnostics as infrastructure. Reject every regret-prior checkpoint as a stronger policy. Stop
tuning candidate scopes or learned slots. The next Deep-CFR unit must store traversal-time
instantaneous counterfactual regrets with iteration/reach weights under external sampling, train
role-specific advantage estimators on that reservoir, and derive actions through regret matching.
Final accumulated CFR+ regret is a solver state, not a sufficiently stable supervised target.
