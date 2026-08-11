# Horizon-7 fresh-chain research update: H-SCF-14 and H-SCF-15

Date: 2026-08-04

## Scope

This update continues the benchmark-independent sampled counterfactual line.
Oracle, recovered search, heuristic score, and full-board win rate are not
training labels or promotion gates here. The game is the exact horizon-7
reduced imperfect-information game with 144 chance outcomes, 157,750 nodes,
59,268 perfect-recall information sets, and exact exploitability/W/L/D.

## H-SCF-14: registered result remains 2/3 failure

H-SCF-14 copied the complete H-SCF-13 generator-to-deployment chain on fresh
seeds 7950/7960/7970. Delayed-average exploitability was report-only, while
direct exploitability remained a registered `<=0.005` component gate.

| generator seed | average | direct | 0.5 target | deployed | KL |
|---:|---:|---:|---:|---:|---:|
| 7950 | 0.012928 | 0.000829 | 0.004267 | 0.004403 | 0.006030 |
| 7960 | 0.011532 | 0.004249 | 0.006078 | 0.006215 | 0.006586 |
| 7970 | 0.009953 | 0.007128 | 0.004875 | 0.005594 | 0.006885 |

Seed 7970 failed only the direct component gate. All three conservative
targets and all three c128 two-stage deployments passed. H-SCF-14 is still a
formal 2/3 failure; the registered gate is not changed after seeing results.

Seed 7970's direct failure was mostly player-0 best-response gap: 0.013265
versus player-1 gap 0.000992. The fixed 1:1 blend reduced the player-0 gap to
0.006630 and kept target exploitability at 0.004875. This confirms that the
average row acts as a useful regularizer for a sharp, seed-sensitive direct
strategy.

## H-SCF-15 development sweep

Before any new H-SCF-15 generator was started, a sealed development sweep
evaluated global direct fractions `0.00..1.00` in steps of 0.05 on the six
H-SCF-13/14 chains. It was explicitly development-only and could not
reclassify either earlier study.

The minimax fraction was 0.70:

| direct fraction | worst exploitability | mean exploitability | <=0.005 |
|---:|---:|---:|---:|
| 0.65 | 0.004987 | 0.003927 | 6/6 |
| 0.70 | 0.004835 | 0.003678 | 6/6 |
| 0.75 | 0.004934 | 0.003448 | 6/6 |

The optimum is a broad 0.65--0.75 plateau rather than a single grid spike.
Pure direct minimized mean exploitability but had a worse maximum (0.007128),
so robust selection correctly retained an average-strategy regularizer.

## H-SCF-15: compute-bounded confirmation failed 1/3

The user-set runtime rule requires estimating long tasks from measured
history and avoiding runs over five hours. A fresh 100-iteration family would
take about 10.2 hours, so H-SCF-15 preregistered three parallel 50-iteration
generators and the frozen 0.30 average + 0.70 direct target. Total measured
wall time, including audits and six c128 fits, was 4 hours 31 minutes.

Average and direct exploitability were diagnostics. The actual exact target
had a stricter `<=0.0075` gate; final neural deployment retained `<=0.01`.

| generator seed | average diag | direct diag | 0.7 target | deployed | KL |
|---:|---:|---:|---:|---:|---:|
| 8010 | 0.015799 | 0.007876 | 0.007435 | 0.007329 | 0.006053 |
| 8020 | 0.021254 | 0.009187 | 0.008613 | 0.008606 | 0.006611 |
| 8030 | 0.025816 | 0.011866 | 0.010378 | 0.009228 | 0.007315 |

Only seed 8010 passed the exact target gate. H-SCF-15 is therefore a formal
1/3 failure, even though all three final deployed policies passed their 0.01
gate and every KL, delta, draw, alias, and generator-draw gate passed.

A preregistered post-hoc diagnostic swept all fractions on only the fresh
H-SCF-15 chains. The fresh minimax moved from 0.70 to 0.55, but its worst
exploitability was still 0.010007. No grid fraction made all three targets
pass 0.0075. The 0.70 worst value was 0.010378, only 0.000371 worse than the
post-hoc optimum. The primary failure is insufficient 50-iteration
counterfactual convergence, not catastrophic blend overfitting.

## Lessons

1. Do not reclassify failed studies by demoting the gate that failed. H-SCF-13,
   H-SCF-14, and H-SCF-15 remain 0/3, 2/3, and 1/3 respectively.
2. Component exploitability is useful diagnosis, but the conservative policy
   can be stronger than either component through complementary player gaps.
3. Neural deployment is no longer the main bottleneck. Across H-SCF-13/14/15,
   all nine deployed policies were below 0.01 with low KL and delta.
4. Fifty sampled-CFR iterations fit the runtime budget but do not consistently
   meet the stricter exact-target gate. A different blend cannot repair this.
5. New long runs must include a measured total wall-time estimate and remain
   below five hours; splitting a new experiment does not excuse a total budget
   above that limit.

## Next direction

The next variable must improve counterfactual convergence per wall-clock hour,
not add search teachers, network width, policy-fit steps, or another blend
sweep. The leading development candidate is warm-started advantage fitting:

- retain each player's previous advantage network as the next iteration's
  initialization while resetting the optimizer;
- reduce per-iteration fit steps so a 100-update trajectory can fit within the
  five-hour wall-time budget;
- preserve fresh stratified traversals, cumulative regret semantics, delayed
  average, exact target audit, and the frozen 0.70 robust blend;
- first test deterministic resume equivalence and weighted fit diagnostics;
- then run one development seed with a preregistered time budget; only a clear
  exact-target improvement justifies three fresh confirmation seeds.

This is an optimization-efficiency experiment, not a capacity increase. The
existing c128 deployment head has already shown sufficient representation and
fit quality. No reduced checkpoint is promoted to the GUI or full board.

## H-SCF-16-dev: advantage warm-start passed the paired screen

H-SCF-16-dev used a fresh paired seed 8050 with 50 iterations, 256 stratified
traversals/player/iteration, and only 100 advantage fit steps. Cold and warm
arms were identical except that warm retained each player's previous network
and reset Adam every iteration. A deterministic continuous-versus-resume
smoke test had already matched every substantive tensor, RNG state, memory,
and final metric exactly.

| object | cold reinit | warm-start | relative reduction |
|---|---:|---:|---:|
| delayed average | 0.073641 | 0.002500 | 96.60% |
| cumulative-regret direct | 0.082899 | 0.005271 | 93.64% |
| fixed 0.30/0.70 target | 0.071376 | 0.003914 | 94.52% |
| final current | 0.124441 | 0.005044 | 95.95% |

Warm average and conservative draw were 9.76% and 9.66%, so the gain did not
come from defensive draws. Conservative player gaps were 0.005951/0.001876,
all direct and conservative canonical conflicting-alias counts were zero, and
the effective runtime ratio was 1.000024. Every preregistered development gate
passed.

The mechanism is visible in the fit diagnostics. With 100 steps and a fresh
network every iteration, final cold weighted MSE remained 0.267808/0.323012.
Warm-start reduced it to 0.006252/0.006494 while still resetting optimizer
state. The old learner was repeatedly spending its small budget relearning
the representation; warm-start instead tracked the changing cumulative-regret
target. Exact strategy improvement therefore followed the loss improvement,
rather than being a loss-only artifact.

The runtime lesson is equally important. The original 1.9-hour estimate from
linear fit-step scaling was wrong. Completed-contract time was 4.40 hours per
arm, and the resumed paired wall segment took 3 hours 34 minutes. External
sampling, tree/data construction, and intermediate exact reports dominate
enough that 250-to-100 fit-step scaling is not a wall-time model.

H-SCF-16-dev is a one-seed development pass only. It does not reclassify
H-SCF-13/14/15, train a deployment head, promote a GUI model, or establish
full-board strength. The next confirmation should use three fresh warm seeds,
retain the 50-iteration/0.70-target exact gate, omit intermediate exact reports
after proving this does not change training state, and stay below five hours.

## H-SCF-17: three-seed confirmation stopped on compute budget

H-SCF-17 attempted three fresh warm-start chains at the unchanged 256
traversals/player/iteration, with terminal-only exact reporting. The
evaluation-frequency no-drift check passed exactly, but removing intermediate
reports was not enough to make the family safe under five hours. At about 181
minutes all chains had only completed iteration 20; completed checkpoint times
were 6069--6717 seconds and the 20--30 segment had not finished.

The run was stopped before its 4.6-hour generator timeout once measured
late-coverage throughput no longer left reasonable time for generation plus
six exact audits. All stderr files were empty and all iteration-20 checkpoints
were valid. There are no terminal reports or strength audits, so H-SCF-17 is a
compute-budget failure with no 0/3 or pass/fail strength interpretation. It
must not be resumed in pieces to evade the total-time rule.

This refines the runtime diagnosis: intermediate exact reports were removable
but not the dominant remaining cost. The next controlled variable is sampled
traversals/player/iteration. A development budget comparison should retain
warm-start, 50 iterations, 100 fit steps, delayed average, and the 0.70 exact
target, then choose the lowest traversal count that preserves the <=0.0075
target gate with a credible family runtime below five hours.

## H-SCF-18: paired compute failure, t144 diagnostic pass

The t144/t192 paired development run was downgraded before terminal strength
metrics after their iteration-10 wall times reached 42.2/60.9 minutes. The
t192 arm projected beyond five hours before audits and was stopped together
with the paired follow-up. H-SCF-18 therefore remains a compute-budget failure
and has no paired strength result.

The unchanged t144 arm continued only as a preregistered diagnostic and
finished in 9,604.95 completed seconds. Its average/direct/fixed-0.70-target
exploitability was 0.006219/0.001771/0.002990, target draw was 9.76%, and all
direct/target alias conflicts were zero. This passes the frozen activation
gate for a new 3-seed confirmation but cannot pass H-SCF-18 or promote seed
8090. H-SCF-19 is activated at fresh seeds 8100/8110/8120 with 144
traversals/player and unchanged warm-start semantics.

## H-SCF-19: 144-traversal warm family passed 3/3

Fresh seeds 8100/8110/8120 completed in 8,105--8,133 seconds per generator.
The full concurrent generation, six sequential exact audits, and summary took
about 2 hours 25 minutes. Fixed 0.30-average/0.70-direct target
exploitability was 0.005563/0.007498797/0.003577; target draw stayed between
9.60% and 9.90%, and all canonical alias conflicts were zero. The family
therefore passes 3/3.

Seed8110 passed by only about 1.2e-6, so this is a narrow exact pass, not a
claim that 144 traversals have abundant margin. The result accepts the
horizon-7 generator algorithm unit and confirms the H-SCF-16 warm-start
mechanism across fresh seeds. It does not accept the one-step deployment head,
promote a checkpoint, or establish full-board strength.
