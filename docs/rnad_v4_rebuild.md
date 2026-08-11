# R-NaD V4 Rebuild

Date: 2026-07-10

Implementation status (2026-07-12): P0-P2 are complete. P3 produced a numerically stable
two-stage on-policy R-NaD implementation, but its first promotion-grade seed0 deployment mirror
test drew 98/100 games. Full-episode outcome stratification also failed to improve raw play.
See `docs/rnad_v4_experiment_log.md`. The suffix curriculum failed its seed0 gate. The active
standalone backbone comes from belief-consistent search-policy distillation plus on-policy DAgger.
An OOF-calibrated residual gate now wraps that frozen backbone, scores 118/300 against the corrected
teacher, passes gate-vs-gate mirror with 0/300 draws, and is the GUI default.

## Decision

Retire the PPO/BC/recovered-response lineage as model candidates. V57 and every measured recent
checkpoint fail because deterministic mirror draws are 92%-100%. No old checkpoint initializes the
new policy. Full-information RecoveredSearch remains a benchmark; the corrected joint-belief
variant is now the non-leaky policy-improvement teacher used by DAgger.

The new primary algorithm is a DeepNash-style Regularized Nash Dynamics (R-NaD) system. DeepNash
is the closest successful public precedent: Stratego is a long-horizon, two-player zero-sum game
with hidden piece identities, a large discrete action space, bluffing, and repeated-play failure
modes. It learned from scratch through model-free self-play and was designed to converge instead of
cycling around a Nash equilibrium.

ReBeL is not the first implementation target. It is principled, but requires search over public
belief states and repeated subgame solving. The current project does not yet have a compact exact
public-belief state, so ReBeL would multiply the existing belief-search cost before fixing the
learning dynamics.

Primary references:

- [DeepNash / R-NaD paper](https://arxiv.org/abs/2206.15378)
- [ReBeL paper](https://papers.nips.cc/paper_files/paper/2020/hash/c61f571dbd2fb949d3fe5ae1608dd48b-Abstract.html)
- [OpenSpiel algorithm catalogue](https://github.com/google-deepmind/open_spiel/blob/master/docs/algorithms.md)

## Non-Negotiable Gates

Gate G0 runs before every strength comparison:

```text
mode: deployment-policy mirror self-play
seeds: 0, 50, 100
games: >=100 per seed
illegal action fallbacks: 0
draw rate: <0.30 on every seed and on the 300-game aggregate
```

Failure of G0 retires the checkpoint. Oracle, recovered, Elo, reward, and hard scores cannot rescue
it. `scripts/check_draw_gate.py` is the executable authority.

Only after G0 passes:

1. G1: 300 games against RecoveredSearch depth1/top4, alternating seats.
2. G2: 300-game cross-play against every earlier G0-passing model.
3. G3: three independent training seeds; at least two must pass G0.
4. G4: no hidden-information leakage and zero illegal-action fallbacks.

## V4 Information State

Belief-v3 is retained but no longer sufficient by itself. Add a new observation contract:

- current public/belief board planes;
- the last 40 public moves, player-relative and spatially encoded;
- no-combat progress ratio, reset after every attack;
- recent two-square and local-region repetition counters;
- current player and normalized absolute move count;
- legal source mask and legal destination mask.

The last-move-only v3 representation cannot identify a long cycle. This is an observability defect,
not merely a reward defect. V4 checkpoints therefore use a new observation version and cannot load
v3 actor weights.

## Network

Use a spatial residual encoder with skip connections, not the flat 3600-action MLP:

```text
input -> residual U-Net/pyramid torso
      -> source-piece head (12x5)
      -> destination head conditioned on selected source (12x5)
      -> scalar value head
```

Factorizing source and destination reduces the action decision from one flat 3600-way softmax to
two masked spatial decisions. The first pilot uses 128 channels and four residual levels; scale to
256 channels only after the small model passes learning-dynamics tests.

## R-NaD Core

Maintain three policies:

- `pi`: current learner;
- `pi_target`: lagged estimator target;
- `pi_reg`: fixed regularization policy for the current outer iteration.

For history `h`, action `a`, acting player `actor(h)`, and player `i`, transform the zero-sum reward:

```text
r_reg_i = r_i
          + (1 - 2 * I[i == actor(h)])
            * eta * log(pi(a|o(h)) / pi_reg(a|o(h)))
```

This penalizes the acting player's deviation from the regularization policy and gives the opposite
term to the other player, preserving the two-player zero-sum structure. It is fundamentally
different from independently assigning both players a negative draw reward.

Each outer iteration performs:

1. Freeze `pi_reg` and collect synchronous self-play full episodes from the same joint policy.
2. Store observation, legal masks, action, acting player, behavior probability, and both rewards.
3. Compute full-episode two-player V-trace/Q estimates in reverse time order.
4. Regress the value head to the V-trace target.
5. Update policy logits with the all-action NeuRD/replicator loss, not PPO clipping.
6. Polyak-update `pi_target`.
7. After the inner dynamics reaches its fixed-step budget, smoothly move `pi_reg` to the fixed-point
   policy and begin the next outer iteration.

Correctness must be demonstrated before full Junqi training:

- matching pennies converges toward `[0.5, 0.5]` without cycling;
- Kuhn poker approaches the known equilibrium/exploitability range;
- transformed rewards remain numerically zero-sum at every turn;
- off-policy V-trace agrees with exact on-policy returns when behavior equals target.

## Deployment Policy

Do not deploy raw argmax. An imperfect-information equilibrium needs mixed actions, while raw
softmax accumulates low-probability blunders over hundreds of moves. Follow the DeepNash pattern:

1. Mask illegal actions.
2. Remove probabilities below a configured threshold and renormalize.
3. Discretize remaining mass to a fixed probability grid.
4. Apply a public-history repetition filter for pointless back-and-forth threats; use the unfiltered
   policy only if no alternative remains.
5. Apply an eagerness transform to the no-combat ratio near the draw limit.
6. Sample from the resulting deployment distribution with a recorded RNG seed.

G0 evaluates exactly this deployment policy. Deterministic argmax remains a diagnostic, not the
promotion mode.

## Original Implementation Order

P0-P3 below describe the clean R-NaD experiment that was implemented and then retired after its
suffix curriculum still drew 95/100 games. P4 now continues as search distillation and DAgger.

### P0: Governance (Complete)

- Initially no active neural model; a model became active only after passing G0.
- Fail-closed draw gate and retired-model registry.
- GUI initially defaulted to RecoveredSearch and now defaults to the qualified DAgger candidate.

### P1: V4 Environment And Deployment

- Add 40-move public history and no-combat/repetition features.
- Add factorized legal masks.
- Implement threshold, discretization, repetition filter, and seeded sampling.
- Verify player-relative symmetry and hidden-information invariance.

### P2: R-NaD Correctness Harness

- Implement reward transform, full-episode two-player V-trace, NeuRD loss, target policy, and
  regularization-policy update.
- Reproduce matching-pennies and Kuhn-poker convergence tests.
- Do not start full-board training until these tests pass.

### P3: Junqi Pilot (Complete, Failed G0)

- Small 128-channel spatial model, random initialization, synchronous self-play only.
- No RecoveredSearch labels, PPO loss, old-model KL, or opponent mixture.
- Evaluate G0 every outer R-NaD iteration; checkpoint all reference-policy updates.

### P4: Search Policy Iteration (Active)

- Query corrected joint-belief recovered search only on accepted consensus states.
- Aggregate teacher-selfplay and current-policy DAgger states, then retrain from scratch.
- Preserve the `<30%` three-seed mirror gate and compare every generation against the same teacher.

## Stop Rules

- No model is called best before G0-G4.
- No continuation from a failed draw-gate checkpoint.
- No larger reward penalties as a substitute for changing learning dynamics.
- No five- or ten-game promotion claims.
- No mixed teacher league in the first R-NaD implementation.
