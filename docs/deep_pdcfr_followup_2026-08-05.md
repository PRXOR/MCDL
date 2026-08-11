# Deep PDCFR follow-up after the warm-start finding

Date: 2026-08-05

## Public evidence

The AAAI 2026 paper [Deep (Predictive) Discounted Counterfactual Regret
Minimization](https://arxiv.org/abs/2511.08174) and its
[public implementation](https://github.com/rpSebastian/DeepPDCFR) provide an
important independent comparison for H-SCF-16.

Classic Deep CFR refits advantage networks from scratch. The new
VR-DeepDCFR+ and VR-DeepPDCFR+ variants instead retain the cumulative
advantage network across iterations, bootstrap the new cumulative target from
the previous network, and apply discounting and nonnegative clipping. The
paper's published hyperparameter table explicitly sets cumulative-advantage
reinitialization to false. VR-DeepPDCFR+ additionally fits an instantaneous
advantage network to predict the next update. The reported experiments use
multiple exact imperfect-information benchmarks and a very large poker game.

This independently supports the mechanism observed in H-SCF-16: under a
finite inner-loop budget, repeatedly relearning the representation can be a
larger error source than tracking the moving regret target. It does not by
itself confirm the Junqi result or authorize changing an active protocol.

## Important differences

- The paper targets model-free outcome sampling and uses an auxiliary history
  value baseline to reduce variance. This project currently has a perfect
  reduced-game simulator and lower-variance external sampling.
- The published experiments use 10 million episodes, 10,000 traversals, and
  large replay buffers. Their raw budgets cannot be copied to this machine.
- The paper learns cumulative *advantages* under outcome-sampling reach. The
  current reduced implementation stores externally sampled counterfactual
  regret sufficient statistics. The update semantics must be derived and
  tested, not renamed.
- The current horizon-7 line has exact exploitability, W/L/D, perfect-recall,
  alias, and deterministic-resume audits that are stricter than head-to-head
  score alone.

## Proposed research order

H-SCF-18 and the conditionally registered H-SCF-19 remain unchanged. Only
after the 144-traversal warm family is classified should the following line
start:

1. Implement tabular DCFR+ and predictive DCFR+ controls on the existing exact
   horizon-7 tree. Verify update equations, clipping, discounting, average
   weighting, perfect recall, deterministic replay, and exploitability curves.
2. Compare 50-iteration tabular convergence against the existing CFR+ and
   linear-CFR controls. Reject variants that do not improve the same exact
   endpoint before adding a network.
3. Implement an external-sampling cumulative-advantage bootstrap while
   retaining stratified chance coverage. Omit the outcome-sampling value
   baseline in the first ablation because external sampling already expands
   traverser actions and has a perfect simulator.
4. Use the same c32 network, 144 traversals, seeds, draw ceiling, alias audit,
   and fixed target endpoint as the accepted warm baseline. Change one update
   rule at a time: DCFR+ first, predictive instantaneous advantage second.
5. Require three fresh seeds and exact target improvement, not merely lower
   MSE or faster runtime. Only a confirmed algorithmic gain can replace warm
   linear sampled CFR for the next horizon or full-board migration.

This is the leading post-confirmation capability direction because it attacks
counterfactual convergence per iteration. Network width, policy-only fitting,
search teachers, and another blend sweep remain lower priority.

## Activation

H-SCF-19 subsequently passed 3/3 at 144 traversals with exact target values
0.005563/0.007498797/0.003577 and draw below 10%. The first tabular DCFR+
control is therefore authorized. Its frozen primary comparison is 50-iteration
horizon-7 CFR+ exploitability 0.000758016; neural or sampled changes remain
blocked until an exact advanced-CFR update improves that endpoint.
