# Model Registry

Date: 2026-08-04

This file records the current promotion state so GUI defaults, training starts, and evaluation
commands do not drift apart.

The promotion contract is now fail-closed. A candidate must first pass deterministic/deployment
mirror self-play at `100 games x seeds 0,50,100`, with every seed and the 300-game aggregate below
`30%` draws. Unevaluated candidates and candidates at or above `30%` have no model value regardless
of heuristic, oracle, recovered-search, reward, or hard score. New promotions must also improve the
recovered benchmark and exceed the frozen incumbent in 300-game alternating cross-play with a
Wilson 95% score lower bound above 50%. Smaller runs are diagnostics only.

## Active Default

```text
status: ACTIVE_PROVISIONAL_MATCHUP_ALGORITHM
name: rnad_v4_residual_gate_v3_oof5
gate_checkpoint: runs/rnad_v4_residual_gate_v3_oof5_seed864/gate.pt
backbone_checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
config: configs/junqi_full_belief_v4_rnad.yaml
draw_gate: PASS, gate-vs-gate 0/300 draws at seeds 0/50/100, zero illegal fallbacks
strength: 118/300 wins (39.3%), 0 draws vs corrected recovered-belief depth1/samples3
comparison: standalone backbone 112/300 wins (37.3%) under identical seeds and rules
direct_crossplay: 148 gate / 152 backbone, 0 draws; Wilson 95% [43.72%, 54.96%]
override_rate: 7.23% / 7.02% / 6.66% at seeds 0/50/100
gui_default: Human vs OOF Residual Gate
```

This remains the GUI default for continuity, but its promotion is provisional. It freezes the standalone R-NaD backbone and uses a
game-level five-fold out-of-fold calibrated ensemble to override the backbone with the corrected
teacher action on about 7% of decisions. Its 118/300 versus 112/300 recovered point estimate and
zero-draw mirror pass are retained, but direct cross-play does not establish superiority. The
standalone checkpoint remains the backbone and pure-policy baseline.

## Retired By Draw Gate

These policies are failed models, not baselines or teachers:

```text
v57:    94% draws (100 games)
v78:    95% draws (100 games)
v79:    95% draws (100 games)
v80:    95% draws (100 games)
v82:    92% draws (100 games)
v84:    94% draws (100 games)
v85:   100% draws (100 games)
v86:    98% draws (100 games)
v87c6: 100% draws (100 games)
v87c12: 99% draws (100 games)
v89c7:  97% draws (100 games)
v89c8:  97% draws (100 games)
```

The frozen-actor v81/v83 artifacts inherit the failed v57 actor. V88 was stopped as unstable and
is also failed. V19 and other unevaluated historical models are unqualified legacy artifacts until
they pass the same 300-game gate; they are not active candidates.

## R-NaD V4 Research Artifacts

This section includes failed diagnostics, superseded candidates, and the current active candidate:

```text
rnad_v4_joint_pilot_u10:
  checkpoint: runs/rnad_v4_pilot32_nocombat100_u10_seed0/latest.pt
  status: failed-draw-gate-and-obsolete-format
  result: deployment mirror seed0 drew 95/100 games
  reason: incorrectly estimated one joint 3600-action Q instead of two sequential 60-action Qs

rnad_v4_stage2_tau1_u15:
  checkpoint: runs/rnad_v4_stage2_128_b16_lr7e6_tau1_clip200_u15_seed0/latest.pt
  status: failed-draw-gate
  result: deployment mirror seed0 drew 98/100 games with zero illegal fallbacks
  reason: numerically stable two-stage R-NaD, but no decisive-play capability yet

rnad_v4_stage2_tau05_runs:
  status: failed-learning-dynamics
  paths:
    - runs/rnad_v4_stage2_128_b8_lr5e6_tau05_u20_seed0
    - runs/rnad_v4_stage2_128_b16_lr7e6_tau05_u30_seed0
  reason: lagged target diverged from behavior; importance ratios and rare Q corrections caused
          destination-policy collapse and declining combat rate

rnad_v4_stage2_stratified64_u5:
  checkpoint: runs/rnad_v4_stage2_stratified64_b16_u10_seed0/update_0000005.pt
  status: failed-research-hypothesis
  result: raw collection pool drew 294/320 games (91.9%); learner-only balanced draw rate is invalid
          for promotion
  reason: outcome oversampling increased terminal supervision but did not change newly generated play

rnad_v4_stage2_suffix64_u5:
  checkpoint: runs/rnad_v4_stage2_suffix64_pool32_b16_u5_seed0/update_0000005.pt
  status: failed-draw-gate
  result: seed0 deployment mirror drew 95/100 games
  reason: terminal suffixes improved selected-batch credit density but did not propagate initiative

rnad_v4_search_distill_joint1415:
  checkpoint: runs/rnad_v4_search_distill_joint_1415_e15_seed602/best.pt
  status: superseded-qualified-candidate
  result: 0/300 mirror draws; 30/100 wins vs corrected recovered-belief teacher

rnad_v4_search_dagger_joint3759:
  checkpoint: runs/rnad_v4_search_dagger_joint3759_e12_seed622/best.pt
  status: active-draw-qualified-candidate
  result: corrected-rule recheck 0/300 mirror draws; 29/100 wins vs recovered-belief teacher
  data: 1415 strict teacher-selfplay labels + 2344 strict on-policy DAgger labels (retired rule)
  warning: regenerate all search labels under the standard mine-survival rule before more training

rnad_v4_minefix_policyonly7179:
  checkpoint: runs/rnad_v4_minefix_joint7179_policyonly_e10_seed720/best.pt
  status: rejected-ablation
  result: seed0 mirror 0/100 draws; 27/100 wins vs corrected teacher

rnad_v4_minefix_value01_7179:
  checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: active-backbone-and-standalone-baseline
  result: 0/300 mirror draws; 112/300 wins vs corrected teacher (seeds 0/50/100)
  data: 2579 corrected teacher-selfplay + 4600 corrected on-policy DAgger labels

rnad_v4_minefix_dagger2_variants:
  status: rejected-strength-regression
  results:
    - cumulative unbalanced: 28/100 wins vs corrected teacher
    - teacher repeated to 35%: 29/100 wins
    - teacher plus latest DAgger only: 22/100 wins
  reason: a second DAgger shard increased coverage but diluted or shifted the useful policy target

rnad_v4_minefix_post7179_ablations:
  status: rejected-no-strength-improvement
  results:
    - DAgger2 replay weight 0.25: 25/100 teacher wins
    - DAgger2 replay weight 0.50: 33/100 teacher wins
    - DAgger2 moderate disagreement p=[0.10,0.50]: 23/100 teacher wins
    - epoch3 gameplay selection: 98/300 teacher wins versus active 112/300
    - target temperature 0.50 / 0.25: 31/100 and 29/100 teacher wins
    - two-sided teacher shard: 94/300 teacher wins
    - deployment threshold 0.05: 92/300 teacher wins; threshold 0.01 seed0 30/100
  teacher_search_checks:
    - depth2 time80 / time200 versus depth1: 45/100 and 44/100 wins
    - top_k8 versus top_k4: 49 wins / 50 losses / 1 draw
    - samples5 versus samples3: 46 wins / 53 losses / 1 draw
  historical_decision: kept rnad_v4_minefix_value01_7179 active before residual gate v3 promotion

rnad_v4_minefix_anchored_ppo:
  status: rejected-no-strength-improvement
  checkpoints:
    - runs/rnad_v4_minefix_teacherppo_kl01_u2_seed800/update_0001.pt: 32/100 wins
    - runs/rnad_v4_minefix_teacherppo_kl01_u2_seed800/update_0002.pt: 31/100 wins
    - runs/rnad_v4_minefix_teacherppo_conservative128_seed801/update_0001.pt: 20/100 wins
  diagnostics:
    - smooth deployment active/candidate: 30/100 versus 28/100 wins
    - deployment-aware update changed action support on 20.1% of states and was rejected
  decision: terminal PPO did not improve either coarse or smooth policy semantics

rnad_v4_minefix_search_dpo:
  status: rejected-no-strength-improvement
  results:
    - old accepted states, aggressive KL 0.0417: 32/100 wins
    - old accepted states, conservative KL 0.00081: 30/100 wins
    - online DAgger2 states, conservative KL 0.00043: 29/100 wins
  decision: one-step recovered rankings do not predict enough sequence-level improvement

rnad_v4_policy_guided_recovered_search:
  status: rejected-as-stronger-teacher
  results:
    - hard policy candidate injection: 37/100 wins versus corrected teacher
    - soft policy move-order bonus: 45/100 wins versus corrected teacher
  decision: keep corrected recovered-belief search as the hard benchmark and learning object

rnad_v4_counterfactual_dpo:
  status: rejected-below-active-aggregate
  data:
    - 126 strict top_k4 paired long-horizon preferences from 1292 candidates
    - labels compare active and teacher root actions on common belief determinizations
  results:
    - epoch5: 36/36/35 = 107/300 teacher wins, 0 draws
    - epoch3: 36/33/35 = 104/300 teacher wins, 0 draws
    - then-active comparison: 34/41/37 = 112/300 teacher wins, 0 draws
  failed_ablations:
    - teacher-preferred-only: 34/100
    - late/full mixed: 29/100
    - horizontal mirror augmentation: 25/100
    - policy-head-only: 29/100
    - 15-sample confirmed rows at 4x weight: 33/100
  decision: do not promote; retain the counterfactual generator for label auditing and residual-gate data

rnad_v4_residual_gate_v1:
  checkpoint: runs/rnad_v4_residual_gate_126_confirm15w4_seed860/gate.pt
  status: rejected-below-active-aggregate
  result: 43/31/36 = 110/300 wins, 0 draws vs corrected teacher
  override_rates: 6.56% / 5.30% / 5.69%
  comparison: the then-active standalone policy remained stronger at 112/300

rnad_v4_residual_gate_v2_bootstrap:
  checkpoint: runs/rnad_v4_residual_gate_v2_bootstrap_seed863/gate.pt
  status: rejected-seed0-screen
  result: 35/100 wins, 0 draws at seed0; 3.65% override rate
  data: v1 data plus 13 confirmed labels generated on v1 gate-policy trajectories
  decision: active RL bootstrap works end-to-end, but small-split calibration is not yet robust

rnad_v4_residual_gate_v3_oof5:
  gate_checkpoint: runs/rnad_v4_residual_gate_v3_oof5_seed864/gate.pt
  backbone: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: active-provisional-matchup-algorithm
  strength: 45/35/38 = 118/300 wins, 0 draws vs corrected teacher
  mirror: 0/300 draws, zero illegal actions, seeds 0/50/100
  calibration: five-fold game-level OOF, 88/154 calibrated decisions, 78.8% weighted precision
  direct_crossplay: 148/300 vs backbone; Wilson 95% score interval 43.72%-54.96%
  deployment: OOF Residual Gate is the GUI default; fail closed to backbone policy

rnad_v4_gate_intervention_dpo_400:
  checkpoint: runs/rnad_v4_gate_distill_oof5_400_e3_seed871/epoch_0001.pt
  status: rejected-below-standalone-aggregate
  result: 40/31/37 = 108/300 wins, 0 draws vs corrected teacher
  data: 400 gate-policy games, 1813 overrides, 2553 sampled fallback states
  diagnostic: epoch1 was the only useful window; epoch2/3 scored 26/29 wins at seed0
  decision: relative preference margin improved without reproducing the gate policy

rnad_v4_gate_behavior_distill_400:
  checkpoint: runs/rnad_v4_gate_behavior_oof5_400_e3_seed875/epoch_0001.pt
  status: rejected-below-standalone-aggregate
  result: 40/28/31 = 99/300 wins, 0 draws vs corrected teacher
  data: 400 independent gate-policy games, sparse final policy targets, inverse-propensity weighting
  diagnostic: effective override fraction 6.39%; epoch2/3 scored 32/29 wins at seed0
  decision: exact gate-policy labels did not generalize from roughly 4500 recorded states

rnad_v4_gate_behavior_heads_400:
  checkpoint: runs/rnad_v4_gate_behavior_heads_oof5_400_lr3e6_e3_seed877/epoch_0001.pt
  status: rejected-seed0-screen
  result: best epoch scored 32/100 wins, 0 draws at seed0
  diagnostic: encoder/value frozen; validation KL 0.000059/0.000212/0.000419
  decision: torso drift is not the sole cause of failed gate distillation

rnad_v4_gate_behavior_distill_1600:
  checkpoint: runs/rnad_v4_gate_behavior_oof5_1600_b512_e3_seed879/epoch_0002.pt
  status: rejected-below-standalone-aggregate
  results:
    - epoch1: 39/28/27 = 94/300 wins, 0 draws
    - epoch2: 37/36/27 = 100/300 wins, 0 draws
    - epoch3: 36/100 wins, 0 draws at seed0
  data: 1600 gate-policy games, 17831 recorded states, 7290 overrides
  decision: quadrupling state coverage stabilized epochs but did not fix cross-seed regression

rnad_v4_gate_rollout_rnad:
  status: rejected-seed0-screen
  results:
    - one 32-game update at lr7e-6: 33/100 wins, 0 draws
    - one 32-game update at lr1e-6: 26/100 wins, 0 draws
    - four-replica 128-game averaged delta at lr1e-6: 24/100 wins, 0 draws
  diagnostics:
    - default update fixed-state mean KL 0.00578, p99 0.0211, top1 agreement 93.75%
    - all 128 replica games were decisive and seat wins were exactly 64/64
  decision: gate-mirror terminal R-NaD direction does not improve response to corrected teacher

rnad_v4_residual_policy_adapter_1600:
  checkpoint: runs/rnad_v4_policy_adapter_h64b2_1600_lr1e5_e3_seed891/epoch_0001.pt
  status: rejected-seed0-screen
  result: 32/100 wins, 0 draws at seed0
  architecture: frozen backbone plus zero-initialized nonlinear h64/b2 convolutional policy adapter
  diagnostic: epoch1 validation KL 0.000178; larger lr1e-4 reached unsafe KL 0.0082
  decision: isolated nonlinear capacity does not repair the static gate-behavior objective

rnad_v4_teacher_grpo_sync_g64r4:
  checkpoint: runs/rnad_v4_teacher_grpo_sync_g64r4_lr5e8_seed904/update_0001.pt
  status: rejected-below-standalone-aggregate
  result: 38/41/30 = 109/300 wins, 0 draws vs corrected teacher
  data: 64 common-layout groups, 4 replicas each, 44 mixed-outcome groups
  diagnostic: one synchronous optimizer step; behavior KL 0.00712; support change 0.73%
  decision: correct synchronous update produced a seed0 gain but regressed seed100

rnad_v4_teacher_grpo_sync_g128r4:
  checkpoint: runs/rnad_v4_teacher_grpo_sync_g128r4_lr4e8_seed906/update_0001.pt
  status: rejected-below-standalone-aggregate
  result: 35/40/29 = 104/300 wins, 0 draws vs corrected teacher
  data: 128 common-layout groups, 512 games, 17186 model decisions, 84 mixed groups
  diagnostic: behavior KL 0.00925; support change 0.73%; 5e-8 proposal rejected at KL 0.01113
  decision: doubling independent layouts reduced gradient variance but worsened external strength

rnad_v4_teacher_grpo_sync_g128r4_sgd:
  checkpoint: runs/rnad_v4_teacher_grpo_sync_g128r4_sgd1e5_seed910/update_0001.pt
  status: rejected-behaviorally-equivalent
  result: 35/100 wins, 0 draws at seed0
  diagnostic: SGD KL 0.00937; 99.06% exact deployment agreement and 99.89% top1 agreement with AdamW
  decision: optimizer geometry is not the grouped-objective bottleneck; duplicate 200 games skipped

rnad_v4_teacher_grpo_groupvalue_g128r4:
  checkpoint: runs/rnad_v4_teacher_grpo_groupvalue_g128r4_backtrack_seed911/update_0001.pt
  status: rejected-below-standalone-aggregate
  result: 35/40/29 = 104/300 wins, 0 draws vs corrected teacher
  diagnostic: five-fold group cross-fit value EV 0.0469; frozen-torso head prototype best EV 0.0552
  decision: current critic is too weak to turn terminal outcomes into tactical per-step credit

rnad_v4_residual_gate_v4_soft5:
  checkpoint: runs/rnad_v4_residual_gate_v4_soft_oof5_seed920/gate.pt
  status: rejected-seed0-screen
  result: 31/100 wins, 0 draws at seed0; 3.65% override rate
  data: original 154 rows plus 300 five-sample soft action-value labels
  decision: offline correlation 0.282 and calibrated precision 80.5% did not transfer to gameplay

rnad_v4_residual_gate_v5_soft15:
  checkpoint: runs/rnad_v4_residual_gate_v5_soft15_oof5_seed922/gate.pt
  status: rejected-seed0-screen
  result: 36/100 wins, 0 draws at seed0; 3.01% override rate
  data: original rows plus 120 fifteen-sample soft labels
  decision: higher label precision still retrained away useful gate coverage

rnad_v4_residual_gate_v6_strict12:
  checkpoint: runs/rnad_v4_residual_gate_v6_strict12_oof5_seed923/gate.pt
  status: rejected-seed0-screen
  result: 35/100 wins, 0 draws at seed0; 7.44% override rate
  data: original rows plus 12 new strict fifteen-sample labels at weight four
  decision: best offline metrics (correlation 0.319) did not predict external strength

rnad_v4_residual_gate_v7_deploymentq:
  checkpoint: runs/rnad_v4_residual_gate_v7_deploymentq_oof5_seed926/gate.pt
  status: rejected-seed0-screen
  result: 32/100 wins, 0 draws at seed0; 3.62% override rate
  data: 120 soft labels with frozen-model versus recovered-belief continuation
  decision: deployment-matched root-action Q did not produce a stronger gate
```

`rnad_v4_residual_gate_v3_oof5` is the GUI default. `rnad_v4_minefix_value01_7179` remains its
standalone backbone and pure-policy comparison. `rnad-v4-stage2` checkpoints are loadable by the
current network code; obsolete joint-action checkpoints are rejected fail-closed.

## Legacy V3 Artifacts

Keep these checkpoints only for historical reproduction. They are not promotion candidates:

```text
v19_bigmlp_v3:
  config: configs/junqi_full_belief_v3.yaml
  checkpoint: runs/retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200/best_checkpoint

v19_transformer_v3:
  config: configs/junqi_full_belief_v3.yaml
  checkpoint: runs/retrain_v19_belief_v3_transformer_self_seed201/best_checkpoint
```

Neither checkpoint has passed the draw gate.

## Do Not Promote

```text
v20_bigmlp_v3_response:
  checkpoint: runs/league_v20_belief_v3_bigmlp_response_seed220/best_checkpoint
  reason: primary 50-game combined mean dropped to 0.498 and cross-play did not add value.

v21_transformer_v3_oraclemix:
  checkpoint: runs/retrain_v21_belief_v3_transformer_oraclemix_seed230/best_checkpoint
  reason: best training eval only reached combined 0.450 and oracle 0.200.

v24_fakehuman_resnet_ppo:
  checkpoint: runs/retrain_v24_fakehuman_resnet_v3_ppo_seed334/best_checkpoint
  reason: fake-human ResNet pipeline works, but independent 50-game combined mean only reached 0.463.

v25_oraclesearch_d3_resnet_bc:
  checkpoint: runs/bc_v25_oraclesearch_d3k4_resnet_v3_seed343
  reason: 500 depth-3 search samples alone destabilized policy; partial oracle_search/oracle eval scored 0.

v27_mixed_oraclesearch_d3_resnet_ppo:
  checkpoint: runs/retrain_v27_mixed_oraclesearch_d3_resnet_ppo_seed345/best_checkpoint
  reason: short PPO from mixed deep-search BC regressed to combined 0.133 under oracle_search/oracle smoke.

v28_mixed_oraclesearch_d3_1300_resnet_bc:
  checkpoint: runs/bc_v28_mixed_oraclesearch_d3_1300_resnet_v3_seed352
  reason: more depth-3 search labels preserved oracle score but weakened oracle_search smoke; combined 0.217.

v29_weighted_oraclesearch_d3_resnet_bc:
  checkpoint: runs/bc_v29_mixed_oraclesearch_d3_weight035_resnet_v3_seed353
  reason: best oracle_search smoke in this batch, but combined only 0.233 and oracle score regressed.

v30_weight015_oraclesearch_d3_resnet_bc:
  checkpoint: runs/bc_v30_mixed_oraclesearch_d3_weight015_resnet_v3_seed354
  reason: search-label weight too low; oracle_search smoke 0.067 and combined 0.183.

v31_weight025_oraclesearch_d3_resnet_bc:
  checkpoint: runs/bc_v31_mixed_oraclesearch_d3_weight025_resnet_v3_seed355
  reason: balanced but still weak; oracle_search/oracle smoke combined 0.233.

v32_weight050_oraclesearch_d3_resnet_bc:
  checkpoint: runs/bc_v32_mixed_oraclesearch_d3_weight050_resnet_v3_seed356
  reason: 5-game smoke was optimistic; 10-game recheck combined fell to 0.200.

v33_oraclesearch_d3_top4rank_soft_resnet_bc:
  checkpoint: runs/bc_v33_oraclesearch_d3_top4rank_soft_resnet_v3_seed362
  reason: search-only soft top-k still pulled policy off distribution; combined 0.033.

v34_mixed_top4rank_soft_resnet_bc:
  checkpoint: runs/bc_v34_mixed_v19_oraclesearch_top4rank_soft_resnet_v3_seed363
  reason: best ResNet/search signal so far, but not promoted; search-standard 10-game combined 0.258 and old primary 20-game combined 0.517.

v35_mixed_top4rank_temp2_resnet_bc:
  checkpoint: runs/bc_v35_mixed_top4rank_temp2_resnet_v3_seed364
  reason: smoother rank target hurt oracle score; combined 0.133.

v36_mixed_top4rank_temp07_resnet_bc:
  checkpoint: runs/bc_v36_mixed_top4rank_temp07_resnet_v3_seed365
  reason: sharper rank target also regressed; combined 0.100.

v37_mixed_top4rank_weight015_resnet_bc:
  checkpoint: runs/bc_v37_mixed_top4rank_weight015_resnet_v3_seed366
  reason: lower search-label weight preserved oracle but weakened oracle_search; combined 0.267 in 5-game smoke.

v38_mixed_top4rank_2400_resnet_bc:
  checkpoint: runs/bc_v38_mixed_top4rank_2400_resnet_v3_seed371
  reason: expanding leaky depth-3 top-k rank data to 19.4% hurt both search anchors; 5-game oracle_search/oracle combined 0.100.

v39_auxrank_2400_w003_resnet_bc:
  checkpoint: runs/bc_v39_auxrank_2400_w003_resnet_v3_seed372
  reason: auxiliary search-rank loss improved over v38 but remained weak; 5-game oracle_search/oracle combined 0.167.

v40_auxrank_800_w003_resnet_bc:
  checkpoint: runs/bc_v40_auxrank_800_w003_resnet_v3_seed373
  reason: auxiliary loss with V34-sized search data did not beat weighted mixing; 5-game oracle_search/oracle combined 0.200.

v41_filteredtop8_464_w050_resnet_bc:
  checkpoint: runs/bc_v41_filteredtop8_464_w050_resnet_v3_seed374
  reason: v19-top8 filtered search labels restored oracle robustness but did not improve beyond v19/v34; 5-game oracle_search/oracle combined 0.217.

v42_beliefsearch_consensus122_resnet_bc:
  checkpoint: runs/bc_v42_beliefsearch_consensus122_resnet_v3_seed381
  reason: strict belief-consensus labels were non-leaky but too sparse; 10-game oracle_search/oracle combined 0.200.

v43_beliefsearch_consensus122x5_resnet_bc:
  checkpoint: runs/bc_v43_beliefsearch_consensus122x5_resnet_v3_seed382
  reason: repeating the same sparse belief-consensus labels overfit narrow motifs; 5-game oracle_search/oracle combined 0.167.

v44_beliefsearch_relaxed401_weighted_resnet_bc:
  checkpoint: runs/bc_v44_beliefsearch_relaxed401_weighted_resnet_v3_seed391
  reason: relaxed confidence-weighted belief labels reduced label quality; 5-game oracle_search/oracle combined 0.100.

v45_beliefsearch_relaxed_v19top8_100_resnet_bc:
  checkpoint: runs/bc_v45_beliefsearch_relaxed_v19top8_100_resnet_v3_seed392
  reason: v19-top8 intersection was higher precision but too sparse; 5-game oracle_search/oracle combined 0.167.

v46_beliefsearch_strict_diverse752_resnet_bc:
  checkpoint: runs/bc_v46_beliefsearch_strict_diverse752_resnet_v3_seed440
  reason: 100-game oracle_search/oracle combined 0.172, below v19 baseline 0.228.

v47_beliefsearch_strict_diverse752x2_resnet_bc:
  checkpoint: runs/bc_v47_beliefsearch_strict_diverse752x2_resnet_v3_seed441
  reason: repeating diverse accepted labels weakened oracle robustness; 5-game oracle_search/oracle combined 0.233.

v48_v19_continuation_oraclemix:
  checkpoint: runs/retrain_v48_v19_continuation_oraclemix_seed480/best_checkpoint
  reason: invalid continuation trial; omitted fcnet_activation=relu and loaded v19 weights into tanh model.

v49_v19_continuation_relu:
  checkpoint: runs/retrain_v49_v19_continuation_oraclemix_relu_seed490/best_checkpoint
  reason: valid continuation and useful league member, but not a clear default replacement; primary 100-game combined 0.535 vs v19 0.531, hard 100-game combined 0.227 vs v19 0.228.

v50_recoveredbelief_bc:
  checkpoint: runs/bc_v50_recoveredbelief135_bigmlp_v3_seed502
  reason: recovered-belief labels improved the new recovered_search hard anchor (0.212 vs v19 0.163) but regressed oracle_search/oracle 100-game combined (0.238 vs v19 0.261 under the same recovered-anchor protocol).

v51_recoveredsearch_mix_ppo:
  checkpoint: runs/retrain_v51_v19_recoveredsearch_mix_seed510
  reason: PPO continuation against oracle_mix 0.85 + recovered_search 0.15 did not improve either primary hard score or recovered hard score; 100-game combined 0.233, recovered_search hard 0.172.

v52_recoveredbelief_w025_bc:
  checkpoint: runs/bc_v52_recoveredbelief135_w025_bigmlp_v3_seed520
  reason: per-dataset weight 0.25 for recovered-belief labels reduced recovered-anchor gain and still regressed primary hard score; 100-game combined 0.223, recovered_search hard 0.185.

v53_recoveredsearch_direct_bc:
  checkpoint: runs/bc_v53_recoveredsearch_d1_1500_from_v50_seed531
  reason: direct recovered-search top-4 rank BC from v50 regressed recovered-main play; deterministic/explore recovered depth-1 100-game mean was 0.143.

v54_recoveredsearch_response:
  checkpoint: runs/retrain_v54_v50_vs_recoveredsearch_seed540
  status: legacy-unqualified
  reason: PPO response from v50 against recovered_search improved deterministic recovered score. Depth-1/time80 100-game mean 0.252 vs v50_det 0.215; stronger depth-2/time160 100-game mean 0.223 vs v50_det 0.148.

v55_recoveredsearch_selfplay_bc:
  checkpoint: runs/bc_v55_recoveredsearch_selfplay_1500_from_v50_seed551
  reason: recovered-search selfplay BC still regressed recovered-main play; depth-1/time80 100-game mean 0.137.

v56_recoveredsearch_lr3e6:
  checkpoint: runs/retrain_v56_v54_recoveredsearch_lr3e6_seed560
  reason: continuation from v54 at lr=3e-6/entropy=0.001 did not improve recovered-main score; depth-1/time80 deterministic mean 0.247 with seed0 instability.

v57_recoveredsearch_lr1e6_ent0:
  checkpoint: runs/retrain_v57_v54_recoveredsearch_lr1e6_ent0_seed570
  status: failed-draw-gate
  reason: deterministic mirror self-play drew 94/100 games. Historical recovered scores are retained only for reproduction and cannot override the draw failure.

v58_recoveredsearch_lr5e7_ent0:
  checkpoint: runs/retrain_v58_v57_recoveredsearch_lr5e7_ent0_seed580
  reason: continuation from v57 at lr=5e-7 regressed recovered-main score; depth-1/time80 deterministic mean 0.243.

v59_recoveredsearch_k6t120:
  checkpoint: runs/retrain_v59_v57_recoveredsearch_k6t120_seed590
  reason: stronger depth-1 training opponent top_k=6/time120 did not improve recovered-main score; depth-1/time80 deterministic mean 0.247.

v60_recoveredsearch_batch4096:
  checkpoint: runs/retrain_v60_v57_recoveredsearch_batch4096_seed600
  reason: larger PPO batch from v57 did not beat v57 and kept seed instability; depth-1/time80 deterministic mean 0.260.

v62_parallel_b4096e8:
  checkpoint: runs/retrain_v62_v57_parallel_b4096e8_seed625
  reason: throughput/GPU-utilization branch, not promoted; env_runners=8 batch4096 epochs8 improved measured GPU use, but recovered depth-1/time80 100-game mean was 0.250 (seed0=0.215, seed50=0.300, seed100=0.235), below v57.

v63_v57_recoveredsearch_d2:
  checkpoint: runs/retrain_v63_v57_recoveredsearch_d2_seed630/checkpoint_2
  reason: direct continuation from v57 against stronger recovered depth-2/top6/time160 regressed; unpromoted. Best interim checkpoint had depth-1/time80 chunked mean 0.253 and depth-2 seed0 0.245, below v57.

v64_v54_recoveredsearch_lr1e6_ent0_seed640:
  checkpoint: runs/retrain_v64_v54_recoveredsearch_lr1e6_ent0_seed640/checkpoint_5
  reason: alternate-seed replay of the v57 recipe produced promising chunked smoke, but unchunked promotion-grade depth-1/time80 mean was 0.258 (seed0=0.210, seed50=0.330, seed100=0.235), below v57.

v65_v64c5_recoveredsearch_d2_lr2e7:
  checkpoint: runs/retrain_v65_v64c5_recoveredsearch_d2_lr2e7_seed650/checkpoint_2
  reason: very-low-LR depth-2 repair from v64_c5 failed; unchunked depth-1/time80 mean was 0.232 and depth-2 seed0 was 0.215.

v66_v54_recoveredsearch_lr1e6_ent0_seed660:
  checkpoint: runs/retrain_v66_v54_recoveredsearch_lr1e6_ent0_seed660/checkpoint_1
  reason: independent-seed replay of the v57 recipe failed; best unchunked seed0 depth-1/time80 score was 0.225.

v67_v54_recoveredsearch_lr1e6_ent0_seed570_ckpts:
  checkpoint: runs/retrain_v67_v54_recoveredsearch_lr1e6_ent0_seed570_ckpts/checkpoint_4
  reason: same-seed replay of v57 with per-iteration checkpoints did not reproduce v57; best unchunked seed0 depth-1/time80 score was 0.230, showing material training nondeterminism.

v68_v57_league_recovered_v57_lr5e7:
  checkpoint: runs/retrain_v68_v57_league_recovered_v57_lr5e7_seed680/checkpoint_3
  reason: online league with 70% recovered_search and 30% frozen v57 did not preserve/improve recovered strength; best unchunked seed0 depth-1/time80 score was 0.235.

v69_v57_retention_recovered_aux:
  checkpoint: runs/bc_v69_v57_retention_recovered_aux_seed691/checkpoint_1
  reason: BC-style policy retention from v57 plus low-weight full recovered-search auxiliary labels failed; unchunked seed0 depth-1/time80 score was 0.215.

v70_v57_retention_recovered_v57top8:
  checkpoint: runs/bc_v70_v57_retention_recovered_v57top8_seed701/checkpoint_2
  reason: filtering recovered labels to v57 top-8 kept only 357/1500 rows, but BC retention still failed; best unchunked seed0 depth-1/time80 score was 0.230.

v71_v57_recoveredsearch_tiebreak_first:
  checkpoint: runs/retrain_v71_v57_recoveredsearch_tiebreak_first_lr5e7_seed710/checkpoint_2
  reason: deterministic-tie-break recovered training produced the only small positive shallow signal; depth-1/time80 unchunked mean 0.270 vs v57 0.267, but depth-2/time160 seed0 0.265 vs v57 0.315, so not promoted as hard default.

v72_v57_recovered_ppo_kl005:
  checkpoint: runs/retrain_v72_v57_recovered_ppo_kl005_seed721/checkpoint_4
  reason: first explicit PPO KL/distillation regularization run with teacher=v57 and KL coeff 0.05. It stabilized training but did not improve; unchunked depth-1/time80 mean was 0.267, effectively tied with v57.

v73_v57_recovered_ppo_kl002:
  checkpoint: runs/retrain_v73_v57_recovered_ppo_kl002_seed731/checkpoint_4
  reason: lower KL coeff 0.02 gave too much drift; best unchunked seed0 depth-1/time80 score was 0.230.

v74_v57_recovered_tiefirst_ppo_kl005:
  checkpoint: runs/retrain_v74_v57_recovered_tiefirst_ppo_kl005_seed741/checkpoint_2
  reason: deterministic tie-break opponent plus v57 KL did not reproduce v71's shallow signal; best unchunked seed0 depth-1/time80 score was 0.230.

v75_v54_recovered_ppo_kl_v57:
  checkpoint: runs/retrain_v75_v54_recovered_ppo_kl_v57_seed751/checkpoint_5
  reason: starting from v54 while using v57 as KL teacher failed to recover the v57 window; best unchunked seed0 depth-1/time80 score was 0.220.

v76_v57_recovered_ppo_kl010:
  checkpoint: runs/retrain_v76_v57_recovered_ppo_kl010_seed761/checkpoint_3
  reason: stronger KL coeff 0.10 did not improve; time-limited seed0 was unstable across repeated runs, and the later unchunked depth-1/time80 three-seed mean was 0.255.

v77_v57_recovered_notime_tiefirst_ppo_kl005:
  checkpoint: runs/retrain_v77_v57_recovered_notime_tiefirst_ppo_kl005_seed771/checkpoint_1
  reason: trained against deterministic no-time recovered depth1/top4/tie_break=first with KL 0.05. Stable seed0 benchmark scored 0.235 vs v57 0.230, too small to promote.

v78_v57_recovered_potential05_kl002:
  checkpoint: runs/retrain_v78_v57_recovered_potential05_kl002_seed781/checkpoint_4
  reason: first recovered-evaluator potential-shaping run. The deterministic no-time depth1/top4 score was seed0=0.245, seed50=0.290, seed100=0.265, mean=0.267 versus v57 mean=0.263. The one-point aggregate gain over 300 games is a tie, so v78 is not promoted.

v79_v57_recovered_potential05_kl0005:
  checkpoint: runs/retrain_v79_v57_recovered_potential05_kl0005_seed781/checkpoint_4
  reason: controlled v78 replay with teacher KL reduced from 0.02 to 0.005. Training trajectories were identical; direct comparison to v78_c4 over 6500 fixed states gave top1 agreement=1.0 and KL about 3e-10. Numerically distinct weights were behaviorally equivalent, so no duplicate game evaluation was run and the model is not promoted.

v80_v57_privilegedcritic_random:
  checkpoint: runs/retrain_v80_v57_privilegedcritic_kl002_seed801/checkpoint_6
  reason: first centralized-training privileged critic, initialized randomly at [512,256] and trained jointly at actor lr=1e-6. Value explained variance stayed near zero (-0.0014 to 0.0006), so the critic did not learn and the model was not game-evaluated.

v81_v57_privilegedcritic_value_transfer:
  checkpoint: runs/warmup_v81_v57_privilegedcritic_seed811/checkpoint_2
  reason: mapped the standard v57 value branch into a [1024,1024,512] privileged critic and froze the actor for critic-only warmup. EV peaked at 0.139, but the 7.2M critic failed to generalize after actor unfreezing in v82. Warmup artifact only, not a policy candidate.

v82_v81c2_privilegedppo_large:
  checkpoint: runs/retrain_v82_v81c2_privilegedppo_kl002_seed821/checkpoint_4
  reason: formal PPO from the large transferred critic. EV was negative in three of four fresh batches (-0.214, -0.234, -0.367, 0.080), showing batch overfit. Not game-evaluated and not promoted.

v83_v57_privilegedcritic_small_warmup:
  checkpoint: runs/warmup_v83_v57_privilegedcritic_small_seed831/checkpoint_3
  reason: actor-frozen warmup with a smaller [256,128] privileged critic. EV stayed positive across four batches (0.102, 0.075, 0.210, 0.107) and actor KL remained exactly zero. Used only to initialize v84.

v84_v83c3_privilegedppo_small:
  checkpoint: runs/retrain_v84_v83c3_privilegedppo_small_kl002_seed841/checkpoint_4
  reason: formal PPO with the stable small privileged critic. EV remained positive, but deterministic no-time recovered depth1/top4 seed0 scores regressed: c1=0.210, c3=0.200, c4=0.215 versus v57=0.230. Not promoted.

v85_scratch_antistall_recovered:
  checkpoint: runs/retrain_v85_scratch_antistall_recovered_seed851/checkpoint_16
  reason: random initialization with draw=-0.8, step=0.002, and repetition=0.005 against recovered depth1/top4. Training games ended after about 29 agent turns, so the policy rarely sampled stall penalties. Deterministic mirror self-play drew 100/100 games. Rejected.

v86_scratch_antistall_quiet_heuristic:
  checkpoint: runs/retrain_v86_scratch_antistall_quiet_heuristic_seed861/checkpoint_16
  reason: new random initialization with an added quiet-move penalty of 0.003 and a single heuristic curriculum opponent. Training return improved from -2.211 to -1.838, but deterministic mirror self-play still drew 98/100 games with 307.9 repeated steps per game. Rejected.

v87_v86fixed_antistall_quiet:
  checkpoint: runs/retrain_v87_v86fixed_antistall_quiet_seed871/checkpoint_12
  reason: stochastic PPO best response to one frozen v86 opponent. Training return improved to -1.422, but c6 and c12 deterministic mirror self-play drew 100/100 and 99/100 games. The response did not transfer to its own mirror. Rejected.

v88_v86fixed_deterministic_antistall:
  checkpoint: runs/retrain_v88_v86fixed_deterministic_antistall_seed881/checkpoint_2
  reason: deterministic-rollout diagnostic at lr=5e-5. KL reached 0.080 and entropy fell from 2.75 to 1.56 by iteration 3, so the run was stopped as unstable. Diagnostic only.

v89_v86fixed_deterministic_antistall_lr1e5:
  checkpoint: runs/retrain_v89_v86fixed_deterministic_antistall_lr1e5_seed891/checkpoint_8
  reason: stable deterministic-rollout retry at lr=1e-5. KL stayed below 0.0014, but c7 and c8 deterministic mirror self-play both drew 97/100 games with about 325 repeated steps. Still worse than v57's 94/100 mirror draws; not promoted.
```

## Offline Matchup Research

```text
rnad_v4_iql_awr_phase_t10:
  checkpoint: runs/rnad_v4_iql_awr_phase_t10_sync_trust5e3_seed941/candidate.pt
  status: rejected
  result: 31/100 wins, 0 draws vs corrected recovered teacher at seed0
  reason: OOF matchup IQL phase-only AWR passed deployment trust region but regressed from the
          34/100 frozen backbone; no seed50/100 evaluation was run

rnad_v4_iql_awr_mix30:
  status: rejected-before-gameplay
  data: runs/policy_dataset/rnad_v4_matchup_iql_mix30_g500_seed944
  reason: randomized recovered treatment improved OOF action-value calibration, but AdamW, SGD,
          and teacher-positive-only adapters could not both increase selected exact deployment
          probability and satisfy KL/support trust gates

rnad_v4_causal_gate_mix30_vote4:
  artifact: runs/rnad_v4_causal_gate_mix30_oof5_q20_seed950
  status: rejected
  result: 33/100 wins, 0 draws, 6.97% selection, 5.0% override at seed0

rnad_v4_causal_gate_mix30_vote3:
  artifact: runs/rnad_v4_causal_gate_mix30_oof5_q20_vote3_seed951
  status: rejected
  result: 29/100 wins, 0 draws, 15.8% selection, 10.9% override at seed0
  reason: significant one-step doubly robust treatment effect did not transfer to a repeated
          dynamic gate policy; do not tune more vote thresholds

rnad_v4_action_context_fqi_confirmed:
  artifact: runs/rnad_v4_action_context_fqi_n5_e24_t5_q20_vote3_confirmed_seed969
  status: rejected-below-backbone
  result: 34/33/30 = 97/300 wins, 0 draws vs corrected recovered teacher
  diagnostic: independent 1000-game holdout confirmed a static +0.127 treatment effect with
              game-cluster 95% CI [+0.020, +0.237]
  reason: a valid one-step treatment subgroup did not transfer to the repeated dynamic policy

rnad_v4_action_context_meta_ppo:
  artifact: runs/rnad_v4_action_context_meta_ppo_g256_u3_seed971
  status: rejected-seed0-screen
  result: 33/100 wins, 0 draws after three 256-game on-policy updates
  reason: treatment probability rose from 10.0% to 12.0%, but rollout win rate and independent
          strength did not improve; do not continue binary meta-controller PPO

rnad_v4_spatial_transformer_192_l4:
  checkpoint: runs/rnad_v4_minefix_transformer192_l4_joint7179_value01_e10_seed720/best.pt
  status: rejected-below-backbone
  result: 37/35/25 = 97/300 wins, 0 draws vs corrected recovered teacher
  parameters: 3,402,820
  diagnostic: validation policy loss improved to 2.040 versus 2.159 for the convolutional
              backbone, but gameplay regressed; epoch3 also scored only 30/100 at seed0
  reason: more global capacity improved imitation without improving sequence-level utility

rnad_v4_recovered_belief_expected_search:
  status: rejected-as-stronger-teacher
  result: 55/51/40 with 2 draws = 147/300 score vs corrected recovered teacher
  risk_lcb_seed0: 54 wins / 45 losses / 1 draw with one-standard-error penalty
  reason: evaluating all public legal root actions and averaging across determinizations improved
          seed0, but was not stronger over 300 games and cost about four times more inference

rnad_v4_vote_s9_soft_distill:
  checkpoint: runs/rnad_v4_minefix_vote_s9_joint23519_value01_e10_b384_seed720/epoch_0008.pt
  status: rejected-below-backbone
  result: 35/26/31 = 92/300 wins, 0 draws
  data: 20,940 unique current-policy states; 9 recovered determinizations per state; 93.7%
        non-unanimous labels; mean target support 3.37 actions
  reason: belief uncertainty is not a behavioral sampling target

rnad_v4_vote_s9_hard_distill:
  checkpoint: runs/rnad_v4_minefix_hardvote_s9_joint23519_value01_e10_b384_seed720/epoch_0005.pt
  status: rejected-below-backbone
  result: 37/34/22 = 93/300 wins, 0 draws
  data: identical vote shard converted to confidence-weighted plurality targets; effective new
        weight 5,323.4 rows
  reason: wider static label coverage improved seed0 but destroyed cross-seed robustness

rnad_v4_vote_s9_anchored_dpo:
  checkpoint: runs/rnad_v4_minefix_rankedvote_s9_dpo_lr3e8_e1_seed982/best.pt
  status: rejected-below-backbone-and-deployment-gate
  result: 36/23/22 = 81/300 wins, 0 draws
  deployment_audit: raw KL 0.000040, exact deployed KL 0.0815, support change 6.71%, top1 change 0.93%
  reason: the 16-bin deployment transform amplified a tiny raw-policy update; the DPO trainer now
          fails closed at deployed KL 0.005 and support change 0.5%

rnad_v4_joint7179_eagerness_aligned:
  checkpoint: runs/rnad_v4_minefix_joint7179_eagertrain2_value01_e10_seed720/epoch_0005.pt
  status: rejected-below-backbone
  result: 35/33/32 = 100/300 wins, 0 draws
  reason: matching the alpha=2 no-combat input transform between training and inference fixes a
          real contract mismatch but is not itself a strength improvement

rnad_v4_joint7179_argmax_diagnostic:
  status: diagnostic-only
  result: 42/38/33 = 113/300 wins, 0 draws
  note: gate v3 uses argmax only to define its override candidate; a fallback still samples the
        deployed distribution, so the registered 118 versus 112 comparison remains the relevant one

rnad_v4_public_belief_resolver_active_leaf:
  checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: rejected-as-stronger-teacher
  result: 143/153/4, score 145/300 = 48.33% vs corrected recovered teacher
  semantics: top-4 recovered belief candidates, three common root truths, four-ply acting-player
             re-determinization, batched convolutional value leaf

rnad_v4_public_belief_resolver_transformer_leaf:
  checkpoint: runs/rnad_v4_minefix_transformer192_l4_joint7179_value01_e10_seed720/best.pt
  status: rejected-seed0-screen
  result: 44/100 wins, 0 draws
  reason: stronger independent value EV did not transfer to within-root leaf ranking

rnad_v4_valueleaf_recovered_s3_g300_head:
  checkpoint: runs/rnad_v4_valueleaf_recovered_s3_g300_head_seed1210/best.pt
  status: rejected-seed0-screen
  result: 43/100 wins, 0 draws
  data: 300 recovered-belief mirror games, 19,125 states, game-balanced 240/60 split
  diagnostic: holdout MSE 1.0100 -> 0.9006 and EV 5.71% -> 9.93%

rnad_v4_sibling_valueleaf_h4_s3_k4:
  checkpoint: runs/rnad_v4_sibling_valueleaf_h4_s3_k4_g60_seed1310/best.pt
  status: rejected-seed0-screen
  result: 46/100 wins, 0 draws
  data: 221 common-truth sibling groups, 872 leaves, 1,035 decisive preference pairs
  diagnostic: held-out pair accuracy 51.52% -> 54.15%

rnad_v4_public_belief_recovered_heuristic_leaf:
  status: rejected-upper-bound-screen
  result: 49/100 wins, 0 draws
  semantics: three non-leaky actor-belief samples per leaf, recovered static evaluator, fixed
             normalization scale 3000
  reason: even the expert heuristic leaf did not exceed the active convolutional leaf's 52/100

rnad_v4_joint7179_budgeted_runtime:
  checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: provisional-tied-runtime-no-promotion
  result: 40/43/35 = 118/300 wins, 0 draws vs corrected recovered teacher
  direct_crossplay: 155/145 vs discrete runtime; Wilson 95% lower bound 46.03%
  semantics: exact 16-bin deployment support with raw probabilities renormalized inside support
  reason: recovered benchmark ties gate v3, but direct cross-play is not statistically stronger

rnad_v4_anchored_rankedvote_dpo:
  checkpoint: runs/rnad_v4_anchored_budgeted_rankedvote_s9_dpo_lr3e8_e1_seed982/best.pt
  support_checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: rejected-seed0-screen
  result: 35/100 wins, 0 draws
  deployment_audit: KL 3.83e-5, support change 0, validation eligible-row rate 56.28%

rnad_v4_anchored_iql_awr_mix30:
  checkpoint: runs/rnad_v4_iql_awr_mix30_anchored_budgeted_seed1370/candidate.pt
  support_checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: rejected-seed0-screen
  result: 30/100 wins, 0 draws
  deployment_audit: KL 0.000582, support change 0, selected-action probability gain 0.00572

rnad_v4_anchored_grpo_supportexact_u1:
  checkpoint: runs/rnad_v4_anchored_budgeted_grpo_supportexact_u2_g128x4_lr5e8_seed1390/update_0001.pt
  support_checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: rejected-seed0-screen
  result: 38/100 wins, 0 draws
  data: 512 on-policy games, 88/128 mixed-outcome groups, stored exact deployment support
  deployment_audit: behavior KL 3.33e-7, support change 0

rnad_v4_anchored_grpo_supportexact_u2:
  checkpoint: runs/rnad_v4_anchored_budgeted_grpo_supportexact_u2_g128x4_lr5e8_seed1390/update_0002.pt
  support_checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: rejected-seed0-screen
  result: 38/100 wins, 0 draws; behaviorally identical to update1 on the fixed screen
  deployment_audit: behavior KL 3.45e-7, support change 0

rnad_v4_anchored_grpo_supportexact_lr2e6:
  checkpoint: runs/rnad_v4_anchored_budgeted_grpo_supportexact_replay_g128x4_lr2e6_seed1400/update_0001.pt
  support_checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: rejected-seed0-screen
  result: 31/100 wins, 0 draws
  deployment_audit: behavior KL 4.89e-5, support change 0
  reason: a 40x larger exact-support step made behavior visible but worsened strength

rnad_v4_anchored_warmstart_u5:
  checkpoint: runs/rnad_v4_anchored_warmstart_u5_seed1420/latest.pt
  support_checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: rejected-seed0-screens
  results: update1..5 = 31/23/26/33/35 wins per 100, 0 draws, zero illegal actions
  diagnostic: exact anchored behavior/target/reference/V-trace/NeuRD contract

rnad_v4_anchored_largebatch128_u1:
  checkpoint: runs/rnad_v4_anchored_largebatch128_u1_seed1420/update_0000001.pt
  status: rejected-seed0-screen
  result: 36/100 wins, 0 draws
  diagnostic: 128 complete games; actor gradient norm 7.72, value gradient norm 15.74

rnad_v4_anchored_largebatch128_actoronly_u1:
  checkpoint: runs/rnad_v4_anchored_largebatch128_value0_u1_seed1420/update_0000001.pt
  status: rejected-seed0-screen
  result: 34/100 wins, 0 draws
  deployment_audit: KL 0.000505, support change 0

rnad_v4_anchored_expectedvalue_dense16_dpo:
  checkpoint: runs/rnad_v4_anchored_expectedvalue_dense16_g100_dpo_lr3e8_e1_seed1460/best.pt
  status: rejected-seed0-screen
  result: 33/100 wins, 0 draws
  data: 100 games, 6,747 common-determinization all-root-action states
  deployment_audit: KL 5.07e-5, support change 0, eligible validation rows 86.3%

rnad_v4_support_ranker_expectedvalue_dense16:
  checkpoint: runs/rnad_v4_support_ranker_expectedvalue_dense16_g100_seed1470/best.pt
  status: rejected-seed0-screen
  result: 27/100 wins, 0 draws, zero illegal actions
  validation: pair accuracy 66.37%; KL-calibrated residual scale 0.05615
  runtime: mean KL 0.000873, top1 change 2.69%

rnad_v4_support_ranker_standardvote_s9:
  checkpoint: runs/rnad_v4_support_ranker_standardvote_s9_g300_seed1480/best.pt
  status: rejected-seed0-screen
  result: 36/100 wins, 0 draws, zero illegal actions
  validation: pair accuracy 66.18%; KL-calibrated residual scale 0.07005
  runtime: mean KL 0.001000, top1 change 3.22%

public_belief_cfr_h2_s3_rootk4_actionk3_i64:
  checkpoint: null-online-search-agent
  status: retained-research-teacher-not-gui-default
  result: 51/57/53 wins, 138 losses, 1 draw; score 161.5/300 = 53.83%
  opponent: corrected recovered belief search depth1/top4/samples3
  diagnostics: zero illegal actions; mean root entropy 0.358; mean positive regret 0.00351
  confidence: decisive Wilson 95% interval [48.18%, 59.41%]
  reason: first information-set solver to pass the 300-game point-estimate gate, but too slow and
          not statistically separated from 50% for deployment promotion

public_belief_cfr_h3_s3_rootk4_actionk2_i64:
  checkpoint: null-online-search-agent
  status: rejected-cost-strength-screen
  result: 52/100 wins, 0 draws
  diagnostics: mean decision nodes 22.59 versus 9.59 for h2; 21-minute wall time with 16 workers
  reason: one extra seed0 win does not justify more than twice the online search cost

public_belief_cfr_h2_active_network_leaf:
  checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: rejected-seed0-screen
  result: 49/100 wins, 0 draws
  reason: learned global value boundary did not improve sibling information-set decisions

public_belief_cfr_h2_external_context_root_prior:
  checkpoint: runs/cfr_external_preupdate_root_policy_sign025_seed1850_e30_seed1860/best.pt
  status: rejected-gameplay
  offline_deployment_slice: seed1950 iteration1 KL 0.48724 baseline -> 0.64286 model
  result: seed200 baseline 51/49/0; prior 46/54/0; zero illegal actions
  reason: aggregate context learning did not transfer to an all-zero root regret table

cfr_external_root_iteration1_seed1850:
  checkpoint: runs/cfr_external_preupdate_root_iteration1_policy_sign025_seed1850_e30_seed1860/rejected.pt
  status: rejected-offline-no-gameplay-evaluation
  data: 50 games, 626 first-iteration root rows
  validation: calibrated blend 0; no-update and model KL both 0.39433
  reason: train pair/sign reached 95.94%/92.05% while game holdout stayed near chance

cfr_synchronous_root_iteration1_seed2050:
  checkpoint: runs/cfr_synchronous_root_first_h16b1_seed2050_e30_seed2060/rejected.pt
  status: rejected-offline-no-independent-or-gameplay-evaluation
  data: 200 games, 8,326 root rows; one exact synchronous update per public state
  validation: pair 51.49%; balanced sign 50.32%; update-KL gain 0.0062
  reason: complete branch traversal removed external-sampling noise, but one solve still used only
          three sampled hidden roots and did not provide a predictable conditional target

cfr_synchronous_root_repeatability_seed2450:
  checkpoint: null-diagnostic
  status: retained-research-evidence-not-a-model
  data: 30 public states, eight fixed-support independent solves per state
  result: 1/2/4-solve pair 61.61%/69.47%/70.44%; sign 59.63%/64.88%/69.92%
  result_update_kl_gain: 0.0652/0.1200/0.1787 after development-only blend calibration
  decision: generate four-solve consensus labels under synchronous_consensus_preupdate_v2

cfr_synchronous_consensus4_root_iteration1_seed2550:
  checkpoint: runs/cfr_synchronous_consensus4_root_first_h16b1_seed2550_e30_seed2560/rejected.pt
  status: rejected-development-no-independent-or-gameplay-evaluation
  protocol: runs/cfr_synchronous_consensus4_root_iteration1_protocol.md
  contract: four fixed-support independent solves, 12 sampled hidden roots per stored row
  development_data: 200 games, 8,396 rows, 33,533 labels, result 102/98/0
  independent_data: 100 games, 4,327 rows, 17,298 labels, result 54/46/0
  audit: both accepted; mean consensus standard error 0.01229/0.01223
  validation: pair 52.77%; balanced sign 50.00%; positive-sign accuracy 0%
  decision: blend 0 and update-KL equal to the no-update baseline; retire learned
            synchronous-regret heads and move to exact terminal self-play targets

terminal_selfplay_sibling_hbi01:
  checkpoint: runs/rnad_v4_terminal_selfplay_sibling_hbi01_seed2960/rejected.pt
  status: rejected-development-no-independent-or-gameplay-evaluation
  protocol: runs/terminal_selfplay_sibling_hbi01_protocol.md
  base: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  labels: exact terminal self-play outcomes on count-consistent belief samples
  prohibited_teachers: OracleSearch, recovered action/value labels, heuristic leaf values
  gate: game-disjoint development, independent game-bootstrap holdout, then 200-game online screen
  development_data: 198 retained games, 900 groups, root rate 90.00%, decisive rate 41.67%
  independent_data: 98 retained games, 473 groups, root rate 91.00%, decisive rate 43.32%
  validation: pair accuracy 47.14% -> 50.14%; pair loss 0.71223 -> 0.69419
  reason: relative gains passed, but the global-average-pooled frozen value head
          failed the absolute 55% pair-accuracy gate; seed3150 remains sealed

terminal_selfplay_spatial_leaf_hbi02:
  checkpoint: runs/rnad_v4_terminal_selfplay_spatial_hbi02_seed2960/rejected.pt
  status: rejected-development-no-independent-or-gameplay-evaluation
  protocol: runs/terminal_selfplay_spatial_leaf_hbi02_protocol.md
  base: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  data: reuse H-BI-01 development only; independent seed3150 remains sealed
  architecture: zero-initialized 127,521-parameter spatial residual value head
  hypothesis: preserving the full 12x5 geometry fixes H-BI-01 global-pooling bottleneck
  validation: pair accuracy 47.14% -> 50.71%; train reached 74.72%
  decision: reject the pooling-only explanation; aggregate terminal returns at
            the public root before learning an action-conditioned Q

public_belief_action_return_pilot_s4r4_seed3290:
  checkpoint: null-diagnostic
  status: rejected-target-variance-no-model-training
  data: 20 games, 39 public roots, 16 exact rollouts per action
  result: mean action-return SE 0.216; 0.25 split-half direction agreement 51.52%
  decision: do not scale single-policy Monte Carlo action labels; use direct
            terminal policy optimization and independent exploiters

frozen_policy_attacker_suite_hpop01:
  checkpoint: runs/rnad_v4_frozen_attacker_hpop01_seed3400/latest.pt
  status: rejected-optimizer-contract-no-exploitability-conclusion
  protocol: runs/frozen_policy_attacker_suite_hpop01_protocol.md
  target: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  contract: three independent 640-game exact-return PPO runs; no search teacher
  gate: each 200-game alternating cross-play, at least two reproducible exploits
  result: attacker A accepted 0/10 updates; behavior KL 0.32-0.58 and support
          change 27.9%-43.7% despite raw anchor KL only 0.0028-0.0135
  decision: do not run B/C; train in continuous policy space and retain budgeted
            cross-play as the deployment truth

continuous_frozen_attacker_suite_hpop02:
  checkpoint: runs/frozen_policy_attacker_suite_hpop02_report.json
  status: attacker-failed-inconclusive
  protocol: runs/continuous_frozen_attacker_suite_hpop02_protocol.md
  target: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  contract: continuous exact-return attackers versus budgeted frozen target
  gate: three independent 200-game screens; at least two reproducible exploits
  attacker_a: seed3430 accepted 10/10 updates; cross-play 94/106/0, rejected
  attacker_b: seed3530 accepted 10/10 updates; cross-play 108/92/0, rejected
  attacker_c: seed3630 accepted 10/10 updates; cross-play 88/112/0, rejected
  population: seed3530 receives point-estimate maximin weight 1.0, but all
              relevant 200-game confidence intervals cross 50%
  decision: run a fresh pre-registered confirmation of the selected population champion

population_champion_confirmation_hpop03:
  checkpoint: runs/rnad_v4_continuous_attacker_hpop02_seed3530/latest.pt
  status: rejected-fresh-confirmation
  protocol: runs/population_champion_confirmation_hpop03_protocol.md
  result: seeds4150/4200/4250 = 45.0%/52.0%/51.5%; aggregate 297/303/0
  interval: aggregate Wilson95 45.52%-53.49%
  decision: retire this local PPO response family; do not use seed3530 as a strong opponent

benchmark_independent_rnad_outer3_hnash01:
  checkpoint: runs/rnad_v4_benchmark_independent_outer3_seed4300/outer_0003.pt
  status: invalidated-train-eval-repetition-contract-retained-deployment-artifact
  protocol: runs/benchmark_independent_rnad_outer3_hnash01_protocol.md
  base: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  contract: 45 updates, three complete reference outer iterations, exact anchored deployment
  selection: prospective outer3; direct/population/attacker gates without search-teacher scores
  stability: 45/45 finite updates, train/collection draw 0%, maximum importance ratio 1.00594
  development: outer1/2/3 vs incumbent seed4400 = 49%/53%/44%, 100 games each
  confirmation: outer3 seeds4500/4550/4600 = 54.5%/47.0%/42.0%
  aggregate: 287/313/0, score 47.83%, Wilson95 43.86%-51.83%
  decision: deployment confirmation failed, and post-hoc audit found batched training used raw
            legal masks while evaluation used the repetition filter; no mechanism claim or promotion

benchmark_independent_outer_population_hnash02:
  checkpoint: runs/hnash02_empirical_outer_population.json
  status: completed-population-diversity-only-no-capability-promotion
  protocol: runs/benchmark_independent_outer_population_hnash02_protocol.md
  population: incumbent plus H-NASH-01 outer1/2/3, all six pairs x 200 games
  point_weights: incumbent 46.15%, outer1 0%, outer2 30.77%, outer3 23.08%
  bootstrap: 2000 pairwise multinomial samples, seed4780; all weight CI95 0%-100%
  point_mixture_worst_payoff: median -3.46pp, CI95 -8.69pp to -0.62pp
  decision: retain outer2/3 as research opponents only; empirical cycle is not robust improvement

corrected_repetition_rnad_hnash04:
  checkpoint: null-family
  status: completed-family-failed-0-of-3
  protocol: runs/corrected_repetition_rnad_hnash04_protocol.md
  checkpoints: seeds4330/4340/4350 outer3
  result: 312/288/0, 310/290/0, 319/281/0 versus incumbent; 600 games each
  intervals: Wilson95 lower bounds 48.00%, 47.67%, 49.17%
  decision: corrected matched-distribution single-track R-NaD is not a reproducible full-board gain

population_conditioned_rnad_hnash05:
  checkpoint: null-family
  status: completed-family-failed-0-of-3
  protocol: runs/population_conditioned_rnad_hnash05_protocol.md
  contract: candidate-only gradients, one frozen opponent/game, exact opponent behavior ratios
  result: population aggregate 49.11%, 47.72%, 49.44% over 1800 games/candidate
  decision: uniform population gradients produce matchup tradeoffs, not robust improvement

single_opponent_psro_response_hpsro01:
  checkpoint: null-family
  status: completed-family-failed-0-of-3
  protocol: runs/single_opponent_psro_response_hpsro01_protocol.md
  target: H-NASH-01 outer2 exact anchored deployment
  result: 51.83%, 51.17%, 51.00% over 600 target games/response; all Wilson lower bounds below 48%
  decision: retire candidate-only R-NaD as the full-board response oracle; no specialist enters PSRO

reduced_exact_rnad_halg01:
  checkpoint: diagnostic-only family under runs/rnad_reduced_exact_halg01_outer6_seed*
  status: accepted-algorithm-unit-test-not-full-board-model
  protocol: runs/reduced_exact_rnad_halg01_protocol.md
  exact_game: 16 chance outcomes, 378 nodes, 220 information sets; CFR+ exploitability 1.24e-5
  result: initial exploitability 0.068982/0.085776/0.031314 -> outer6 0.000265/5.91e-15/0.000270
  draws: exact outer6 12.52%/12.50%/12.51%; per-update maxima all below 30%
  decision: core R-NaD/reference transition passes 3/3 on controlled imperfect-information Junqi;
            full-board failures now point to coverage, sample complexity, support, and approximation

reduced_lateral_rnad_hladder01:
  checkpoint: diagnostic-only family under runs/rnad_reduced_lateral_hladder01_outer6_seed*
  status: completed-family-failed-0-of-3
  protocol: runs/reduced_lateral_rnad_hladder01_protocol.md
  exact_game: 1990 nodes, 720 information sets; only lateral quiet actions added to H-ALG-01
  result: outer6 exploitability 0.070037/0.079534/0.052245 after 38400 games per seed
  draws: 17.69%/11.31%/14.98%
  decision: first controlled complexity scaling failure; no checkpoint is a full-board candidate

reduced_lateral_budget_hladder02:
  checkpoint: runs/rnad_reduced_lateral_hladder01_outer6_seed6030/outer_0024.pt
  status: diagnostic-optimization-floor-not-promoted
  protocol: runs/reduced_lateral_budget_hladder02_protocol.md
  curve: 38400/76800/115200/153600 games -> 0.070037/0.061307/0.060507/0.058044 exploitability
  decision: fourfold data gives only 17.12% extra gain; do not add ordinary R-NaD budget

reduced_lateral_uniform_exploration_hladder03:
  checkpoint: runs/rnad_reduced_lateral_hladder03_eps010_seed6030/outer_0024.pt
  status: rejected-matched-ab
  protocol: runs/reduced_lateral_exploration_hladder03_protocol.md
  result: epsilon0.10 exploitability 0.078254 versus matched control 0.058044; draw 14.00%
  decision: retire uniform collection mixing; importance correction was stable but capability regressed

reduced_cfr_policy_fit_hrep01:
  checkpoint: diagnostic-only under runs/reduced_cfr_policy_fit_hrep01_seed*/policy.pt
  status: accepted-representation-audit-not-playing-model
  protocol: runs/reduced_cfr_policy_fit_hrep01_protocol.md
  result: 3/3 exact exploitability 3.81e-5/7.55e-5/5.85e-5; all exact draws about 24.99%
  alias_audit: 720/720 unique canonical observation+mask inputs, zero conflicting groups
  decision: 95K policy network capacity passes; current sampled R-NaD counterfactual optimization fails

reduced_neural_cfr_hcf01:
  checkpoint: diagnostic-only under runs/reduced_neural_cfr_hcf01_seed*/policy.pt
  status: completed-family-failed-2-of-3
  protocol: runs/reduced_full_tree_neural_cfr_hcf01_protocol.md
  result: deployed exploitability 0.007362/0.011159/0.008081; exact draw 23.71%/23.24%/23.58%
  decision: warm-start advantage regression is rejected because moving-target errors remain temporally correlated

reduced_neural_cfr_hcf02:
  checkpoint: diagnostic-only under runs/reduced_neural_cfr_hcf02_seed*/policy.pt
  status: accepted-algorithm-unit-test-not-full-board-model
  protocol: runs/reduced_full_tree_neural_cfr_hcf02_protocol.md
  result: memory exploitability 0.005689/0.008871/0.005763; deployed 0.005359/0.008768/0.005810
  draws: deployed exact 24.07%/23.63%/23.99%; all below 30%
  policy_fit: weighted KL 0.000184/0.000115/0.000195
  decision: from-scratch full-tree Neural CFR passes 3/3 without final CFR policy labels;
            next gate is unbiased external-sampling regret generation on the same exact game

reduced_external_sampling_hes01:
  checkpoint: none; estimator audit only
  status: completed-family-failed-2-of-3
  protocol: runs/reduced_external_sampling_hes01_protocol.md
  result: seed6170 had 479/480 player1 infosets covered at 10k; all 50k/error/z/profile gates passed
  decision: preserve the preregistered failure; the all-or-nothing intermediate coverage gate was replaced only in H-ES-02

reduced_external_sampling_hes02:
  checkpoint: none; estimator audit only
  status: accepted-estimator-unit-test-not-playing-model
  protocol: runs/reduced_external_sampling_hes02_protocol.md
  result: 3/3; mean final RMSE player0/player1 3.28e-4/8.99e-5; final coverage 100% for every seed
  decision: no detectable regret-estimator bias on the exact reduced action family; proceed to sampled Neural CFR

reduced_sampled_neural_cfr_hscf01:
  checkpoint: diagnostic-only under runs/reduced_sampled_neural_cfr_hscf01_seed*/policy.pt
  status: accepted-algorithm-unit-test-not-full-board-model
  protocol: runs/reduced_sampled_neural_cfr_hscf01_protocol.md
  result: memory exploitability 0.000000/0.000000/0.000504; deployed 0.000183/0.000108/0.000614
  draws: deployed exact 24.99%/24.99%/24.91%; all below 30%
  policy_fit: weighted KL 0.000250/0.000158/0.000133
  diagnostic_current: 0.055374/0.000000/0.031250; final current is not the Deep CFR deployment object
  decision: external-sampling Deep CFR passes 3/3 without final CFR labels; next work is full-board public-belief value/replay migration, not GUI promotion

full_board_outcome_baseline_hfob03:
  checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: accepted-algorithm-component-not-model-promotion
  protocol: runs/full_board_outcome_baseline_hfob03_protocol.md
  result: 20/20 roots; MSE 1.00000 -> 0.87512; paired ratio CI90 [0.79693, 0.95178]
  decision: retain only as a deployed-continuation outcome baseline; it is not an action-Q or CFR teacher

full_board_cfr_action_baseline_hcvb01:
  checkpoint: none
  status: rejected-baseline-mismatch
  protocol: runs/full_board_cfr_action_baseline_hcvb01_protocol.md
  result: recursive baseline/zero variance ratio 1.00286; CI90 upper 1.11613
  decision: deployed-policy outcome value does not match the changing CFR continuation

full_board_cfr_chance_stratification_hcvs01:
  checkpoint: none
  status: accepted-algorithm-component-not-model-promotion
  protocol: runs/full_board_cfr_chance_stratification_hcvs01_protocol.md
  result: stratified/sampled root-regret variance ratio 0.0008241; CI90 [0.0005145, 0.0017018]; 12/12 roots improved
  decision: enumerate and probability-weight already-built hidden-truth roots for full-board external CFR

chance_stratified_external_root_hcst01:
  checkpoint: runs/cfr_chance_stratified_root_first_h16b1_seed6610_e30_seed6620/rejected.pt
  status: rejected-offline-no-gameplay-evaluation
  protocol: runs/chance_stratified_external_root_hcst01_protocol.md
  result: validation pair 51.41%, balanced sign 50.00%, calibrated blend 0 on 441 game-disjoint states
  decision: lower estimator variance is necessary but a fixed iteration-1 root prior still memorizes sampled subgames

full_board_online_deep_cfr_hdcf01:
  checkpoint: runs/full_board_online_deep_cfr_hdcf01_seed6640/iteration_004/average_policy.pt
  status: accepted-algorithm-pilot-not-playing-model
  protocol: runs/full_board_online_deep_cfr_hdcf01_protocol.md
  result: 3860 advantage and 13912 strategy samples; final pair 86.54%/90.14%; strategy KL 0.01976
  decision: online player-specific replay closes the optimization loop; require untouched-state replication before >=100-game evaluation

full_board_online_deep_cfr_hdcf02:
  checkpoint: runs/full_board_online_deep_cfr_hdcf01_seed6640/iteration_004/average_policy.pt
  status: rejected-fresh-labels-no-gameplay-evaluation
  protocol: runs/full_board_online_deep_cfr_hdcf02_protocol.md
  result: fresh root pair 50.63%/51.94%; sign 50.21%/50.95%; model/zero MSE 1.341/1.489
  decision: preserve the online loop but reject iteration4; add game provenance and game-disjoint model selection before scaling

full_board_online_deep_cfr_hdcf03:
  checkpoint: runs/full_board_online_deep_cfr_hdcf03_seed6670/iteration_004/average_policy.pt
  status: rejected-game-disjoint-no-gameplay-evaluation
  protocol: runs/full_board_online_deep_cfr_hdcf03_protocol.md
  result: validation-root pair 46.49%/55.17%; sign 42.74%/49.09%; MSE ratio 1.709/1.130
  strategy: validation support mass 26.46%, full-legal KL 2.7565
  decision: provenance and early stopping expose immediate cross-game failure; audit support-conditioned strategy semantics next

full_board_deep_cfr_conditional_strategy_hdcf04:
  checkpoint: runs/full_board_deep_cfr_conditional_strategy_hdcf04_seed6680/rejected.pt
  status: rejected-representation-component
  protocol: runs/full_board_deep_cfr_conditional_strategy_hdcf04_protocol.md
  result: training conditional KL/top1 0.2881/69.00%; validation 0.8781/32.44%
  decision: support conditioning corrects one semantic mismatch but does not solve cross-game strategy generalization

particle_range_value_hrv00:
  checkpoint: none
  status: implemented-algorithm-unit-awaiting-terminal-particle-data
  protocol: runs/particle_range_value_hrv00_protocol.md
  contract: viewer-canonical truth particles; permutation-equivariant per-particle values; weighted range value
  decision: generate fresh reachable terminal particle data; existing public-only outcome files cannot be retrofitted

particle_range_value_hrv01:
  checkpoint: runs/particle_range_value_hrv01_seed6721/best.pt
  status: rejected-game-disjoint-representation-gate
  protocol: runs/particle_range_value_hrv01_protocol.md
  data: 103 roots from 59 games; 4 particles/root; 2 terminal continuations/particle
  audit: unique particles 100%; nonzero within-root targets 66.99%; mean within-root std 0.4364
  result: particle/scalar MSE ratio 1.1063 (95% game bootstrap 0.9712-1.3290); shuffled ratio 0.9914; range ratio 1.2209
  decision: hidden truth changes outcomes, but the random particle encoder did not learn the alignment; no independent holdout or gameplay evaluation

rnad_v5_schemafix_hv501:
  checkpoint: runs/rnad_v5_schemafix_hv501_seed6740/latest.pt
  initialization: runs/rnad_v5_schemafix_init_seed6730.pt
  status: rejected-anchored-crossplay
  protocol: runs/rnad_v5_schemafix_hv501_protocol.md
  schema: 89-channel belief v5 separates revealed COMMANDER from turn
  migration: split 88-channel legacy stem plus zero-initialized inserted-channel stem; exact max output difference 0.0
  result: primary anchored-vs-init 142/300; posthoc budgeted-vs-init 163/300, Wilson lower 48.68%; zero draws
  decision: retain the v5 schema and exact migration, reject the online R-NaD candidate

rnad_v5_reference_completion_hv502:
  checkpoint: runs/rnad_v5_reference_completion_hv502_seed6740/latest.pt
  status: rejected-anchored-crossplay
  protocol: runs/rnad_v5_reference_completion_hv502_protocol.md
  result: 142/300 versus migrated init, zero draws and illegal actions
  decision: completing alpha 0.125 through 1.0 did not reverse online drift

rnad_v5_revealed_commander_stem_hv503:
  checkpoint: runs/rnad_v5_revealed_commander_adapter_hv503_seed7220/rejected.pt
  status: rejected-game-disjoint-offline-gate
  protocol: runs/rnad_v5_revealed_commander_adapter_hv503_protocol.md
  result: policy loss gain 0.01457; top1 gain 1.29pp versus required 3pp
  decision: a 1,152-parameter inserted stem is too weak; no gameplay evaluation

rnad_v5_commander_feature_hv504:
  checkpoint: runs/rnad_v5_commander_feature_adapter_hv504_seed7240/rejected.pt
  status: rejected-independent-offline-gate
  protocol: runs/rnad_v5_commander_feature_adapter_hv504_protocol.md
  result: policy loss gain 0.04868; top1 gain 1.82pp; exact non-target invariance
  decision: signal generalizes in soft loss but not enough in top1; no gameplay evaluation

rnad_v5_commander_hard_kl_hv505:
  checkpoint: runs/rnad_v5_commander_hard_kl_adapter_hv505_seed7280/rejected.pt
  status: rejected-sealed-test
  protocol: runs/rnad_v5_commander_hard_kl_adapter_hv505_protocol.md
  result: sealed hard-NLL gain 0.03453; top1 gain -1.67pp; harms 9.69% versus repairs 8.02%
  decision: tuning gain did not transfer across games; retire small-data commander adapters

public_belief_action_return_hpbv01:
  checkpoint: none; target-reliability diagnostic
  status: rejected-target-signal-no-model-training
  protocol: runs/public_belief_action_return_hpbv01_protocol.md
  data: 15 roots, 4 actions/root, 256 terminal outcomes/action, zero draws
  result: mean paired bootstrap SE 0.0778; zero action pairs reached mean difference 0.25
  decision: retire ordinary terminal public-belief action-Q regression

reduced_outcome_sampling_hos01_to_hos03:
  checkpoint: none; estimator diagnostics
  status: strict-calibration-families-rejected
  protocols: runs/reduced_outcome_sampling_hos01_protocol.md; runs/reduced_outcome_sampling_hos02_protocol.md; runs/reduced_outcome_sampling_hos03_protocol.md
  mechanism: information-set baseline reduced matched RMSE to 25.1%-41.2% of zero baseline
  strict_results: H-OS-01 failed 2/3; H-OS-02 failed 1/3; H-OS-03 pooled P1 coverage 89.84375% below 90%
  decision: preserve all failures; use downstream variance, not per-action Wald extremes, for learned-baseline replication

reduced_learned_outcome_baseline_hlob01:
  checkpoint: diagnostic-only under runs/reduced_learned_outcome_baseline_hlob01_seed*
  status: failed-0-of-3-surrogate-gate
  protocol: runs/reduced_learned_outcome_baseline_hlob01_protocol.md
  result: fit RMSE gate failed 3/3, while matched downstream variance gates passed 3/3
  decision: scalar baseline MSE is not a valid primary control-variate endpoint

reduced_learned_outcome_baseline_hlob02:
  checkpoint: diagnostic-only under runs/reduced_learned_outcome_baseline_hlob02_seed*
  status: accepted-algorithm-unit-test-not-full-board-model
  protocol: runs/reduced_learned_outcome_baseline_hlob02_protocol.md
  result: 3/3; learned/zero RMSE 27.9%-37.9%, learned/exact RMSE 99.8%-104.8%
  tail: learned p99 importance weight 20.1%-33.1% of zero baseline; coverage 100%
  decision: integrate learned successor-state baselines with full-board outcome-sampled Deep CFR replay; no GUI promotion

rnad_v4_publicbelief_cfrsoft_cumulative11001:
  checkpoint: runs/rnad_v4_publicbelief_cfrsoft_cumulative11001_value01_e10_seed1500/best.pt
  status: rejected-seed0-screen
  result: 32/100 wins, 0 draws
  data: original 7,179 rows plus 3,822 exact CFR mixed-strategy rows
  deployment_audit: budgeted KL 4.83; support change 94.4%; top1 change 51.3%

rnad_v4_anchored_cfrsoft_g100_kl001:
  checkpoint: runs/rnad_v4_anchored_cfrsoft_g100_kl001_seed1510/best.pt
  support_checkpoint: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
  status: rejected-seed0-screen
  result: 28/100 wins, 0 draws
  deployment_audit: forward KL 0.00099995; support change 0; TV 0.0164
  reason: exact trust-region compliance did not make average CFR behavior transferable

rnad_v4_publicbelief_cfrsoft_only3822:
  checkpoint: runs/rnad_v4_publicbelief_cfrsoft_only3822_value01_e10_seed1520/best.pt
  status: rejected-offline-no-gameplay-evaluation
  validation: best epoch3 top1 17.96%; epoch10 train top1 87.33%
  reason: failed the game-level holdout gate before gameplay evaluation

rnad_v4_cfr_advantage_root_g200_seed1560:
  checkpoint: runs/rnad_v4_cfr_advantage_regret_g200_seed1560/best.pt
  status: rejected-seed0-screen
  validation: pair accuracy 53.48% -> 55.95%
  result: 52/46/2, score 53/100, zero illegal actions
  reason: only one seed0 win above the unlearned h2 CFR baseline

rnad_v4_cfr_regret_allinfo_g100_seed1590:
  checkpoint: runs/rnad_v4_cfr_regret_allinfo_g100_seed1590/best.pt
  status: rejected-seed0-screens
  data: 100 games, 31,237 information-set rows, 8.35x root amplification
  validation: pair accuracy 54.07% -> 58.58%; root -1.65 points, depth1 +5.22 points
  results: all layers 53/45/2; non-root only 53/47/0
  reason: aggregate offline gain did not reach the 55/100 gameplay expansion gate

rnad_v4_cfr_regret_widepool_root_g50_seed1620:
  checkpoint: runs/rnad_v4_cfr_regret_widepool_root_g50_seed1620/best.pt
  status: rejected-with-joint-deployment
  validation: root pair accuracy 59.16% -> 62.67%

rnad_v4_cfr_regret_widepool_opponent_g50_seed1630:
  checkpoint: runs/rnad_v4_cfr_regret_widepool_opponent_g50_seed1630/best.pt
  status: rejected-with-joint-and-residual-deployment
  data: 50 games, 33,879 root-K8/response-K6 information-set rows
  validation: opponent pair accuracy 57.17% -> 59.52%
  results: role-specific K4/K3 compression 49/51/0; response residual slot 48/52/0
  reason: supported pool ranking passed offline but reduced online h2 strength
```

## Experimental Architectures

```text
reduced_chance_stratified_neural_cfr_hscf03:
  checkpoint: runs/reduced_chance_stratified_neural_cfr_hscf03_dev_seed7840_restart2/latest_state.pt
  status: accepted-algorithm-unit-test-not-full-board-model
  protocol: runs/reduced_chance_stratified_neural_cfr_hscf03_protocol.md
  contract: seed 7840; deterministic CUDA; 100 iterations; 256 traversals/player/iteration; stratified 144-root chance sampling
  resume_audit: runs/reduced_sampled_neural_cfr_resume_equivalence_cuda_deterministic_seed7992.json; all tensors and metrics exact
  metric_audit: runs/reduced_chance_stratified_neural_cfr_hscf03_fallback_audit_seed7840.json; legacy uniform 0.019097, contract argmax 0.0
  development_result: memory 0.004038; deployed 0.008494; draw 22.19%; weighted KL 0.008518; 6/6 gates
  confirmation: runs/reduced_chance_stratified_neural_cfr_hscf03_confirmation_summary.json; seeds 7850/7860/7870 passed 3/3
  confirmation_result: memory 0.002811-0.004614; deployed 0.005407-0.008402; draw 22.08%-22.25%; direct memory 0.0-0.002779
  decision: accept reduced algorithm unit; next ladder variable is horizon; no GUI promotion

reduced_chance_horizon7_hscf04_to_hscf11:
  checkpoint: diagnostic-only under runs/reduced_chance_horizon7_*
  status: rejected-development-controls
  exact_control: 157750 nodes, 59268 infosets; CFR+ exploitability 0.000191; draw 9.72%
  hscf04: memory 0.009327 and direct 0.002182 passed; c32 deployed 0.016943 failed
  rejected_controls: more average-policy steps, c64/c128 width alone, CFR extension, pure-direct distillation
  key_result: fixed 1:1 direct/average target has tabular exploitability 0.003846 and no alias conflicts
  decision: preserve every failed gate; do not promote any H-SCF-04..11 checkpoint

reduced_chance_horizon7_conservative_polish_hscf12:
  checkpoint: diagnostic-only under runs/reduced_chance_horizon7_conservative_polish_hscf12_confirm_seed*/policy.pt
  status: accepted-fixed-target-deployment-component-not-full-generator
  protocol: runs/reduced_chance_horizon7_conservative_polish_hscf12_protocol.md
  confirmation: runs/reduced_chance_horizon7_conservative_polish_hscf12_confirmation_summary.json
  contract: c128; fresh 3000-step stage at 3e-4; paired 1500-step continuation at 1e-4
  result: seeds 7891/7901/7911 passed 3/3 and every seed passed all four gates
  deployed: exploitability 0.003865-0.004248; draw 9.70%-9.73%; KL 0.006525-0.006801
  target: immutable 1:1 direct/average blend, exploitability 0.003846
  limitation: all policy seeds share one H-SCF-04 sampled-CFR target memory
  decision: accept deployment component only; require three fresh target-generation chains before accepting horizon-7 algorithm; no GUI promotion

reduced_chance_horizon7_fresh_target_hscf13:
  checkpoint: diagnostic-only under runs/reduced_chance_horizon7_fresh_target_hscf13_*
  status: completed-family-failed-0-of-3
  protocol: runs/reduced_chance_horizon7_fresh_target_hscf13_protocol.md
  summary: runs/reduced_chance_horizon7_fresh_target_hscf13_summary.json
  failed_gate: delayed memory-average exploitability 0.010339/0.011681/0.013932 versus <=0.01
  direct: 0.002059/0.001507/0.001759, all pass
  conservative_target: 0.003756/0.005825/0.004247, all pass
  deployed: 0.004455/0.005968/0.003937, all pass
  policy_fit: KL 0.006132/0.006314/0.005916; delta <=0.000699; draw about 9.7%
  decision: preserve 0/3; fresh chains show direct/conservative/deployment reproducibility, but the old standalone-average gate is not reproducible

reduced_chance_horizon7_deployment_aligned_hscf14:
  checkpoint: diagnostic-only under runs/reduced_chance_horizon7_deployment_aligned_hscf14_*
  status: completed-family-failed-2-of-3
  protocol: runs/reduced_chance_horizon7_deployment_aligned_hscf14_protocol.md
  summary: runs/reduced_chance_horizon7_deployment_aligned_hscf14_summary.json
  failed_gate: seed 7970 direct exploitability 0.007128 versus <=0.005
  conservative_target: 0.004267/0.006078/0.004875, all pass
  deployed: 0.004403/0.006215/0.005594, all pass
  policy_fit: KL 0.006030/0.006586/0.006885; delta <=0.000718; draw about 9.7%
  decision: preserve 2/3 failure; do not promote; actual deployment passed 3/3 but the registered direct component gate did not

reduced_chance_horizon7_end_to_end_hscf15:
  checkpoint: diagnostic-only under runs/reduced_chance_horizon7_end_to_end_hscf15_*
  status: completed-family-failed-1-of-3
  protocol: runs/reduced_chance_horizon7_end_to_end_hscf15_protocol.md
  development_sweep: runs/reduced_chance_horizon7_blend_sweep_hscf15_dev.json; six-chain minimax direct fraction 0.70
  summary: runs/reduced_chance_horizon7_end_to_end_hscf15_summary.json
  contract: fresh 50-iteration generators; 0.30 average plus 0.70 direct; total wall time 4h31m
  failed_gate: conservative target 0.007435/0.008613/0.010378 versus <=0.0075; seeds 8020 and 8030 failed
  deployed: 0.007329/0.008606/0.009228, all below 0.01; KL/delta/draw all pass
  posthoc_diagnostic: runs/reduced_chance_horizon7_hscf15_fresh_blend_diagnostic.json; fresh minimax 0.55 with worst 0.010007; no fraction passed all target gates
  decision: preserve 1/3 failure; 50 iterations are insufficient for the strict exact-target gate; no GUI or full-board promotion

reduced_chance_horizon7_warm_start_hscf16_dev:
  checkpoint: diagnostic-only under runs/reduced_chance_horizon7_warm_start_hscf16_*_seed8050
  status: completed-development-pass-not-confirmed
  protocol: runs/reduced_chance_horizon7_warm_start_hscf16_dev_protocol.md
  summary: runs/reduced_chance_horizon7_warm_start_hscf16_dev_summary.json
  contract: paired seed8050; 50 iterations; 256 stratified traversals/player; 100 advantage steps; reset Adam; fixed 0.30 average plus 0.70 direct
  result: conservative cold 0.071376 versus warm 0.003914; 94.52% relative reduction; all five registered gates pass
  warm_components: average 0.002500; direct 0.005271; current 0.005044; conservative draw 9.66%; alias conflicts 0
  efficiency: effective runtime ratio 1.000024; warm final weighted MSE 0.006252/0.006494 versus cold 0.267808/0.323012
  limitation: one development seed; one-step policy head is intentionally untrained; no multi-seed, full-board, or GUI claim
  decision: retain warm-start implementation and authorize fresh-seed confirmation; do not promote any checkpoint

reduced_chance_horizon7_warm_start_hscf17:
  checkpoint: incomplete diagnostic-only iteration-20 states under runs/reduced_chance_horizon7_warm_start_hscf17_seed*
  status: stopped-compute-budget-no-strength-result
  protocol: runs/reduced_chance_horizon7_warm_start_hscf17_protocol.md
  stop_record: runs/reduced_chance_horizon7_warm_start_hscf17_compute_stop.json
  contract: three fresh warm seeds; 50 iterations; 256 stratified traversals/player; terminal-only exact report; fixed 0.30 average plus 0.70 direct
  observed: all three reached iteration 20 in 6069-6717 completed seconds; no stderr; 20-30 remained unfinished at about 181 wall minutes
  result: no terminal reports, no exact target audits, no family strength classification
  decision: do not resume or promote; reduce traversal budget in a preregistered development comparison

reduced_chance_horizon7_traversal_budget_hscf18_dev:
  checkpoint: diagnostic-only t144 terminal state and incomplete t192 iteration-10 state under runs/reduced_chance_horizon7_traversal_budget_hscf18_*
  status: stopped-paired-study-compute-budget-t144-diagnostic-passed
  protocol: runs/reduced_chance_horizon7_traversal_budget_hscf18_dev_protocol.md
  stop_record: runs/reduced_chance_horizon7_traversal_budget_hscf18_compute_stop.json
  contract: paired seed8090; warm start; 50 iterations; t144 versus t192 stratified traversals; fixed 0.30 average plus 0.70 direct
  observed: t144/t192 iteration-10 at 42.2/60.9 wall minutes; t192 projected beyond five hours before audits
  formal_result: compute-budget failure with no paired strength classification; decision preceded every terminal strength metric
  salvage: t144 average/direct/fixed-target exploitability 0.006219/0.001771/0.002990; target draw 9.76%; aliases zero; elapsed 9604.95s
  decision: frozen t144 diagnostic gates passed and activate H-SCF-19; this cannot pass H-SCF-18 or promote a checkpoint

reduced_chance_horizon7_warm_start_hscf19:
  checkpoint: diagnostic-only terminal states and target artifacts under runs/reduced_chance_horizon7_warm_start_hscf19_seed*
  status: accepted-horizon7-generator-algorithm-unit-no-deployment
  protocol: runs/reduced_chance_horizon7_warm_start_hscf19_protocol.md
  activation: H-SCF-18 t144 diagnostic target <=0.0075, average/target draw below 30%, and zero direct/target aliases
  contract: fresh seeds8100/8110/8120; 50 iterations; 144 stratified traversals/player; 100 warm advantage steps; fixed 0.30/0.70 target
  family_gate: 3/3 exact targets <=0.0075 with draw and alias gates; one-step policy head is diagnostic only
  runtime_gate: stop without strength classification above 3300s at iteration10, 6600s at iteration20, or 4.7h generation wall time
  summary: runs/reduced_chance_horizon7_warm_start_hscf19_summary.json
  result: target exploitability 0.005563/0.007498797/0.003577; target draw 9.60%-9.90%; aliases zero; 3/3 pass
  runtime: generators 8104.76-8132.51s; full generation/audit/summary wall about 2h25m
  limitation: seed8110 margin to the 0.0075 gate is only about 1.2e-6; one-step policy head is untrained and rejected as deployment evidence
  decision: accept horizon-7 warm sampled-CFR generator unit at 144 traversals; next test exact DCFR+/PDCFR+ convergence; no GUI promotion
```

```text
resnet_v3:
  status: implemented, smoke-tested, not trained as a candidate
  default_size: channels=224 blocks=10 head_dim=224
  parameters: about 10.10M
  smoke: runs/smoke_resnet_v3
  plan: docs/resnet_v3_plan.md
```

## Historical V2 Baselines

Keep these for historical comparison only. Do not mix v2 and v3 checkpoints in the same
cross-play evaluator because their observation contracts differ.

```text
v9_bigmlp:
  config: configs/junqi_full.yaml
  checkpoint: runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10

v15_bigmlp_old:
  config: configs/junqi_full.yaml
  checkpoint: runs/retrain_v15_bigmlp_partial_oraclemix_seed100/best_checkpoint
```

The latest comparable recheck favors the v3 default over `v15_bigmlp_old` on the 100-game
anchor protocol (`0.535` vs `0.457` combined mean).
