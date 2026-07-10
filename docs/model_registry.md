# Model Registry

Date: 2026-06-30

This file records the current promotion state so GUI defaults, training starts, and evaluation
commands do not drift apart.

Promotion decisions require at least 100 games per seed under the same anchor protocol. Smaller
5-game or 10-game results in this registry are smoke-test history only; they can block obvious
failures from consuming more compute, but they are not final strength estimates.

## Active Default

Use this model for normal GUI play/watch and as the current main v3 baseline:

```text
name: v19_bigmlp_v3
config: configs/junqi_full_belief_v3.yaml
checkpoint: runs/retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200/best_checkpoint
mode: RLlib Masked Explore
```

Primary 100-game evaluation:

```text
heuristic_mean=0.733
oracle_mean=0.337
combined_mean=0.535
combined_std=0.025
```

Hard 100-game evaluation against `oracle_search + oracle`:

```text
oracle_search_mean=0.172
oracle_mean=0.283
combined_mean=0.228
combined_std=0.034
```

## V3 Population

Keep these checkpoints available for v3-only cross-play and future response/distillation work:

```text
v19_bigmlp_v3:
  config: configs/junqi_full_belief_v3.yaml
  checkpoint: runs/retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200/best_checkpoint

v19_transformer_v3:
  config: configs/junqi_full_belief_v3.yaml
  checkpoint: runs/retrain_v19_belief_v3_transformer_self_seed201/best_checkpoint
```

The Transformer v3 checkpoint is not the default because its primary 100-game combined mean is
lower (`0.498`), but it is useful as a peer because v3 cross-play showed a strong cross mean
(`0.572` in the 30-game x 3-seed run).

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
  status: current recovered-main best
  reason: PPO response from v50 against recovered_search improved deterministic recovered score. Depth-1/time80 100-game mean 0.252 vs v50_det 0.215; stronger depth-2/time160 100-game mean 0.223 vs v50_det 0.148.

v55_recoveredsearch_selfplay_bc:
  checkpoint: runs/bc_v55_recoveredsearch_selfplay_1500_from_v50_seed551
  reason: recovered-search selfplay BC still regressed recovered-main play; depth-1/time80 100-game mean 0.137.

v56_recoveredsearch_lr3e6:
  checkpoint: runs/retrain_v56_v54_recoveredsearch_lr3e6_seed560
  reason: continuation from v54 at lr=3e-6/entropy=0.001 did not improve recovered-main score; depth-1/time80 deterministic mean 0.247 with seed0 instability.

v57_recoveredsearch_lr1e6_ent0:
  checkpoint: runs/retrain_v57_v54_recoveredsearch_lr1e6_ent0_seed570
  status: current recovered-main best
  reason: zero-entropy low-LR response from v54 improved recovered-main gates; depth-1/time80 mean 0.267 and depth-2/time160 mean 0.330 over 100-game seeds 0/50/100.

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

## Experimental Architectures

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
