# Model Registry

Date: 2026-06-30

This file records the current promotion state so GUI defaults, training starts, and evaluation
commands do not drift apart.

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

Hard smoke against `oracle_search`:

```text
oracle_search_mean=0.200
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
