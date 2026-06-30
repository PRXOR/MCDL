# Oracle Search And Legacy Project Notes

Date: 2026-06-30

## OracleSearchAgent

Implemented:

- `junqi/agents/oracle_search.py`
  - Full-information alpha-beta search.
  - Uses `OracleExpertAgent.score_actions()` for move ordering.
  - Uses a static full-info leaf evaluator with material, flag pressure, and mobility terms.
- `make_sb3_opponent("oracle_search")`
  - Added in `junqi/train/sb3_env.py`.
- Tests:
  - `tests/test_oracle_search.py`

Validation:

```powershell
python -m pytest -q
```

Result:

```text
106 passed
```

Smoke strength check:

```powershell
python - <<'PY'
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.agents.oracle_search import OracleSearchAgent
from junqi.game.config import GameConfig
from junqi.train.evaluate import evaluate
cfg=GameConfig(board_type='junqi', height=12, width=5, setup_rows=6, max_moves=300)
search=OracleSearchAgent(depth=2, top_k=8, seed=0)
expert=OracleExpertAgent(seed=1)
print(evaluate(search, expert, cfg, games=50, base_seed=700000))
PY
```

Result:

```text
games=50 win=35 loss=15 draw=0 win_rate=0.700 score=0.700
```

This is only a small smoke evaluation, but it suggests shallow search is already stronger than the existing greedy oracle.

## Legacy Projects Reviewed

Sources:

- https://gitee.com/sg-first/DL-Chess-AI
- https://gitee.com/sg-first/Chess-AI
- https://blog.csdn.net/weixin_42527665/article/details/154583949

Notes:

- `Chess-AI` is GPL-licensed. Do not copy code from it into this project. Use only high-level ideas.
- `DL-Chess-AI` appears to be an academic/project implementation around military-chess search plus neural value estimation.

Useful ideas:

1. Belief table as a first-class state.
   - The old projects track each unknown enemy piece with a probability vector.
   - Combat outcomes update probabilities by constraints: less-than, greater-than, equal, engineer/mine/bomb special cases, and flag inference.
   - Current `belief v2` is much lighter. A future `belief v3` should move closer to count-constrained piece probability vectors.

2. Hand-built tactical features still matter.
   - Material.
   - Position type: railway, camp, base camp.
   - Neighbor support/threat.
   - Backline flag defense.
   - Enemy flag pressure.
   - Mountain/frontline crossing value.
   These are useful for a stronger search evaluator and as auxiliary features for a value network.

3. Search plus learned value is a practical middle path.
   - The old DL project uses board/probability inputs plus handcrafted features to predict win probability.
   - This fits the next local direction: train an `ExpertValueNet` from self-play/league games and use it as the leaf evaluator for `OracleSearchAgent` or a non-leaky belief search.

4. Incremental training against historical opponents is aligned with our league direction.
   - The old project describes saving games, labeling positions by game outcome, retraining, then adding stronger historical/opponent programs.
   - This supports the current population/league pipeline.

5. Dynamic search depth by uncertainty is worth revisiting.
   - The C++ project had a concept of certainty from enemy-piece probability distribution.
   - High certainty can justify deeper tactical search; low certainty should rely more on robust policy/value priors.

Recommended next work:

1. Evaluate `OracleSearchAgent(depth=2, top_k=8)` as a hard benchmark opponent:

```powershell
python -u scripts/eval_rllib_league.py --config configs/junqi_full.yaml --action-mask --explore --games 100 --seeds 0 50 100 --anchors heuristic oracle --hard-anchors oracle_search --names v9_bigmlp --checkpoints runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 --out runs/eval_league/v9_vs_oracle_search_probe.jsonl
```

The league evaluator now keeps `--anchors` as the primary score set and reports `--hard-anchors`
separately as `hard_score`, so `oracle_search` does not distort historical `combined_score`
comparisons.

2. Add an `eval_agent_vs_opponents.py` style utility that can evaluate RLlib checkpoints against arbitrary scripted opponents, including `oracle_search`.

3. Use `belief_version: 3` for the next training branch after a short smoke run.

4. Build a teacher-pool/value dataset from `v9_bigmlp`, `transformer_self`, `league_v16_bigmlp`, and `OracleSearchAgent` games.
