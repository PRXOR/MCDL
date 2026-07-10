# Expert Record Format

Date: 2026-06-30

Successful imperfect-information game systems usually separate three jobs:

1. strict rule replay,
2. supervised warm-start from expert trajectories,
3. RL fine-tuning and held-out evaluation.

This project now uses JSONL expert records as the bridge into the existing BC pipeline. Each
line is one game. The importer refuses records without an explicit initial position, because
using a random setup for a real human game would make the observations and labels inconsistent.

## Minimal JSONL Row

```json
{
  "id": "game_001",
  "initial_owner": [[... 12 rows x 5 cols ...]],
  "initial_piece": [[... 12 rows x 5 cols ...]],
  "current_player": 0,
  "moves": [
    {"player": 0, "from": [1, 0], "to": [1, 1]},
    {"player": 1, "from": [10, 4], "to": [10, 3]}
  ],
  "winner": null
}
```

`initial_owner` uses `-1` for empty cells and `0`/`1` for players. `initial_piece` may use either
piece integers or names such as `FLAG`, `LANDMINE`, `BOMB`, `ENGINEER`, `PLATOON`, `COMPANY`,
`BATTALION`, `REGIMENT`, `BRIGADE`, `DIVISION`, `CORPS`, `COMMANDER`, and `EMPTY`.

Moves may also specify a raw action:

```json
{"player": 0, "action": 365}
```

## Import

```powershell
python -u scripts\import_expert_records.py --config configs\junqi_full_belief_v3.yaml --records data\human_expert\records.jsonl --out runs\expert_records\human_expert_v3.npz
```

The resulting `.npz` is compatible with `scripts\train_oracle_bc.py`:

```powershell
python -u scripts\train_oracle_bc.py --config configs\junqi_full_belief_v3.yaml --dataset runs\expert_records\human_expert_v3.npz --hard-target --init-checkpoint runs\retrain_v19_belief_v3_bigmlp_partial_oraclemix_seed200\best_checkpoint --out-dir runs\bc_human_v3_bigmlp_seed300 --epochs 3 --batch-size 256 --learning-rate 0.00001 --fcnet-hiddens 1024 1024 512 --fcnet-activation relu
```

## Information Boundary

Labels from true human play are normally non-leaky because the player acted from their own
information state. If a source contains analysis-engine or full-information labels, mark the move
with `"leaky": true` and import with `--allow-leaky`; the existing BC script will then downweight
those samples through `--leaky-weight`.
