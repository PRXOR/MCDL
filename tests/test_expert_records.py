import json

import numpy as np

from junqi.game.board import Board
from junqi.game.config import game_config_from_dict
from junqi.game.encoding import obs_size
from junqi.game.pieces import Piece
from junqi.train.expert_records import import_expert_records, load_jsonl_records


def cfg_v3():
    return game_config_from_dict(
        {
            "board_type": "junqi",
            "height": 12,
            "width": 5,
            "setup_rows": 6,
            "max_moves": 40,
            "belief_version": 3,
            "pieces": {
                "FLAG": 1,
                "LANDMINE": 0,
                "BOMB": 0,
                "ENGINEER": 0,
                "PLATOON": 1,
                "COMPANY": 0,
                "BATTALION": 0,
                "REGIMENT": 0,
                "BRIGADE": 0,
                "DIVISION": 0,
                "CORPS": 0,
                "COMMANDER": 0,
            },
        }
    )


def empty_grids(cfg):
    owner = np.full((cfg.height, cfg.width), -1, dtype=int)
    piece = np.zeros((cfg.height, cfg.width), dtype=int)
    return owner, piece


def test_import_strict_record_produces_bc_npz_arrays():
    cfg = cfg_v3()
    owner, piece = empty_grids(cfg)
    owner[1, 0] = 0
    piece[1, 0] = int(Piece.PLATOON)
    owner[11, 1] = 1
    piece[11, 1] = int(Piece.FLAG)

    record = {
        "id": "tiny",
        "initial_owner": owner.tolist(),
        "initial_piece": piece.tolist(),
        "moves": [{"player": 0, "from": [1, 0], "to": [1, 1]}],
        "winner": None,
    }

    dataset = import_expert_records([record], cfg)
    assert dataset.obs.shape == (1, obs_size(cfg))
    assert dataset.action_mask.shape == (1, cfg.num_actions)
    assert dataset.action.shape == (1,)
    assert dataset.topk_actions.shape == (1, 1)
    assert dataset.topk_actions[0, 0] == dataset.action[0]
    assert dataset.action_mask[0, dataset.action[0]] == 1.0
    assert dataset.player.tolist() == [0]
    assert dataset.winner.tolist() == [-1]
    assert dataset.source_game_id.tolist() == ["tiny"]


def test_import_rejects_illegal_human_move():
    cfg = cfg_v3()
    owner, piece = empty_grids(cfg)
    owner[1, 0] = 0
    piece[1, 0] = int(Piece.PLATOON)
    record = {
        "id": "illegal",
        "initial_owner": owner.tolist(),
        "initial_piece": piece.tolist(),
        "moves": [{"player": 0, "from": [1, 0], "to": [3, 3]}],
    }

    try:
        import_expert_records([record], cfg)
    except ValueError as exc:
        assert "illegal action" in str(exc)
    else:
        raise AssertionError("expected illegal move to be rejected")


def test_jsonl_loader_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text('\n# comment\n{"id": "a", "moves": []}\n', encoding="utf-8")
    assert load_jsonl_records(path) == [{"id": "a", "moves": []}]
