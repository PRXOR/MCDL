import numpy as np

import scripts.gui_play as gui_play


class _Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


class _AgentManager:
    def __init__(self):
        self.seeds = []

    def close(self):
        pass

    def make_agent(self, _kind, _env, *, checkpoint, seed):
        del checkpoint
        self.seeds.append(seed)
        return gui_play.HumanAgent()


def _headless_gui(monkeypatch, seed):
    gui = gui_play.JunqiGUI.__new__(gui_play.JunqiGUI)
    gui.manager = _AgentManager()
    gui.config_path = _Value("unused.yaml")
    gui.p0_kind = _Value("Human")
    gui.p1_kind = _Value("Human")
    gui.p0_ckpt = _Value("")
    gui.p1_ckpt = _Value("")
    gui._game_seed_sequence = np.random.SeedSequence(seed)
    gui.game_seed = None
    gui._build_board = lambda: None
    gui.refresh = lambda: None
    gui.maybe_autoplay = lambda: None
    monkeypatch.setattr(
        gui_play,
        "load_config",
        lambda _path: {
            "game": {
                "height": 5,
                "width": 5,
                "setup_rows": 1,
                "pieces": {
                    "flag": 1,
                    "engineer": 1,
                    "platoon": 1,
                    "company": 1,
                    "commander": 1,
                },
            }
        },
    )
    return gui


def test_gui_new_game_uses_a_fresh_reproducible_seed_triplet(monkeypatch):
    gui = _headless_gui(monkeypatch, seed=1234)

    gui.new_game()
    first_seed = gui.game_seed
    first_owner = gui.env.board.owner.copy()
    first_pieces = gui.env.board.piece.copy()
    first_agent_seeds = tuple(gui.manager.seeds)

    gui.new_game()
    second_seed = gui.game_seed
    second_agent_seeds = tuple(gui.manager.seeds[2:])

    assert first_seed != second_seed
    assert first_agent_seeds != second_agent_seeds
    assert not (
        np.array_equal(first_owner, gui.env.board.owner)
        and np.array_equal(first_pieces, gui.env.board.piece)
    )

    replay = _headless_gui(monkeypatch, seed=1234)
    replay.new_game()
    assert replay.game_seed == first_seed
    assert tuple(replay.manager.seeds) == first_agent_seeds
    np.testing.assert_array_equal(replay.env.board.owner, first_owner)
    np.testing.assert_array_equal(replay.env.board.piece, first_pieces)
