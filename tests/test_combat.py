"""战斗结算单测：覆盖 resolve 的全部对阵情形。"""

from junqi.game.pieces import Combat, Piece, is_movable, resolve


def test_flag_captured_always_atk_wins():
    # 普通可动子攻击军旗直接夺旗（ATK_WINS）。炸弹见单独测试。
    for atk in (Piece.ENGINEER, Piece.PLATOON, Piece.COMMANDER):
        assert resolve(atk, Piece.FLAG) == Combat.ATK_WINS


def test_bomb_both_die():
    # 炸弹无论攻防都同归于尽；撞军旗也双亡，但 env 仍通过 flag_captured 判胜。
    assert resolve(Piece.BOMB, Piece.COMMANDER) == Combat.BOTH_DIE
    assert resolve(Piece.COMMANDER, Piece.BOMB) == Combat.BOTH_DIE
    assert resolve(Piece.BOMB, Piece.ENGINEER) == Combat.BOTH_DIE
    assert resolve(Piece.BOMB, Piece.FLAG) == Combat.BOTH_DIE


def test_engineer_clears_mine():
    assert resolve(Piece.ENGINEER, Piece.LANDMINE) == Combat.ATK_WINS


def test_nonengineer_loses_to_mine_and_mine_survives():
    for atk in (Piece.PLATOON, Piece.COMPANY, Piece.COMMANDER):
        assert resolve(atk, Piece.LANDMINE) == Combat.DEF_WINS


def test_legacy_mine_kills_both_flag_cannot_enable_invalid_rule():
    for atk in (Piece.PLATOON, Piece.COMMANDER):
        assert resolve(atk, Piece.LANDMINE, mine_kills_both=False) == Combat.DEF_WINS
        assert resolve(atk, Piece.LANDMINE, mine_kills_both=True) == Combat.DEF_WINS


def test_bomb_and_mine_both_die():
    assert resolve(Piece.BOMB, Piece.LANDMINE) == Combat.BOTH_DIE


def test_rank_comparison():
    assert resolve(Piece.COMMANDER, Piece.COMPANY) == Combat.ATK_WINS
    assert resolve(Piece.COMPANY, Piece.COMMANDER) == Combat.DEF_WINS
    assert resolve(Piece.PLATOON, Piece.ENGINEER) == Combat.ATK_WINS
    assert resolve(Piece.ENGINEER, Piece.COMMANDER) == Combat.DEF_WINS


def test_equal_rank_both_die():
    for p in (Piece.ENGINEER, Piece.PLATOON, Piece.COMPANY, Piece.COMMANDER):
        assert resolve(p, p) == Combat.BOTH_DIE


def test_is_movable():
    assert not is_movable(Piece.FLAG)
    assert not is_movable(Piece.LANDMINE)
    assert not is_movable(Piece.EMPTY)
    for p in (Piece.BOMB, Piece.ENGINEER, Piece.PLATOON, Piece.COMPANY, Piece.COMMANDER):
        assert is_movable(p)
