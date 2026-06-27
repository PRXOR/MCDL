"""棋子定义与战斗结算。

这是整个游戏规则的核心，逻辑必须由单测全覆盖（见 tests/test_combat.py）。
设计上把"棋子种类、是否可动、军衔、特殊战斗规则"全部集中在此文件，
便于 v1 扩展（如真实军棋的更多兵种 / 地雷可复用等）。
"""

from __future__ import annotations

from enum import IntEnum


class Piece(IntEnum):
    """棋子种类。

    使用 IntEnum 便于直接作为数组/平面索引。EMPTY=0 保留给"空格"，
    其余棋子从 1 开始连续编号，方便 one-hot 编码。
    """

    EMPTY = 0
    FLAG = 1        # 军旗：不可动；被吃 -> 该方负
    LANDMINE = 2    # 地雷：不可动；仅工兵可拆
    BOMB = 3        # 炸弹：可动；接触任意子 -> 同归于尽
    ENGINEER = 4    # 工兵：可动；rank 最低，但唯一能拆地雷
    PLATOON = 5     # 排长：可动
    COMPANY = 6     # 连长：可动
    BATTALION = 7   # 营长：可动
    REGIMENT = 8    # 团长：可动
    BRIGADE = 9     # 旅长：可动
    DIVISION = 10   # 师长：可动
    CORPS = 11      # 军长：可动
    COMMANDER = 12  # 司令：可动；rank 最高


# 所有"真实棋子"（不含 EMPTY），固定顺序——用于编码平面的稳定索引。
ALL_PIECES: tuple[Piece, ...] = (
    Piece.FLAG,
    Piece.LANDMINE,
    Piece.BOMB,
    Piece.ENGINEER,
    Piece.PLATOON,
    Piece.COMPANY,
    Piece.BATTALION,
    Piece.REGIMENT,
    Piece.BRIGADE,
    Piece.DIVISION,
    Piece.CORPS,
    Piece.COMMANDER,
)

# 不可移动的棋子。
IMMOVABLE: frozenset[Piece] = frozenset({Piece.FLAG, Piece.LANDMINE})

# 军衔（数值越大越强）。仅用于"普通子 vs 普通子"的比较；
# FLAG/LANDMINE/BOMB 不参与 rank 比较（有专门规则），rank 记为 0。
RANK: dict[Piece, int] = {
    Piece.FLAG: 0,
    Piece.LANDMINE: 0,
    Piece.BOMB: 0,
    Piece.ENGINEER: 1,
    Piece.PLATOON: 2,
    Piece.COMPANY: 3,
    Piece.BATTALION: 4,
    Piece.REGIMENT: 5,
    Piece.BRIGADE: 6,
    Piece.DIVISION: 7,
    Piece.CORPS: 8,
    Piece.COMMANDER: 9,
}

# 简短显示符号（CLI / 调试用）。
SYMBOL: dict[Piece, str] = {
    Piece.EMPTY: ".",
    Piece.FLAG: "F",
    Piece.LANDMINE: "L",
    Piece.BOMB: "B",
    Piece.ENGINEER: "E",
    Piece.PLATOON: "P",
    Piece.COMPANY: "C",
    Piece.BATTALION: "N",  # Battalion/营长，避免与 BOMB 冲突
    Piece.REGIMENT: "R",
    Piece.BRIGADE: "G",
    Piece.DIVISION: "D",
    Piece.CORPS: "A",      # Army corps/军长
    Piece.COMMANDER: "S",   # S = 司令(Commander)，避免与 COMPANY 的 C 冲突
}

# 中文名（CLI 友好显示）。
CN_NAME: dict[Piece, str] = {
    Piece.EMPTY: "空",
    Piece.FLAG: "军旗",
    Piece.LANDMINE: "地雷",
    Piece.BOMB: "炸弹",
    Piece.ENGINEER: "工兵",
    Piece.PLATOON: "排长",
    Piece.COMPANY: "连长",
    Piece.BATTALION: "营长",
    Piece.REGIMENT: "团长",
    Piece.BRIGADE: "旅长",
    Piece.DIVISION: "师长",
    Piece.CORPS: "军长",
    Piece.COMMANDER: "司令",
}

# 材料价值（用于 reward shaping）。默认 minimal 已改为 rank-only，普通兵种价值
# 随 rank 单调递增；地雷/炸弹仅作为未来完整军棋扩展的兼容值保留。
MATERIAL_VALUE: dict[Piece, float] = {
    Piece.EMPTY: 0.0,
    Piece.FLAG: 0.0,        # 军旗的价值体现在终局奖励，不计入材料
    Piece.LANDMINE: 0.4,
    Piece.BOMB: 0.4,
    Piece.ENGINEER: 0.25,
    Piece.PLATOON: 0.5,
    Piece.COMPANY: 0.75,
    Piece.BATTALION: 0.9,
    Piece.REGIMENT: 1.05,
    Piece.BRIGADE: 1.2,
    Piece.DIVISION: 1.35,
    Piece.CORPS: 1.5,
    Piece.COMMANDER: 1.75,   # 司令最值钱
}


class Combat(IntEnum):
    """战斗结算结果（从攻击方视角）。"""

    ATK_WINS = 0    # 攻击方占领该格，防守方移除
    DEF_WINS = 1    # 防守方留守，攻击方移除
    BOTH_DIE = 2    # 同归于尽，双方移除


def is_movable(piece: Piece) -> bool:
    """该棋子是否可以移动（FLAG / LANDMINE 不可动）。"""
    return piece not in IMMOVABLE and piece != Piece.EMPTY


def resolve(attacker: Piece, defender: Piece, *, mine_kills_both: bool = True) -> Combat:
    """结算一次攻击：attacker 主动走入 defender 所在格。

    规则优先级（与计划一致）：
      1. defender == FLAG            -> 普通子 ATK_WINS；炸弹 BOTH_DIE（调用方仍据 flag_captured 判胜负）
      2. attacker 或 defender 是炸弹 -> BOTH_DIE
      3. defender == LANDMINE        -> 工兵则 ATK_WINS；否则按 mine_kills_both:
                                        True -> BOTH_DIE, False -> DEF_WINS
      4. 否则比 rank：高者胜，相等 -> BOTH_DIE

    参数:
        attacker: 主动方棋子（必为可动子；调用方保证）。
        defender: 被攻击格上的棋子（必为对方真实棋子，非 EMPTY）。
        mine_kills_both: 见 GameConfig.mine_kills_both。

    返回:
        Combat 枚举。
    """
    assert attacker != Piece.EMPTY and defender != Piece.EMPTY, "resolve 不应作用于空格"

    # 1. 夺旗
    if defender == Piece.FLAG:
        if attacker == Piece.BOMB:
            return Combat.BOTH_DIE
        return Combat.ATK_WINS

    # 2. 炸弹：任意一方是炸弹即双亡
    if attacker == Piece.BOMB or defender == Piece.BOMB:
        return Combat.BOTH_DIE

    # 3. 地雷
    if defender == Piece.LANDMINE:
        if attacker == Piece.ENGINEER:
            return Combat.ATK_WINS
        return Combat.BOTH_DIE if mine_kills_both else Combat.DEF_WINS

    # 4. 普通比军衔（此时双方都是 ENGINEER..COMMANDER）
    ra, rd = RANK[attacker], RANK[defender]
    if ra > rd:
        return Combat.ATK_WINS
    if ra < rd:
        return Combat.DEF_WINS
    return Combat.BOTH_DIE
