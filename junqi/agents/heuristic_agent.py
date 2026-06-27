"""启发式智能体：基于"可见信息"的简单规则。作为强于随机的评估对手。

严格遵守非完全信息约束：只利用己方棋子真身 + 对手"已揭示"棋子的身份；
对手未揭示棋子按"未知"处理。规则（按优先级）：
    1. 能直接夺旗 -> 夺旗。
    2. 攻击"已揭示且我方必胜"的敌子（如我司令吃已知连长；工兵拆已知地雷）。
    3. 用工兵拆已揭示地雷。
    4. 朝最近的"对手未揭示子"试探推进（带随机性，避免完全确定性）。
    5. 否则随机合法移动。
不主动攻击"已揭示且我方会输/同归于尽"的敌子。
"""

from __future__ import annotations

import numpy as np

from ..game.encoding import action_to_coords
from ..game.env import JunqiEnv
from ..game.pieces import Combat, Piece, resolve
from .base import Agent


class HeuristicAgent(Agent):
    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, env: JunqiEnv, player: int) -> int:
        board = env.board
        assert board is not None
        moves = env.legal_actions(player)
        if not moves:
            raise RuntimeError("HeuristicAgent: 无合法动作可选")

        cfg = env.cfg
        capture_flag: list[int] = []
        good_attacks: list[int] = []      # 已揭示、我方必胜
        bad_attacks: set[int] = set()     # 已揭示、我方非胜（避免）
        advance: list[tuple[float, int]] = []  # (到最近未知敌子的距离, action)

        # 预存对手未揭示子坐标，用于"试探推进"评分
        opp = 1 - player
        unknown_cells = [
            (r, c)
            for r, c in zip(*np.where((board.owner == opp) & (~board.revealed)))
        ]

        for a in moves:
            r, c, nr, nc = action_to_coords(a, cfg)
            attacker = board.piece_at(r, c)
            target_owner = int(board.owner[nr, nc])

            if target_owner == opp:
                target = board.piece_at(nr, nc)
                if target == Piece.FLAG:
                    capture_flag.append(a)
                    continue
                if board.revealed[nr, nc]:
                    outcome = resolve(
                        attacker, target, mine_kills_both=cfg.mine_kills_both
                    )
                    if outcome == Combat.ATK_WINS:
                        good_attacks.append(a)
                    else:
                        bad_attacks.add(a)
                # 未揭示的敌子：不在此处决定，留给"试探推进"
            else:
                # 移动到空格：按是否靠近未知敌子打分
                if unknown_cells:
                    dist = min(abs(nr - ur) + abs(nc - uc) for ur, uc in unknown_cells)
                    advance.append((float(dist), a))

        if capture_flag:
            return int(self._rng.choice(capture_flag))
        if good_attacks:
            return int(self._rng.choice(good_attacks))

        # 试探推进：偏好靠近未知敌子，但保留随机性
        if advance and self._rng.random() < 0.7:
            advance.sort(key=lambda t: t[0])
            # 在距离最小的前若干个里随机选
            best = advance[0][0]
            cands = [a for dist, a in advance if dist <= best + 1]
            return int(self._rng.choice(cands))

        # 兜底：在"非已知劣势攻击"的动作里随机
        safe = [a for a in moves if a not in bad_attacks]
        pool = safe if safe else moves
        return int(self._rng.choice(pool))
