"""JunqiEnv：双人回合制非完全信息环境。

接口风格参考 PettingZoo AEC（一次一个 agent 行动），但保持精简、零外部依赖：
    obs, info = env.reset(seed)
    obs, reward, done, info = env.step(action)

约定:
    - env.current_player ∈ {0,1} 指示当前该谁行动。
    - observe(player) 返回该玩家视角的展平观测；observe() 默认返回 current_player 的。
    - legal_actions() / legal_mask() 针对 current_player。
    - step(action) 执行 current_player 的动作，切换到对手；done 时返回终局奖励。
    - 终局奖励以"刚行动方"视角给出（+1 胜 / -1 负 / 0 和）；调用方按需取对手相反值。
"""

from __future__ import annotations

import copy

import numpy as np

from . import encoding
from .board import Board, MoveResult
from .config import GameConfig
from .pieces import MATERIAL_VALUE, Combat, Piece


def shaping_delta(
    result: MoveResult, cfg: GameConfig
) -> tuple[float, float]:
    """根据一次走子结果，计算【对玩家0 / 对玩家1】的材料 shaping 增量。

    约定（零和、对称）：吃掉对方一子 -> 自己 +value、对方 -value；
    被吃同理。同归于尽时双方各损失自己那枚子的价值。军旗不计材料
    （夺旗由终局 ±1 处理）。返回值已乘 shaping_scale。

    不含每步惩罚（step_penalty 由 env.step 单独施加给行动方）。
    """
    if not cfg.shaping or result.combat is None:
        return 0.0, 0.0

    mover = result.moving_player
    opp = 1 - mover
    atk_val = MATERIAL_VALUE.get(result.attacker_piece, 0.0)
    # 防守方可能是军旗（不计材料）或空（不会走到这，combat 非 None 即有交战）
    def_val = 0.0 if result.defender_piece == Piece.FLAG else MATERIAL_VALUE.get(
        result.defender_piece, 0.0
    )

    delta = {0: 0.0, 1: 0.0}
    if result.combat == Combat.ATK_WINS:
        # 攻击方吃掉防守方：mover +def_val，opp -def_val
        delta[mover] += def_val
        delta[opp] -= def_val
    elif result.combat == Combat.DEF_WINS:
        # 攻击方阵亡：mover -atk_val，opp +atk_val
        delta[mover] -= atk_val
        delta[opp] += atk_val
    else:  # BOTH_DIE：各损失自己那枚
        delta[mover] -= atk_val
        delta[opp] -= def_val

    s = cfg.shaping_scale
    return delta[0] * s, delta[1] * s


class JunqiEnv:
    """极简军棋环境。"""

    def __init__(self, cfg: GameConfig | None = None) -> None:
        self.cfg = cfg or GameConfig()
        self.board: Board | None = None
        self.current_player: int = 0
        self.move_count: int = 0
        self.done: bool = False
        self.winner: int | None = None     # 0/1 胜者；None 表示未结束或平局
        self._rng = np.random.default_rng()
        self.last_move: MoveResult | None = None
        self._last_shaping: tuple[float, float] = (0.0, 0.0)
        self._position_visits: dict[bytes, int] = {}
        self._last_repetition_count: int = 0
        self._public_move_history: list[encoding.PublicMove] = []
        self._no_combat_count: int = 0

    # ---------------------------------------------------------------- 生命周期

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.board = Board.random_setup(self.cfg, self._rng)
        self.current_player = 0
        self.move_count = 0
        self.done = False
        self.winner = None
        self.last_move = None
        self._last_shaping = (0.0, 0.0)
        self._position_visits = {self._position_key(): 1}
        self._last_repetition_count = 0
        self._public_move_history = []
        self._no_combat_count = 0
        return self.observe(), self._info()

    def clone(self) -> "JunqiEnv":
        """Return an exact independent copy suitable for search or curriculum starts."""
        cloned = JunqiEnv(self.cfg)
        cloned.board = None if self.board is None else self.board.clone()
        cloned.current_player = self.current_player
        cloned.move_count = self.move_count
        cloned.done = self.done
        cloned.winner = self.winner
        cloned.last_move = self.last_move
        cloned._last_shaping = self._last_shaping
        cloned._position_visits = self._position_visits.copy()
        cloned._last_repetition_count = self._last_repetition_count
        cloned._public_move_history = list(self._public_move_history)
        cloned._no_combat_count = self._no_combat_count
        cloned._rng.bit_generator.state = copy.deepcopy(self._rng.bit_generator.state)
        return cloned

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """执行 current_player 的动作。返回 (obs_for_next, reward, done, info)。

        reward 是"刚行动玩家"的即时回报；非终局恒为 0（稀疏奖励）。
        done=True 时 obs 为下一个观测（终局后无意义，调用方通常忽略）。
        """
        if self.done:
            raise RuntimeError("回合已结束，请先 reset()")
        assert self.board is not None
        mover = self.current_player
        if action not in self.board.legal_moves(mover):
            raise ValueError(f"非法动作: player={mover} action={action}")

        result = self.board.apply_action(action, mover)
        self.last_move = result
        self.move_count += 1
        self._public_move_history.append(
            (mover, result.from_rc, result.to_rc, result.combat is not None)
        )
        if len(self._public_move_history) > encoding.PUBLIC_MOVE_HISTORY_LENGTH:
            del self._public_move_history[:-encoding.PUBLIC_MOVE_HISTORY_LENGTH]
        self._no_combat_count = (
            0 if result.combat is not None else self._no_combat_count + 1
        )

        # 材料 shaping 增量（对双方），加上对行动方的每步惩罚。
        s0, s1 = shaping_delta(result, self.cfg)
        if self.cfg.shaping and self.cfg.step_penalty:
            if mover == 0:
                s0 -= self.cfg.step_penalty
            else:
                s1 -= self.cfg.step_penalty
        if self.cfg.shaping and self.cfg.quiet_move_penalty and result.combat is None:
            if mover == 0:
                s0 -= self.cfg.quiet_move_penalty
            else:
                s1 -= self.cfg.quiet_move_penalty
        reward = 0.0
        # 终局判定 ①：夺旗
        if result.flag_captured:
            self.done = True
            self.winner = mover
            reward = 1.0
        else:
            opp = 1 - mover
            # 终局判定 ②：对手无可动子（无旗也算被消灭）
            if not self.board.has_flag(opp) or len(self.board.legal_moves(opp)) == 0:
                # 对手无旗 -> mover 胜；对手有旗但无路可走 -> 也判 mover 胜（对手困毙）
                self.done = True
                self.winner = mover
                reward = 1.0
            elif (
                self.cfg.max_no_combat_moves is not None
                and self._no_combat_count >= self.cfg.max_no_combat_moves
            ):
                self.done = True
                self.winner = None
                reward = self.cfg.draw_penalty
            elif self.move_count >= self.cfg.max_moves:
                # 终局判定 ③：步数耗尽判和
                self.done = True
                self.winner = None
                reward = self.cfg.draw_penalty

        self._last_repetition_count = 0
        if not self.done:
            self.current_player = 1 - mover
            key = self._position_key()
            self._last_repetition_count = self._position_visits.get(key, 0)
            self._position_visits[key] = self._last_repetition_count + 1
            if self._last_repetition_count:
                if self.cfg.shaping and self.cfg.repetition_penalty:
                    if mover == 0:
                        s0 -= self.cfg.repetition_penalty
                    else:
                        s1 -= self.cfg.repetition_penalty
        self._last_shaping = (s0, s1)

        return self.observe(), reward, self.done, self._info()

    # ---------------------------------------------------------------- 观测/动作

    def observe(self, player: int | None = None) -> np.ndarray:
        assert self.board is not None
        viewer = self.current_player if player is None else player
        return encoding.encode_flat(
            self.board,
            viewer,
            self.current_player,
            self.move_count,
            move_history=self._public_move_history,
            no_combat_count=self._no_combat_count,
            repetition_count=self._last_repetition_count,
        )

    def legal_actions(self, player: int | None = None) -> list[int]:
        assert self.board is not None
        who = self.current_player if player is None else player
        return self.board.legal_moves(who)

    def legal_mask(self, player: int | None = None) -> np.ndarray:
        assert self.board is not None
        who = self.current_player if player is None else player
        return encoding.legal_action_mask(self.board, who)

    def factorized_legal_mask(self, player: int | None = None) -> np.ndarray:
        assert self.board is not None
        who = self.current_player if player is None else player
        return encoding.factorized_action_mask(self.board, who)

    def legal_source_mask(self, player: int | None = None) -> np.ndarray:
        assert self.board is not None
        who = self.current_player if player is None else player
        return encoding.legal_source_mask(self.board, who)

    def legal_destination_mask(
        self, source_cell: int | None = None, player: int | None = None
    ) -> np.ndarray:
        assert self.board is not None
        who = self.current_player if player is None else player
        return encoding.legal_destination_mask(self.board, who, source_cell)

    # ---------------------------------------------------------------- 杂项

    def render(self, viewer: int | None = None) -> str:
        assert self.board is not None
        return self.board.render(viewer=viewer)

    @property
    def obs_size(self) -> int:
        return encoding.obs_size(self.cfg)

    @property
    def num_actions(self) -> int:
        return self.cfg.num_actions

    def _position_key(self) -> bytes:
        """Physical position plus side to move; excludes mutable belief bookkeeping."""
        assert self.board is not None
        return (
            bytes((self.current_player,))
            + self.board.owner.tobytes()
            + self.board.piece.tobytes()
        )

    def _info(self) -> dict:
        return {
            "current_player": self.current_player,
            "move_count": self.move_count,
            "winner": self.winner,
            "last_move": self.last_move,
            "shaping": self._last_shaping,  # (对玩家0, 对玩家1) 的本步 shaping 增量
            "repetition_count": self._last_repetition_count,
            "no_combat_count": self._no_combat_count,
        }
