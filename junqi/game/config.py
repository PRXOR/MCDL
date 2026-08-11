"""游戏配置：棋盘尺寸、棋子组成与规则开关。

集中所有可调规模参数，使得"仅改 config 即可换规模"，无需改动游戏/训练代码。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .pieces import ALL_PIECES, Piece


@dataclass(frozen=True)
class GameConfig:
    """一局游戏的静态配置（不可变）。

    属性:
        height/width: 棋盘行列数。
        setup_rows: 每方后方布局区行数。玩家0占用行 [0, setup_rows)，
                    玩家1占用行 [height-setup_rows, height)。
        board_type: "grid" 使用原简化矩形四邻接；"junqi" 使用标准陆军棋点位/铁路。
        max_moves: 总步数上限，超过判和。
        mine_kills_both: 已弃用的旧规则字段；保留用于读取旧配置，战斗结算不再使用。
                         rank-only minimal 配置不使用地雷，仅保留扩展能力。
        pieces: 每方棋子组成，piece 名 -> 数量。
        shaping: 是否启用 reward shaping（吃子奖励 / 被吃惩罚 / 每步惩罚）。
        shaping_scale: 材料奖励整体缩放系数（乘到 MATERIAL_VALUE 上）。
        step_penalty: 每走一步对行动方的小惩罚，抑制拖延、鼓励尽快决胜。
        quiet_move_penalty: 移动到空位且未发生交战时对行动方的额外惩罚。
        repetition_penalty: 行动后重现历史真实局面时对行动方的惩罚。
    """

    height: int = 5
    width: int = 5
    setup_rows: int = 1
    board_type: str = "grid"
    max_moves: int = 120
    max_no_combat_moves: int | None = None
    mine_kills_both: bool = False
    pieces: dict[Piece, int] = field(
        default_factory=lambda: {
            Piece.FLAG: 1,
            # rank-only minimal：去掉炸弹/地雷，只保留单调军衔比较，降低训练方差。
            Piece.ENGINEER: 1,
            Piece.PLATOON: 1,
            Piece.COMPANY: 1,
            Piece.COMMANDER: 1,
        }
    )
    # ---- reward shaping（默认关闭，保持 v0 稀疏奖励语义）----
    shaping: bool = False
    shaping_scale: float = 0.1
    step_penalty: float = 0.0
    quiet_move_penalty: float = 0.0
    repetition_penalty: float = 0.0
    draw_penalty: float = 0.0
    belief_version: int = 2

    # ---- 派生量 ----

    @property
    def num_cells(self) -> int:
        return self.height * self.width

    @property
    def pieces_per_player(self) -> int:
        return sum(self.pieces.values())

    @property
    def num_actions(self) -> int:
        """动作空间大小。grid: from_cell*4；junqi: from_cell*to_cell。"""
        if self.board_type == "junqi":
            return self.num_cells * self.num_cells
        return self.num_cells * 4

    def __post_init__(self) -> None:
        # 基本合法性校验，尽早暴露错误的 config。
        if self.setup_rows * 2 > self.height:
            raise ValueError(
                f"两方布局区重叠：setup_rows*2={self.setup_rows * 2} > height={self.height}"
            )
        capacity = self.setup_rows * self.width
        if self.board_type == "junqi":
            capacity -= 5  # 每方 5 个行营不能布子。
        if self.pieces_per_player > capacity:
            raise ValueError(
                f"棋子数 {self.pieces_per_player} 超过单方布局区容量 {capacity}"
            )
        if self.pieces.get(Piece.FLAG, 0) < 1:
            raise ValueError("每方至少需要 1 面军旗")
        if self.board_type not in {"grid", "junqi"}:
            raise ValueError(f"未知 board_type: {self.board_type!r}")
        if self.belief_version not in {2, 3, 4, 5}:
            raise ValueError(f"unsupported belief_version: {self.belief_version!r}")
        if self.max_no_combat_moves is not None and self.max_no_combat_moves <= 0:
            raise ValueError("max_no_combat_moves must be positive when provided")
        if self.repetition_penalty < 0.0:
            raise ValueError("repetition_penalty must be >= 0")
        if self.quiet_move_penalty < 0.0:
            raise ValueError("quiet_move_penalty must be >= 0")

    def piece_list(self) -> list[Piece]:
        """展开成单个棋子的列表（用于随机布局）。顺序按 ALL_PIECES 稳定。"""
        out: list[Piece] = []
        for p in ALL_PIECES:
            out.extend([p] * self.pieces.get(p, 0))
        return out


def _parse_pieces(raw: dict[str, int]) -> dict[Piece, int]:
    """把 YAML 里的字符串键转成 Piece 枚举。"""
    result: dict[Piece, int] = {}
    for name, count in raw.items():
        try:
            piece = Piece[name.upper()]
        except KeyError as exc:
            raise ValueError(f"未知棋子名: {name!r}") from exc
        if piece in (Piece.EMPTY,):
            raise ValueError("不能把 EMPTY 作为棋子配置")
        result[piece] = int(count)
    return result


def game_config_from_dict(d: dict) -> GameConfig:
    """从（YAML 解析得到的）dict 构造 GameConfig。

    只取 `game` 子树相关字段；未提供的字段用 dataclass 默认值。
    """
    kwargs: dict = {}
    for key in (
        "height", "width", "setup_rows", "board_type", "max_moves", "max_no_combat_moves", "mine_kills_both",
        "shaping", "shaping_scale", "step_penalty", "quiet_move_penalty",
        "repetition_penalty", "draw_penalty", "belief_version",
    ):
        if key in d:
            kwargs[key] = d[key]
    if "pieces" in d and d["pieces"] is not None:
        kwargs["pieces"] = _parse_pieces(d["pieces"])
    return GameConfig(**kwargs)
