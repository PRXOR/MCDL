"""命令行人机对弈。

用法:
    # 与已训练 NFSP 平均策略对弈（推荐）
    python -m junqi.cli.play --checkpoint runs/minimal/nfsp_latest.pt
    # 无模型时与启发式/随机对手对弈
    python -m junqi.cli.play --opponent heuristic
    python -m junqi.cli.play --opponent random

交互:
    棋盘以"你"的迷雾视角显示：你的子显示真身，对手未揭示子显示 '?'，揭示后显示真身。
    轮到你时，程序列出所有合法走子（编号）。输入编号选择，或输入坐标:
        "2 1 3 1"  表示把 (行2,列1) 的子走到 (行3,列1)。
    其它命令: l=重列合法走子, b=显示双方真身(调试), h=帮助, q=认输退出。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Windows 控制台默认非 UTF-8，中文会乱码。尽力切到 UTF-8（失败则忽略）。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import torch
import yaml

from ..agents.base import Agent
from ..agents.heuristic_agent import HeuristicAgent
from ..agents.nfsp import AveragePolicyAgent, NFSPAgent
from ..agents.random_agent import RandomAgent
from ..game.config import GameConfig, game_config_from_dict
from ..game.env import JunqiEnv
from ..game.pieces import CN_NAME


def _load_config(path: str | None) -> dict:
    if path and Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def _build_opponent(
    kind: str, checkpoint: str | None, cfg_dict: dict, game_cfg: GameConfig
) -> Agent:
    if kind == "random":
        return RandomAgent(seed=0)
    if kind == "heuristic":
        return HeuristicAgent(seed=0)
    if kind == "nfsp":
        if not checkpoint or not Path(checkpoint).exists():
            print(f"[警告] 未找到 checkpoint {checkpoint}，回退到启发式对手。")
            return HeuristicAgent(seed=0)
        net_cfg = cfg_dict.get("network", {})
        nfsp_cfg = cfg_dict.get("nfsp", {})
        agent = NFSPAgent(game_cfg, net_cfg, nfsp_cfg, device="cpu", seed=0)
        sd = torch.load(checkpoint, map_location="cpu")
        agent.load_state_dict(sd)
        print(f"[加载] NFSP 平均策略 <- {checkpoint}")
        return AveragePolicyAgent(agent, stochastic=False)
    raise ValueError(f"未知对手类型: {kind}")


def _describe_move(env: JunqiEnv, action: int, player: int) -> str:
    board = env.board
    assert board is not None
    r, c, d = board.decode_action(action)
    from ..game.board import DIRECTIONS

    dr, dc = DIRECTIONS[d]
    nr, nc = r + dr, c + dc
    piece = CN_NAME[board.piece_at(r, c)]
    tgt_owner = int(board.owner[nr, nc])
    if tgt_owner == -1:
        suffix = "移动"
    else:
        suffix = "攻击"
    return f"({r},{c}){piece} -> ({nr},{nc}) {suffix}"


def _parse_human_input(
    text: str, env: JunqiEnv, player: int, legal: list[int]
) -> str | int:
    """解析人类输入。返回 action(int) 或命令字符串('l'/'b'/'h'/'q'/'invalid')。"""
    text = text.strip().lower()
    if text in ("q", "quit", "exit"):
        return "q"
    if text in ("l", "list"):
        return "l"
    if text in ("b", "board"):
        return "b"
    if text in ("h", "help", "?"):
        return "h"
    parts = text.replace(",", " ").split()
    # 纯编号选择
    if len(parts) == 1 and parts[0].isdigit():
        idx = int(parts[0])
        if 0 <= idx < len(legal):
            return legal[idx]
        return "invalid"
    # 坐标式: from_r from_c to_r to_c
    if len(parts) == 4 and all(p.lstrip("-").isdigit() for p in parts):
        fr, fc, tr, tc = (int(x) for x in parts)
        board = env.board
        assert board is not None
        from ..game.board import DIRECTIONS

        for a in legal:
            r, c, d = board.decode_action(a)
            dr, dc = DIRECTIONS[d]
            if (r, c, r + dr, c + dc) == (fr, fc, tr, tc):
                return a
        return "invalid"
    return "invalid"


HELP_TEXT = """\
输入方式:
  - 直接输入合法走子前的【编号】，例如  3
  - 或输入坐标 from_r from_c to_r to_c，例如  2 1 3 1
命令:
  l  重新列出合法走子
  b  显示双方真身（调试用，等于开了上帝视角）
  h  显示本帮助
  q  认输并退出
棋子符号: F军旗 L地雷 B炸弹 E工兵 P排长 C连长 S司令；大写=玩家0, 小写=玩家1, ?=对手未揭示, .=空
"""


def play(
    human_player: int,
    opponent: Agent,
    game_cfg: GameConfig,
    seed: int | None = None,
) -> None:
    env = JunqiEnv(game_cfg)
    env.reset(seed=seed)
    ai_player = 1 - human_player
    print("=" * 48)
    print(f"你是玩家 {human_player}（{'大写' if human_player == 0 else '小写'}棋子）。")
    print(HELP_TEXT)

    while not env.done:
        p = env.current_player
        if not env.legal_actions(p):
            # 当前方困毙
            print(f"玩家 {p} 无子可动，判负。")
            env.done = True
            env.winner = 1 - p
            break

        if p == human_player:
            print("\n" + env.render(viewer=human_player))
            legal = env.legal_actions(p)
            print(f"\n轮到你（玩家{p}）。合法走子 {len(legal)} 个：")
            for i, a in enumerate(legal):
                print(f"  [{i}] {_describe_move(env, a, p)}")
            while True:
                try:
                    raw = input("你的选择> ")
                except EOFError:
                    print("\n输入结束，退出。")
                    return
                parsed = _parse_human_input(raw, env, p, legal)
                if parsed == "q":
                    print("你认输了。")
                    return
                if parsed == "l":
                    for i, a in enumerate(legal):
                        print(f"  [{i}] {_describe_move(env, a, p)}")
                    continue
                if parsed == "b":
                    print(env.render(viewer=None))
                    continue
                if parsed == "h":
                    print(HELP_TEXT)
                    continue
                if parsed == "invalid":
                    print("  无法识别或非法，请重试（h 看帮助）。")
                    continue
                action = int(parsed)
                break
            _, _, _, info = env.step(action)
            _narrate(info, env)
        else:
            action = opponent.act(env, p)
            print(f"\nAI（玩家{p}）走子：{_describe_move(env, action, p)}")
            _, _, _, info = env.step(action)
            _narrate(info, env)

    # 终局
    print("\n" + "=" * 48)
    print(env.render(viewer=None))
    if env.winner is None:
        print("步数耗尽，平局。")
    elif env.winner == human_player:
        print("🎉 你赢了！")
    else:
        print("AI 获胜。")


def _narrate(info: dict, env: JunqiEnv) -> None:
    mv = info.get("last_move")
    if mv is None or mv.combat is None:
        return
    from ..game.pieces import Combat

    atk = CN_NAME[mv.attacker_piece]
    dfn = CN_NAME[mv.defender_piece]
    if mv.flag_captured:
        print(f"  >> {atk} 夺取了军旗！")
    elif mv.combat == Combat.ATK_WINS:
        print(f"  >> {atk} 吃掉 {dfn}")
    elif mv.combat == Combat.DEF_WINS:
        print(f"  >> {atk} 攻击 {dfn} 失败，被吃")
    else:
        print(f"  >> {atk} 与 {dfn} 同归于尽")


def main() -> None:
    parser = argparse.ArgumentParser(description="军棋人机对弈")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument("--checkpoint", default="runs/minimal/nfsp_latest.pt")
    parser.add_argument(
        "--opponent", choices=["nfsp", "heuristic", "random"], default="nfsp"
    )
    parser.add_argument("--human-player", type=int, choices=[0, 1], default=0)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg_dict = _load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {})) if cfg_dict else GameConfig()
    opponent = _build_opponent(args.opponent, args.checkpoint, cfg_dict, game_cfg)
    play(args.human_player, opponent, game_cfg, seed=args.seed)


if __name__ == "__main__":
    main()
