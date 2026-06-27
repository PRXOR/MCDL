"""自博弈主循环：驱动一个 NFSP 学习智能体同时执棋双方，收集转移并学习。

非完全信息回合制下的转移配对（关键）：
    玩家 P 在某步用观测 o 选了动作 a，其"下一观测 o'"是【P 再次轮到自己时】的观测，
    跨越对手的一手。因此我们为每个玩家维护一个 pending=(o, a)，在 P 下次行动或终局时补全。

终局奖励（零和稀疏）：winner 视角 +1，败方 -1，平局 0；done=True，bootstrap 被屏蔽。
    学习型智能体需实现：begin_episode() 与 observe_transition(o,a,r,o2,mask2,done, was_br=...)。
act() 内部自行决定 RL/SL 模式并在最佳响应时写入 SL reservoir。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..game.env import JunqiEnv


@runtime_checkable
class LearningAgent(Protocol):
    def begin_episode(self) -> None: ...
    def act(self, env: JunqiEnv, player: int) -> int: ...
    def last_action_was_br(self, player: int) -> bool: ...
    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
        *,
        was_br: bool = True,
        player: int = 0,
    ) -> None: ...


def terminal_reward(winner: int | None, player: int, draw_penalty: float = 0.0) -> float:
    if winner is None:
        return draw_penalty
    return 1.0 if winner == player else -1.0


def run_selfplay_episode(
    env: JunqiEnv,
    agent: LearningAgent,
    *,
    seed: int | None = None,
) -> int | None:
    """跑一局自博弈，收集双方转移并交给 agent 学习。返回 winner（0/1/None）。

    奖励 = 终局 ±1/0 + （可选）reward shaping。shaping 信用分配的不变式：
    env.step 每步产生的 (s0,s1) 增量被恰好计入"该增量所指向玩家的当前开放转移"。
    一个玩家的转移在其下次行动前一直开放，因此对手回合里"我方被吃"的负增量
    也会正确累加到我方这笔转移上。
    """
    env.reset(seed=seed)
    agent.begin_episode()

    pending: dict[int, tuple[np.ndarray, int, bool] | None] = {0: None, 1: None}
    # 各玩家"当前开放转移"自打开以来累积的 shaping 奖励。
    accum: dict[int, float] = {0: 0.0, 1: 0.0}
    stuck_loser: int | None = None

    while not env.done:
        p = env.current_player
        if not env.legal_actions(p):
            # 当前方无路可走 -> 判负（理论上已被 env.step 提前判定，此处兜底）
            stuck_loser = p
            break
        obs = env.observe(p)
        action = agent.act(env, p)
        was_br = agent.last_action_was_br(p)

        # 补全 p 上一笔未决转移：奖励为该转移开放期间累积的 shaping（非终局）
        prev = pending[p]
        if prev is not None:
            o0, a0, prev_was_br = prev
            agent.observe_transition(
                o0, a0, accum[p], obs, env.legal_mask(p), False,
                was_br=prev_was_br, player=p,
            )
        accum[p] = 0.0          # 为新开放的转移重置累加器
        pending[p] = (obs, action, was_br)

        _, _, _, info = env.step(action)
        s0, s1 = info.get("shaping", (0.0, 0.0))
        accum[0] += s0
        accum[1] += s1

    # 决定 winner
    if stuck_loser is not None:
        winner: int | None = 1 - stuck_loser
    else:
        winner = env.winner

    # 终局：补全双方最后一笔未决转移（done=True，bootstrap 屏蔽）；
    # 奖励 = 终局 ±1/0 + 该转移开放期间累积的残余 shaping。
    for p in (0, 1):
        prev = pending[p]
        if prev is None:
            continue
        o0, a0, was_br = prev
        r = terminal_reward(winner, p) + accum[p]
        # next_obs/mask 在 done=True 时不参与 bootstrap，用占位即可
        next_obs = np.zeros_like(o0)
        next_mask = np.zeros(env.num_actions, dtype=bool)
        agent.observe_transition(o0, a0, r, next_obs, next_mask, True, was_br=was_br, player=p)

    return winner


def run_dual_selfplay_episode(
    env: JunqiEnv,
    agents: dict[int, LearningAgent],
    *,
    seed: int | None = None,
) -> int | None:
    """双 agent 自博弈：agent[0] 只学习玩家0，agent[1] 只学习玩家1。"""
    env.reset(seed=seed)
    for agent in agents.values():
        agent.begin_episode()

    pending: dict[int, tuple[np.ndarray, int, bool] | None] = {0: None, 1: None}
    accum: dict[int, float] = {0: 0.0, 1: 0.0}
    stuck_loser: int | None = None

    while not env.done:
        p = env.current_player
        if not env.legal_actions(p):
            stuck_loser = p
            break

        agent = agents[p]
        obs = env.observe(p)
        action = agent.act(env, p)
        was_br = agent.last_action_was_br(p)

        prev = pending[p]
        if prev is not None:
            o0, a0, prev_was_br = prev
            agent.observe_transition(
                o0, a0, accum[p], obs, env.legal_mask(p), False,
                was_br=prev_was_br, player=p,
            )
        accum[p] = 0.0
        pending[p] = (obs, action, was_br)

        _, _, _, info = env.step(action)
        s0, s1 = info.get("shaping", (0.0, 0.0))
        accum[0] += s0
        accum[1] += s1

    winner: int | None = 1 - stuck_loser if stuck_loser is not None else env.winner

    for p in (0, 1):
        prev = pending[p]
        if prev is None:
            continue
        o0, a0, was_br = prev
        r = terminal_reward(winner, p) + accum[p]
        next_obs = np.zeros_like(o0)
        next_mask = np.zeros(env.num_actions, dtype=bool)
        agents[p].observe_transition(
            o0, a0, r, next_obs, next_mask, True, was_br=was_br, player=p
        )

    return winner


def run_training_loop(
    env: JunqiEnv,
    agent: LearningAgent,
    episodes: int,
    *,
    base_seed: int = 0,
    on_episode=None,
) -> None:
    """跑多局自博弈。on_episode(ep_index, winner) 可选回调（日志/评估/存档）。"""
    for ep in range(episodes):
        winner = run_selfplay_episode(env, agent, seed=base_seed + ep)
        if on_episode is not None:
            on_episode(ep, winner)
