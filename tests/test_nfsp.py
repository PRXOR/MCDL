"""NFSP 与自博弈集成测试（快速冒烟，不追求收敛）。

验证：转移配对正确、缓冲区被正确填充、RL/SL 能跑梯度更新、平均策略可对弈。
收敛性（胜率提升）由更长的训练脚本验证，不放进单测以保证 CI 快速。
"""

import numpy as np
import torch

from junqi.agents.nfsp import (
    AveragePolicyAgent,
    BestResponsePolicyAgent,
    DualAveragePolicyAgent,
    NFSPAgent,
)
from junqi.agents.random_agent import RandomAgent
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.train.evaluate import evaluate, play_game
from junqi.train.selfplay import run_dual_selfplay_episode, run_selfplay_episode, terminal_reward


def _make_agent(seed=0, **nfsp_overrides):
    cfg = GameConfig()
    net_cfg = {"type": "mlp", "hidden_sizes": [64, 64]}
    nfsp_cfg = {
        "anticipatory_eta": 0.2,
        "rl_buffer_size": 5000,
        "sl_buffer_size": 5000,
        "batch_size": 32,
        "min_buffer_to_learn": 50,
        "epsilon_decay_steps": 1000,
    }
    nfsp_cfg.update(nfsp_overrides)
    agent = NFSPAgent(cfg, net_cfg, nfsp_cfg, device="cpu", seed=seed)
    return agent, JunqiEnv(cfg), cfg


def test_terminal_reward_zero_sum():
    assert terminal_reward(0, 0) == 1.0
    assert terminal_reward(0, 1) == -1.0
    assert terminal_reward(1, 1) == 1.0
    assert terminal_reward(None, 0) == 0.0


def test_selfplay_episode_runs_and_fills_buffers():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(seed=0)
    for ep in range(30):
        winner = run_selfplay_episode(env, agent, seed=ep)
        assert winner in (0, 1, None)
    # 双方转移都进了 RL 回放
    assert len(agent.rl.buffer) > 0
    # 走最佳响应的步把样本写进了 SL reservoir
    assert len(agent.sl_buffer) > 0


def test_nfsp_learning_steps_advance():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(seed=1)
    for ep in range(60):
        run_selfplay_episode(env, agent, seed=100 + ep)
    # 缓冲区超过阈值后应发生过梯度更新
    assert agent.rl.learn_steps > 0
    assert agent.sl_learn_steps > 0


def test_average_policy_agent_plays_legal():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(seed=2)
    for ep in range(10):
        run_selfplay_episode(env, agent, seed=ep)
    avg = AveragePolicyAgent(agent)
    # 平均策略对随机对手能完整跑完一局且只走合法手
    env.reset(seed=123)
    while not env.done:
        p = env.current_player
        if not env.legal_actions(p):
            break
        a = avg.act(env, p)
        assert a in env.legal_actions(p)
        env.step(a)


def test_stochastic_average_policy_agent_plays_legal():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(seed=22)
    avg = AveragePolicyAgent(agent, stochastic=True)
    env.reset(seed=456)
    for _ in range(20):
        if env.done or not env.legal_actions(env.current_player):
            break
        p = env.current_player
        a = avg.act(env, p)
        assert a in env.legal_actions(p)
        env.step(a)


def test_best_response_policy_agent_plays_legal():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(seed=24)
    br = BestResponsePolicyAgent(agent)
    env.reset(seed=654)
    for _ in range(20):
        if env.done or not env.legal_actions(env.current_player):
            break
        p = env.current_player
        a = br.act(env, p)
        assert a in env.legal_actions(p)
        env.step(a)


def test_dueling_dqn_best_response_plays_legal():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(seed=25, dueling_dqn=True)
    br = BestResponsePolicyAgent(agent)
    env.reset(seed=655)
    for _ in range(20):
        if env.done or not env.legal_actions(env.current_player):
            break
        p = env.current_player
        a = br.act(env, p)
        assert a in env.legal_actions(p)
        env.step(a)


def test_rl_only_br_transitions_skips_average_policy_moves():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(
        seed=31,
        anticipatory_eta=0.0,
        rl_only_br_transitions=True,
        min_buffer_to_learn=10_000,
    )
    for ep in range(5):
        run_selfplay_episode(env, agent, seed=500 + ep)
    assert len(agent.rl.buffer) == 0
    assert len(agent.sl_buffer) == 0


def test_rl_only_br_transitions_keeps_br_moves():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(
        seed=32,
        anticipatory_eta=1.0,
        rl_only_br_transitions=True,
        min_buffer_to_learn=10_000,
    )
    for ep in range(5):
        run_selfplay_episode(env, agent, seed=600 + ep)
    assert len(agent.rl.buffer) > 0
    assert len(agent.sl_buffer) > 0


def test_nfsp_state_roundtrip_with_sl_buffer():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(
        seed=33,
        anticipatory_eta=1.0,
        min_buffer_to_learn=10_000,
    )
    for ep in range(5):
        run_selfplay_episode(env, agent, seed=650 + ep)
    sd = agent.state_dict(include_buffers=True)
    restored, _, _ = _make_agent(seed=34)
    restored.load_state_dict(sd)
    assert len(restored.sl_buffer) == len(agent.sl_buffer)
    assert restored.sl_buffer.total_seen == agent.sl_buffer.total_seen


def test_expert_regularization_anchor_roundtrip():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(
        seed=35,
        expert_reg_weight=0.25,
        expert_reg_steps=123,
        expert_reg_temperature=1.5,
    )
    agent.set_expert_policy_anchor_from_current()
    sd = agent.state_dict(include_buffers=True)
    restored, _, _ = _make_agent(seed=36)
    restored.load_state_dict(sd)
    assert restored.expert_policy is not None
    assert restored.expert_reg_weight == 0.25
    assert restored.expert_reg_steps == 123
    assert restored.expert_reg_temperature == 1.5


def test_sl_learn_runs_with_expert_regularization():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(
        seed=37,
        batch_size=4,
        min_buffer_to_learn=4,
        expert_reg_weight=0.1,
        expert_reg_steps=0,
    )
    agent.set_expert_policy_anchor_from_current()
    rng = np.random.default_rng(37)
    obs_dim = env.obs_size
    for i in range(8):
        obs = rng.normal(size=obs_dim).astype(np.float32)
        agent.sl_buffer.add(obs, i % env.num_actions, rng)
    agent._step_counter = 10
    loss = agent._sl_learn()
    assert loss is not None
    assert agent.sl_learn_steps == 1


def test_sl_learn_runs_with_expert_sample_fraction():
    torch.manual_seed(0)
    agent, env, cfg = _make_agent(
        seed=38,
        batch_size=4,
        min_buffer_to_learn=4,
        expert_sl_fraction=0.5,
    )
    rng = np.random.default_rng(38)
    obs_dim = env.obs_size
    for i in range(8):
        obs = rng.normal(size=obs_dim).astype(np.float32)
        agent.sl_buffer.add(obs, i % env.num_actions, rng)
    agent.sl_buffer.mark_existing_as_expert()
    for i in range(8, 12):
        obs = rng.normal(size=obs_dim).astype(np.float32)
        agent.sl_buffer.add(obs, i % env.num_actions, rng)
    agent._step_counter = 10
    loss = agent._sl_learn()
    assert loss is not None
    assert agent.sl_learn_steps == 1


def test_n_step_return_accumulates_discounted_rewards():
    agent, env, cfg = _make_agent(
        seed=39,
        n_step_return=3,
        gamma=0.5,
        min_buffer_to_learn=10_000,
    )
    obs0 = np.zeros(env.obs_size, dtype=np.float32)
    obs1 = np.ones(env.obs_size, dtype=np.float32)
    obs2 = np.full(env.obs_size, 2.0, dtype=np.float32)
    obs3 = np.full(env.obs_size, 3.0, dtype=np.float32)
    mask = np.ones(env.num_actions, dtype=bool)
    agent.observe_transition(obs0, 1, 1.0, obs1, mask, False, was_br=True, player=0)
    agent.observe_transition(obs1, 2, 2.0, obs2, mask, False, was_br=True, player=0)
    assert len(agent.rl.buffer) == 0
    agent.observe_transition(obs2, 3, 3.0, obs3, mask, False, was_br=True, player=0)
    assert len(agent.rl.buffer) == 1
    assert agent.rl.buffer.action[0] == 1
    assert np.isclose(agent.rl.buffer.reward[0], 1.0 + 0.5 * 2.0 + 0.25 * 3.0)
    assert np.isclose(agent.rl.buffer.discount[0], 0.125)


def test_n_step_return_flushes_on_done():
    agent, env, cfg = _make_agent(
        seed=40,
        n_step_return=3,
        gamma=0.5,
        min_buffer_to_learn=10_000,
    )
    obs0 = np.zeros(env.obs_size, dtype=np.float32)
    obs1 = np.ones(env.obs_size, dtype=np.float32)
    mask = np.ones(env.num_actions, dtype=bool)
    terminal_mask = np.zeros(env.num_actions, dtype=bool)
    agent.observe_transition(obs0, 1, 1.0, obs1, terminal_mask, True, was_br=True, player=0)
    assert len(agent.rl.buffer) == 1
    assert agent.rl.buffer.done[0] == 1.0
    assert np.isclose(agent.rl.buffer.reward[0], 1.0)
    assert np.isclose(agent.rl.buffer.discount[0], 0.0)


def test_dual_selfplay_fills_both_agents():
    torch.manual_seed(0)
    agent0, env, cfg = _make_agent(
        seed=41,
        anticipatory_eta=1.0,
        rl_only_br_transitions=True,
        min_buffer_to_learn=10_000,
    )
    agent1, _, _ = _make_agent(
        seed=42,
        anticipatory_eta=1.0,
        rl_only_br_transitions=True,
        min_buffer_to_learn=10_000,
    )
    for ep in range(5):
        winner = run_dual_selfplay_episode(env, {0: agent0, 1: agent1}, seed=700 + ep)
        assert winner in (0, 1, None)
    assert len(agent0.rl.buffer) > 0
    assert len(agent1.rl.buffer) > 0
    assert len(agent0.sl_buffer) > 0
    assert len(agent1.sl_buffer) > 0


def test_dual_average_policy_agent_plays_legal():
    torch.manual_seed(0)
    agent0, env, cfg = _make_agent(seed=51)
    agent1, _, _ = _make_agent(seed=52)
    avg = DualAveragePolicyAgent(agent0, agent1, stochastic=True)
    env.reset(seed=789)
    for _ in range(20):
        if env.done or not env.legal_actions(env.current_player):
            break
        p = env.current_player
        a = avg.act(env, p)
        assert a in env.legal_actions(p)
        env.step(a)


def test_evaluate_alternates_and_counts():
    agent, env, cfg = _make_agent(seed=3)
    avg = AveragePolicyAgent(agent)
    rand = RandomAgent(seed=7)
    res = evaluate(avg, rand, cfg, games=20)
    assert res.games == 20
    assert res.wins + res.losses + res.draws == 20
    assert 0.0 <= res.win_rate <= 1.0
