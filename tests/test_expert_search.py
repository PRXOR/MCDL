"""NN 启发式专家搜索测试。"""

import torch

from junqi.agents.expert_search import ExpertSearchAgent
from junqi.agents.value_network import build_policy_value_net
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv


def test_policy_value_net_shapes():
    cfg = GameConfig()
    net = build_policy_value_net(cfg, {"hidden_sizes": [32]})
    env = JunqiEnv(cfg)
    obs, _ = env.reset(seed=1)
    logits, value = net(torch.as_tensor(obs).float().unsqueeze(0))
    assert logits.shape == (1, cfg.num_actions)
    assert value.shape == (1,)
    assert -1.0 <= float(value.item()) <= 1.0


def test_expert_search_depth1_plays_legal():
    cfg = GameConfig()
    env = JunqiEnv(cfg)
    env.reset(seed=2)
    agent = ExpertSearchAgent(cfg, depth=1, top_k=4, seed=0)
    action = agent.act(env, env.current_player)
    assert action in env.legal_actions()


def test_expert_search_depth2_plays_legal():
    cfg = GameConfig()
    env = JunqiEnv(cfg)
    env.reset(seed=3)
    agent = ExpertSearchAgent(cfg, depth=2, top_k=4, seed=0)
    action = agent.act(env, env.current_player)
    assert action in env.legal_actions()
