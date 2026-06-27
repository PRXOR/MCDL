"""快速冒烟训练：验证 NFSP 平均策略能学到东西（对随机胜率提升）。
非正式训练脚本，仅用于开发期验证。运行：python -u scripts/smoke_train.py
环境变量 SHAPING=1 启用 reward shaping（与 v0 对照）。
"""
import os
import sys, time
import numpy as np
import torch

sys.path.insert(0, ".")
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.agents.nfsp import NFSPAgent, AveragePolicyAgent
from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.train.selfplay import run_selfplay_episode
from junqi.train.evaluate import evaluate

torch.manual_seed(0)
np.random.seed(0)

device = "cuda" if torch.cuda.is_available() else "cpu"
SHAPING = os.environ.get("SHAPING", "0") == "1"
RL_ONLY_BR = os.environ.get("RL_ONLY_BR", "1") == "1"
ETA = float(os.environ.get("ETA", "0.1"))
MIN_BUFFER = int(os.environ.get("MIN_BUFFER", "500"))
LEARN_EVERY = int(os.environ.get("LEARN_EVERY", "2"))
MAX_MOVES = int(os.environ.get("MAX_MOVES", "200"))
cfg = GameConfig(
    max_moves=MAX_MOVES,
    shaping=SHAPING,
    shaping_scale=0.1,
    step_penalty=0.001 if SHAPING else 0.0,
)
net_cfg = {"type": "mlp", "hidden_sizes": [128, 128]}
nfsp_cfg = {
    "anticipatory_eta": ETA,
    "rl_buffer_size": 30000,
    "sl_buffer_size": 60000,
    "batch_size": 128,
    "rl_lr": 1e-3,
    "sl_lr": 1e-3,
    "min_buffer_to_learn": MIN_BUFFER,
    "epsilon_decay_steps": 8000,
    "learn_every": LEARN_EVERY,   # 每 N 步学一次，减小梯度开销
    "rl_only_br_transitions": RL_ONLY_BR,
}
agent = NFSPAgent(cfg, net_cfg, nfsp_cfg, device=device, seed=0)
env = JunqiEnv(cfg)
avg = AveragePolicyAgent(agent)
avg_stochastic = AveragePolicyAgent(agent, stochastic=True)
heur = HeuristicAgent(seed=98)
oracle = OracleExpertAgent(seed=99)

EPISODES = int(os.environ.get("EPISODES", "2000"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "250"))
EVAL_GAMES = int(os.environ.get("EVAL_GAMES", "200"))
print(
    f"device={device} episodes={EPISODES} shaping={SHAPING} rl_only_br={RL_ONLY_BR}",
    flush=True,
)
print(
    f"eta={ETA} min_buffer={MIN_BUFFER} learn_every={LEARN_EVERY} max_moves={MAX_MOVES}",
    flush=True,
)
print("before greedy vs_oracle", evaluate(avg, oracle, cfg, games=EVAL_GAMES), flush=True)
print(
    "before stochastic vs_oracle",
    evaluate(avg_stochastic, oracle, cfg, games=EVAL_GAMES),
    flush=True,
)

t0 = time.time()
for ep in range(1, EPISODES + 1):
    run_selfplay_episode(env, agent, seed=ep)
    if ep % EVAL_EVERY == 0:
        rr = evaluate(avg, oracle, cfg, games=EVAL_GAMES, base_seed=50000 + ep)
        rr_s = evaluate(avg_stochastic, oracle, cfg, games=EVAL_GAMES, base_seed=60000 + ep)
        print(
            f"ep{ep} t={time.time()-t0:.0f}s eps={agent.rl.epsilon():.3f} "
            f"rl_buf={len(agent.rl.buffer)} sl_buf={len(agent.sl_buffer)} "
            f"rl_steps={agent.rl.learn_steps} sl_steps={agent.sl_learn_steps} | "
            f"greedy_oracle win_rate={rr.win_rate:.3f} score={rr.score:.3f} | "
            f"stochastic_oracle win_rate={rr_s.win_rate:.3f} score={rr_s.score:.3f}",
            flush=True,
        )

rh = evaluate(avg, heur, cfg, games=EVAL_GAMES, base_seed=77000)
rh_s = evaluate(avg_stochastic, heur, cfg, games=EVAL_GAMES, base_seed=78000)
print(f"final greedy vs_heuristic {rh}", flush=True)
print(f"final stochastic vs_heuristic {rh_s}", flush=True)
print(f"total {time.time()-t0:.0f}s", flush=True)
