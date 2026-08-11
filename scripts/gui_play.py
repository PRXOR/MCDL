"""Tkinter Canvas GUI for junqi play and model-vs-model watching.

Visual elements:
  - Rectangles for normal positions
  - Ellipses for camp (行营) positions
  - Thin lines for road connections (including camp diagonals)
  - Thick lines for railway connections
  - Arrow from source to target on each move (segmented for bent engineer paths)
"""

from __future__ import annotations

import argparse
import random
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.base import Agent
from junqi.agents.deployment_policy import DeploymentPolicyAgent
from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.ppo import PPOAgent, PPOGreedyAgent, PPOStochasticAgent
from junqi.agents.random_agent import RandomAgent
from junqi.agents.recovered_search import RecoveredSearchAgent
from junqi.game.board import (
    DIRECTIONS,
    NUM_DIRS,
    camp_cells,
    hq_cells,
    all_road_edges,
    all_rail_edges,
    reconstruct_move_path,
)
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.game.pieces import CN_NAME, Piece
from junqi.train.rllib_mask import register_action_mask_model
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.agents.residual_gate import (
    ResidualGateAgent,
    load_residual_gate_checkpoint,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent
from scripts.eval_rllib_policy import RLlibAgentAdapter, make_env_creator


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def spawn_game_seeds(
    sequence: np.random.SeedSequence,
) -> tuple[int, int, int]:
    """Return reproducible, per-game seeds for layout and both agents."""
    child = sequence.spawn(1)[0]
    values = child.generate_state(3, dtype=np.uint32)
    return tuple(int(value) for value in values)


class HumanAgent(Agent):
    def act(self, env: JunqiEnv, player: int) -> int:
        raise RuntimeError("HumanAgent actions are supplied by GUI clicks")


# --------------------------------------------------------------------------- #
#  Agent factory with RLlib algorithm caching
# --------------------------------------------------------------------------- #

class AgentManager:
    def __init__(self) -> None:
        self._ray = None
        self._rllib_algos: list = []
        self._rllib_cache: dict[str, object] = {}
        self._rnad_cache: dict[str, RNaDProbabilityProvider] = {}
        self._residual_cache: dict[str, tuple] = {}

    def close(self) -> None:
        for algo in self._rllib_algos:
            try:
                algo.stop()
            except Exception:
                pass
        self._rllib_algos.clear()
        self._rllib_cache.clear()
        self._rnad_cache.clear()
        self._residual_cache.clear()
        if self._ray is not None:
            try:
                self._ray.shutdown()
            except Exception:
                pass
            self._ray = None

    # -- internal ------------------------------------------------------------

    def _get_or_create_rllib(self, checkpoint: str, env: JunqiEnv):
        key = str(Path(checkpoint).resolve())
        if key in self._rllib_cache:
            return self._rllib_cache[key]
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
        from ray.tune.registry import register_env

        if self._ray is None:
            self._ray = ray
            ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=1)
        register_action_mask_model()
        register_env("junqi_rllib", make_env_creator(env.cfg, action_mask=True))
        algo = Algorithm.from_checkpoint(key)
        self._rllib_algos.append(algo)
        self._rllib_cache[key] = algo
        return algo

    def _get_or_create_rnad(
        self, checkpoint: str, env: JunqiEnv
    ) -> RNaDProbabilityProvider:
        key = str(Path(checkpoint).resolve())
        if key not in self._rnad_cache:
            network = load_rnad_network_checkpoint(key, env.cfg, device="cpu")
            self._rnad_cache[key] = RNaDProbabilityProvider(
                network, env.cfg, device="cpu"
            )
        return self._rnad_cache[key]

    def _get_or_create_residual(self, checkpoint: str, env: JunqiEnv):
        key = str(Path(checkpoint).resolve())
        if key not in self._residual_cache:
            gate, metadata = load_residual_gate_checkpoint(key, device="cpu")
            active_checkpoint = str(Path(metadata["active_checkpoint"]).resolve())
            network = load_rnad_network_checkpoint(
                active_checkpoint, env.cfg, device="cpu"
            )
            self._residual_cache[key] = (network, gate)
        return self._residual_cache[key]

    # -- public --------------------------------------------------------------

    def make_agent(self, kind: str, env: JunqiEnv, *, checkpoint: str, seed: int) -> Agent:
        if kind == "Human":
            return HumanAgent()
        if kind == "Random":
            return RandomAgent(seed=seed)
        if kind == "Heuristic":
            return HeuristicAgent(seed=seed)
        if kind == "Recovered Search":
            return RecoveredSearchAgent(
                depth=1,
                top_k=4,
                time_limit_ms=0,
                tt_size=50_000,
                tie_break="first",
                seed=seed,
            )
        if kind == "R-NaD Deployment":
            if not checkpoint:
                raise ValueError("R-NaD Deployment requires a checkpoint path")
            return DeploymentPolicyAgent(
                self._get_or_create_rnad(checkpoint, env),
                threshold=0.03,
                bins=16,
                eagerness_alpha=2.0,
                seed=seed,
            )
        if kind == "OOF Residual Gate":
            if not checkpoint:
                raise ValueError("OOF Residual Gate requires a gate checkpoint")
            network, gate = self._get_or_create_residual(checkpoint, env)
            teacher = make_sb3_opponent(
                "recovered_belief_search:depth=1,top_k=4,samples=3,"
                "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,"
                "tt_size=50000",
                seed=seed + 17,
            )
            return ResidualGateAgent(
                network,
                env.cfg,
                teacher,
                gate,
                threshold=0.03,
                bins=16,
                eagerness_alpha=2.0,
                seed=seed,
            )
        if kind == "PPO LowTemp":
            if not checkpoint:
                raise ValueError("PPO LowTemp requires a checkpoint path")
            cfg_dict = {"network": {"type": "cnn", "hidden_sizes": [128]}}
            agent = PPOAgent(env.cfg, cfg_dict["network"], device="cpu", seed=seed)
            sd = torch.load(checkpoint, map_location="cpu")
            agent.load_state_dict(sd["agent"])
            return PPOStochasticAgent(agent, temperature=0.25)
        if kind == "PPO Greedy":
            if not checkpoint:
                raise ValueError("PPO Greedy requires a checkpoint path")
            cfg_dict = {"network": {"type": "cnn", "hidden_sizes": [128]}}
            agent = PPOAgent(env.cfg, cfg_dict["network"], device="cpu", seed=seed)
            sd = torch.load(checkpoint, map_location="cpu")
            agent.load_state_dict(sd["agent"])
            return PPOGreedyAgent(agent)
        if kind in {"RLlib Masked Explore", "RLlib Masked Deterministic"}:
            if not checkpoint:
                raise ValueError(f"{kind} requires a checkpoint path")
            algo = self._get_or_create_rllib(checkpoint, env)
            return RLlibAgentAdapter(
                algo,
                explore=(kind == "RLlib Masked Explore"),
                action_mask=True,
                rng=np.random.default_rng(seed),
            )
        raise ValueError(f"unknown agent type: {kind}")


# --------------------------------------------------------------------------- #
#  Canvas-based board GUI
# --------------------------------------------------------------------------- #

class JunqiGUI:
    AGENT_TYPES = [
        "Human",
        "Random",
        "Heuristic",
        "Recovered Search",
        "R-NaD Deployment",
        "OOF Residual Gate",
        "PPO LowTemp",
        "PPO Greedy",
        "RLlib Masked Explore",
        "RLlib Masked Deterministic",
    ]

    # ---- layout constants ----
    CELL_W = 52
    CELL_H = 48
    GAP_X = 24
    GAP_Y = 14
    MARGIN = 32

    # ---- colours ----
    COL_P0_AREA = "#dbeafc"
    COL_P1_AREA = "#fde0e0"
    COL_NEUTRAL = "#f7f7f7"
    COL_CAMP = "#e8f5e9"
    COL_HQ = "#fff9c4"
    COL_SELECTED = "#ffeb3b"
    COL_RAIL = "#37474f"
    COL_ROAD = "#b0bec5"
    COL_ARROW = "#e53935"
    COL_BORDER = "#546e7a"
    COL_BORDER_MTN = "#90a4ae"
    COL_P0_TEXT = "#0d47a1"
    COL_P1_TEXT = "#b71c1c"

    PIECE_FONT = ("SimHei", 11, "bold")
    ARROW_FONT = ("SimHei", 9)

    DEFAULT_CONFIG = "configs/junqi_full_belief_v4_rnad.yaml"
    DEFAULT_P0_AGENT_TYPE = "Human"
    DEFAULT_P1_AGENT_TYPE = "OOF Residual Gate"
    DEFAULT_CKPT = "runs/rnad_v4_residual_gate_v3_oof5_seed864/gate.pt"

    def __init__(
        self,
        root: tk.Tk,
        *,
        config_path: str,
        seed: int | None = None,
    ) -> None:
        self.root = root
        self.root.title("军棋 Junqi Arena")
        self.config_path = tk.StringVar(value=config_path)
        self._game_seed_sequence = np.random.SeedSequence(seed)
        self.game_seed: int | None = None

        self.p0_kind = tk.StringVar(value=self.DEFAULT_P0_AGENT_TYPE)
        self.p1_kind = tk.StringVar(value=self.DEFAULT_P1_AGENT_TYPE)
        self.p0_ckpt = tk.StringVar(value=self.DEFAULT_CKPT)
        self.p1_ckpt = tk.StringVar(value=self.DEFAULT_CKPT)

        self.god_view = tk.BooleanVar(value=False)
        self.autoplay = tk.BooleanVar(value=False)
        self.delay_ms = tk.IntVar(value=400)

        self.manager = AgentManager()
        self.env: JunqiEnv | None = None
        self.agents: dict[int, Agent] = {}
        self.selected: tuple[int, int] | None = None
        self.last_move_path: list[tuple[int, int]] | None = None
        self.status = tk.StringVar(value="Click New Game to start.")

        self._build_ui()
        self.new_game()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ================================ UI build ================================

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root, padding=8)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="Config").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.config_path, width=52).grid(row=0, column=1, columnspan=5, sticky="ew")

        ttk.Label(top, text="Player 0").grid(row=1, column=0, sticky="w")
        ttk.Combobox(top, textvariable=self.p0_kind, values=self.AGENT_TYPES, width=24, state="readonly").grid(row=1, column=1)
        ttk.Entry(top, textvariable=self.p0_ckpt, width=45).grid(row=1, column=2, columnspan=4, sticky="ew")

        ttk.Label(top, text="Player 1").grid(row=2, column=0, sticky="w")
        ttk.Combobox(top, textvariable=self.p1_kind, values=self.AGENT_TYPES, width=24, state="readonly").grid(row=2, column=1)
        ttk.Entry(top, textvariable=self.p1_ckpt, width=45).grid(row=2, column=2, columnspan=4, sticky="ew")

        ttk.Button(top, text="New Game", command=self.new_game).grid(row=3, column=0)
        ttk.Button(top, text="Step", command=self.step_model).grid(row=3, column=1)
        ttk.Checkbutton(top, text="Auto", variable=self.autoplay, command=self.maybe_autoplay).grid(row=3, column=2)
        ttk.Checkbutton(top, text="God View", variable=self.god_view, command=self.refresh).grid(row=3, column=3)
        ttk.Label(top, text="Delay ms").grid(row=3, column=4)
        ttk.Entry(top, textvariable=self.delay_ms, width=8).grid(row=3, column=5)

        board_wrapper = ttk.Frame(self.root)
        board_wrapper.grid(row=1, column=0, sticky="nsew")

        self._scroll_y = tk.Scrollbar(board_wrapper, orient="vertical")
        self._scroll_y.pack(side="right", fill="y")
        self.canvas = tk.Canvas(
            board_wrapper,
            bg="#fafafa",
            highlightthickness=0,
            yscrollcommand=self._scroll_y.set,
        )
        self.canvas.pack(side="left", fill="both", expand=True)
        self._scroll_y.configure(command=self.canvas.yview)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        ttk.Label(self.root, textvariable=self.status, padding=8).grid(row=2, column=0, sticky="ew")

    # ================================ geometry ================================

    def _cell_center(self, r: int, c: int) -> tuple[float, float]:
        cx = self.MARGIN + c * (self.CELL_W + self.GAP_X) + self.CELL_W / 2
        cy = self.MARGIN + r * (self.CELL_H + self.GAP_Y) + self.CELL_H / 2
        return cx, cy

    def _cell_at_pos(self, x: float, y: float) -> tuple[int, int] | None:
        if self.env is None:
            return None
        for r in range(self.env.cfg.height):
            for c in range(self.env.cfg.width):
                cx, cy = self._cell_center(r, c)
                if abs(x - cx) <= self.CELL_W / 2 + 3 and abs(y - cy) <= self.CELL_H / 2 + 3:
                    return (r, c)
        return None

    # ================================ game lifecycle ===========================

    def new_game(self) -> None:
        try:
            self.manager.close()
            cfg_dict = load_config(self.config_path.get())
            game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
            self.env = JunqiEnv(game_cfg)
            layout_seed, p0_seed, p1_seed = spawn_game_seeds(
                self._game_seed_sequence
            )
            self.env.reset(seed=layout_seed)
            self.game_seed = layout_seed
            self.agents = {
                0: self.manager.make_agent(
                    self.p0_kind.get(),
                    self.env,
                    checkpoint=self.p0_ckpt.get(),
                    seed=p0_seed,
                ),
                1: self.manager.make_agent(
                    self.p1_kind.get(),
                    self.env,
                    checkpoint=self.p1_ckpt.get(),
                    seed=p1_seed,
                ),
            }
            self.selected = None
            self.last_move_path = None
            self._build_board()
            self.refresh()
            self.maybe_autoplay()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.status.set(f"New Game error: {exc}")

    # ================================ board drawing ============================

    def _build_board(self) -> None:
        """Draw static elements: connections, cell shapes. Called once per game."""
        self.canvas.delete("all")
        if self.env is None:
            return
        cfg = self.env.cfg

        cw = 2 * self.MARGIN + cfg.width * self.CELL_W + (cfg.width - 1) * self.GAP_X
        ch = 2 * self.MARGIN + cfg.height * self.CELL_H + (cfg.height - 1) * self.GAP_Y
        self.canvas.configure(scrollregion=(0, 0, cw, ch), width=min(cw, 480), height=min(ch, 720))

        if cfg.board_type == "junqi":
            self._draw_mountain_border()
            self._draw_road_edges()
            self._draw_rail_edges()
        self._draw_cells()

    def _draw_mountain_border(self) -> None:
        cfg = self.env.cfg
        mid_y = self.MARGIN + 6 * (self.CELL_H + self.GAP_Y) - self.GAP_Y / 2
        x_start = self.MARGIN / 2
        x_end = 2 * self.MARGIN + cfg.width * (self.CELL_W + self.GAP_X)
        self.canvas.create_line(
            x_start, mid_y, x_end, mid_y,
            fill=self.COL_BORDER_MTN, width=2, dash=(6, 4), tags="border",
        )

    def _draw_road_edges(self) -> None:
        cfg = self.env.cfg
        for (r1, c1), (r2, c2) in all_road_edges(cfg):
            x1, y1 = self._cell_center(r1, c1)
            x2, y2 = self._cell_center(r2, c2)
            self.canvas.create_line(x1, y1, x2, y2, fill=self.COL_ROAD, width=1, tags="road")

    def _draw_rail_edges(self) -> None:
        cfg = self.env.cfg
        for (r1, c1), (r2, c2) in all_rail_edges(cfg):
            x1, y1 = self._cell_center(r1, c1)
            x2, y2 = self._cell_center(r2, c2)
            self.canvas.create_line(x1, y1, x2, y2, fill=self.COL_RAIL, width=4, capstyle="round", tags="rail")

    def _draw_cells(self) -> None:
        cfg = self.env.cfg
        camps = camp_cells(cfg) if cfg.board_type == "junqi" else set()
        hqs: set[tuple[int, int]] = set()
        if cfg.board_type == "junqi":
            for p in (0, 1):
                hqs |= hq_cells(cfg, p)

        for r in range(cfg.height):
            for c in range(cfg.width):
                cx, cy = self._cell_center(r, c)
                x0, y0 = cx - self.CELL_W / 2, cy - self.CELL_H / 2
                x1, y1 = cx + self.CELL_W / 2, cy + self.CELL_H / 2

                if (r, c) in camps:
                    bg = self.COL_CAMP
                    self.canvas.create_oval(x0, y0, x1, y1, fill=bg, outline=self.COL_BORDER, width=1.5, tags="cell")
                elif (r, c) in hqs:
                    bg = self.COL_HQ
                    self.canvas.create_rectangle(x0, y0, x1, y1, fill=bg, outline=self.COL_BORDER, width=2, tags="cell")
                else:
                    if r < cfg.setup_rows:
                        bg = self.COL_P0_AREA
                    elif r >= cfg.height - cfg.setup_rows:
                        bg = self.COL_P1_AREA
                    else:
                        bg = self.COL_NEUTRAL
                    self.canvas.create_rectangle(x0, y0, x1, y1, fill=bg, outline=self.COL_BORDER, width=1, tags="cell")

    # ================================ dynamic refresh ==========================

    def current_viewer(self) -> int | None:
        if self.god_view.get() or self.env is None:
            return None
        human_players = [p for p, a in self.agents.items() if isinstance(a, HumanAgent)]
        if len(human_players) == 1:
            return human_players[0]
        return self.env.current_player

    def cell_text(self, r: int, c: int) -> str:
        assert self.env is not None and self.env.board is not None
        owner = int(self.env.board.owner[r, c])
        if owner == -1:
            return ""
        piece = Piece(int(self.env.board.piece[r, c]))
        viewer = self.current_viewer()
        if viewer is None or owner == viewer or bool(self.env.board.revealed[r, c]):
            return CN_NAME[piece]
        return "暗子"

    def refresh(self) -> None:
        if self.env is None or self.env.board is None:
            return
        self.canvas.delete("piece")
        self.canvas.delete("selection")
        self.canvas.delete("arrow")

        cfg = self.env.cfg
        board = self.env.board

        for r in range(cfg.height):
            for c in range(cfg.width):
                owner = int(board.owner[r, c])
                if owner == -1:
                    continue
                text = self.cell_text(r, c)
                cx, cy = self._cell_center(r, c)
                color = self.COL_P0_TEXT if owner == 0 else self.COL_P1_TEXT
                self.canvas.create_text(cx, cy, text=text, fill=color, font=self.PIECE_FONT, tags="piece")

        if self.selected is not None:
            sr, sc = self.selected
            cx, cy = self._cell_center(sr, sc)
            x0, y0 = cx - self.CELL_W / 2 - 3, cy - self.CELL_H / 2 - 3
            x1, y1 = cx + self.CELL_W / 2 + 3, cy + self.CELL_H / 2 + 3
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=self.COL_SELECTED, width=3, tags="selection")

        if self.last_move_path and len(self.last_move_path) >= 2:
            path = self.last_move_path
            for i in range(len(path) - 1):
                r1, c1 = path[i]
                r2, c2 = path[i + 1]
                x1, y1 = self._cell_center(r1, c1)
                x2, y2 = self._cell_center(r2, c2)
                arrow_kw: dict = {"fill": self.COL_ARROW, "width": 3, "tags": "arrow"}
                if i == len(path) - 2:
                    arrow_kw["arrow"] = tk.LAST
                self.canvas.create_line(x1, y1, x2, y2, **arrow_kw)

        if self.env.done:
            result = "draw" if self.env.winner is None else f"player {self.env.winner} wins"
            self.status.set(f"Game over: {result}. moves={self.env.move_count}")
        else:
            viewer = self.current_viewer()
            view_text = "God View" if viewer is None else f"viewer=P{viewer}"
            self.status.set(f"Turn: P{self.env.current_player}  {view_text}  moves={self.env.move_count}")

    # ================================ interaction ==============================

    def _on_canvas_click(self, event: tk.Event) -> None:
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        cell = self._cell_at_pos(x, y)
        if cell is None:
            return
        self.on_cell(*cell)

    def on_cell(self, r: int, c: int) -> None:
        if self.env is None or self.env.done:
            return
        player = self.env.current_player
        if not isinstance(self.agents.get(player), HumanAgent):
            return
        board = self.env.board
        assert board is not None
        if self.selected is None:
            if int(board.owner[r, c]) == player:
                self.selected = (r, c)
                self.refresh()
            return
        sr, sc = self.selected
        if (r, c) == (sr, sc):
            self.selected = None
            self.refresh()
            return
        if int(board.owner[r, c]) == player:
            self.selected = (r, c)
            self.refresh()
            return
        self.selected = None
        action = self.action_from_cells(sr, sc, r, c)
        if action is None or action not in self.env.legal_actions(player):
            self.refresh()
            return
        self.apply_action(action)

    def action_from_cells(self, sr: int, sc: int, tr: int, tc: int) -> int | None:
        assert self.env is not None
        cfg = self.env.cfg
        if cfg.board_type == "junqi":
            return (sr * cfg.width + sc) * cfg.num_cells + (tr * cfg.width + tc)
        dr, dc = tr - sr, tc - sc
        for d, (rr, cc) in enumerate(DIRECTIONS):
            if (dr, dc) == (rr, cc):
                return (sr * cfg.width + sc) * NUM_DIRS + d
        return None

    def apply_action(self, action: int) -> None:
        assert self.env is not None
        cfg = self.env.cfg
        if cfg.board_type == "junqi":
            from_cell = action // cfg.num_cells
            to_cell = action % cfg.num_cells
            fr, fc = divmod(from_cell, cfg.width)
            tr, tc = divmod(to_cell, cfg.width)
        else:
            w = cfg.width
            d = action % NUM_DIRS
            cell = action // NUM_DIRS
            fr, fc = divmod(cell, w)
            dr, dc = DIRECTIONS[d]
            tr, tc = fr + dr, fc + dc

        try:
            self.env.step(action)
        except ValueError:
            self.refresh()
            return

        if cfg.board_type == "junqi":
            self.last_move_path = reconstruct_move_path(cfg, (fr, fc), (tr, tc))
        else:
            self.last_move_path = [(fr, fc), (tr, tc)]

        self.refresh()
        self.maybe_autoplay()

    def step_model(self) -> None:
        if self.env is None or self.env.done:
            self.refresh()
            return
        player = self.env.current_player
        agent = self.agents[player]
        if isinstance(agent, HumanAgent):
            self.refresh()
            return
        legal = self.env.legal_actions(player)
        if not legal:
            self.env.done = True
            self.env.winner = 1 - player
            self.refresh()
            return
        action = agent.act(self.env, player)
        if action not in legal:
            action = random.choice(legal)
        self.apply_action(action)

    def maybe_autoplay(self) -> None:
        if not self.autoplay.get() or self.env is None or self.env.done:
            return
        if isinstance(self.agents.get(self.env.current_player), HumanAgent):
            return
        self.root.after(max(1, int(self.delay_ms.get())), self.step_model)

    def on_close(self) -> None:
        self.manager.close()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Junqi GUI play/watch tool")
    parser.add_argument("--config", default=JunqiGUI.DEFAULT_CONFIG)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional seed for replaying the same sequence of games",
    )
    args = parser.parse_args()
    root = tk.Tk()
    JunqiGUI(root, config_path=args.config, seed=args.seed)
    root.mainloop()


if __name__ == "__main__":
    main()
