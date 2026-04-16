"""Match runner that streams game state for web viewing."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path

import numpy as np
from fastapi import WebSocket

from futsal_env.env.config import GameConfig
from futsal_env.env.futsal_env import FutsalEnv
from futsal_env.env.actions import Action
from futsal_env.opponents import (
    BaseOpponent,
    ModelOpponent,
    RandomOpponent,
    RuleBasedOpponent,
)
from futsal_env.server.human_input import HumanInputHandler


class MatchRunner:
    """Runs matches and yields state dicts for streaming."""

    def __init__(self, config: GameConfig | None = None):
        self.config = config or GameConfig()

    async def run_match_async(
        self,
        model_a_path: str | None = None,
        model_b_path: str | None = None,
        speed: float = 1.0,
    ) -> AsyncGenerator[dict, None]:
        """Run a match between two AI teams, yielding state dicts."""
        env = FutsalEnv(config=self.config)
        team_a = self._load_policy(model_a_path)
        team_b = self._load_policy(model_b_path)

        n = self.config.num_players_per_team
        agents_a = [f"player_{i}" for i in range(n)]
        agents_b = [f"player_{i}" for i in range(n, 2 * n)]

        obs, infos = env.reset()

        # Send initial state
        yield self._make_state_msg(env, event="kickoff")

        frame_delay = (1.0 / 30.0) / speed  # 30 Hz adjusted by speed

        while env.agents:
            # Get actions from both teams
            obs_a = {a: obs[a] for a in agents_a}
            obs_b = {a: obs[a] for a in agents_b}

            actions_a = team_a.get_actions(obs_a)
            actions_b = team_b.get_actions(obs_b)
            actions = {**actions_a, **actions_b}

            obs, rewards, terms, truncs, infos = env.step(actions)

            # Check for goal event
            event = None
            any_info = next(iter(infos.values()), {})
            goal_event = any_info.get("goal_event", -1)
            if goal_event == 0:
                event = "goal_a"
            elif goal_event == 1:
                event = "goal_b"

            yield self._make_state_msg(env, event=event)

            await asyncio.sleep(frame_delay)

        # Send final state
        yield self._make_state_msg(env, event="full_time")

    async def run_human_match_async(
        self,
        websocket: WebSocket,
        opponent_path: str | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Run a match with human controlling player_0."""
        env = FutsalEnv(config=self.config)
        opponent = self._load_policy(opponent_path)
        teammate_ai = RuleBasedOpponent()
        human_handler = HumanInputHandler()

        n = self.config.num_players_per_team
        agents_a = [f"player_{i}" for i in range(n)]
        agents_b = [f"player_{i}" for i in range(n, 2 * n)]

        obs, infos = env.reset()
        yield self._make_state_msg(env, event="kickoff")

        frame_delay = 1.0 / 30.0

        while env.agents:
            # Read human input (non-blocking)
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=frame_delay)
                human_handler.update(msg)
            except asyncio.TimeoutError:
                pass

            # Human controls player_0
            human_action = human_handler.get_action()

            # AI teammates
            ai_obs = {a: obs[a] for a in agents_a[1:]}
            ai_actions = teammate_ai.get_actions(ai_obs)

            # Opponent team
            obs_b = {a: obs[a] for a in agents_b}
            opp_actions = opponent.get_actions(obs_b)

            actions = {"player_0": human_action, **ai_actions, **opp_actions}

            obs, rewards, terms, truncs, infos = env.step(actions)

            event = None
            any_info = next(iter(infos.values()), {})
            goal_event = any_info.get("goal_event", -1)
            if goal_event == 0:
                event = "goal_a"
            elif goal_event == 1:
                event = "goal_b"

            yield self._make_state_msg(env, event=event)

        yield self._make_state_msg(env, event="full_time")

    _DEMO_MODEL_CANDIDATES = [
        Path("demo_models/demo_agent.zip"),
        Path(__file__).parent.parent.parent / "demo_models" / "demo_agent.zip",
    ]

    def _load_policy(self, model_path: str | None) -> BaseOpponent:
        """Load a policy from path or return a sensible default.

        Priority:
          1. Explicit model_path (if file exists)
          2. Bundled demo agent (demo_models/demo_agent.zip)
          3. RuleBasedOpponent
        """
        if model_path == "rule_based":
            return RuleBasedOpponent()
        if model_path == "random":
            from futsal_env.opponents import RandomOpponent
            return RandomOpponent()
        if model_path:
            path = Path(model_path)
            if path.exists():
                return ModelOpponent(path)
        # Fall back to demo agent if available
        for candidate in self._DEMO_MODEL_CANDIDATES:
            if candidate.exists():
                return ModelOpponent(candidate)
        return RuleBasedOpponent()

    def _make_state_msg(self, env: FutsalEnv, event: str | None = None) -> dict:
        """Create state message for WebSocket streaming."""
        state = env.get_state_dict()
        if event:
            state["event"] = event
        return state
