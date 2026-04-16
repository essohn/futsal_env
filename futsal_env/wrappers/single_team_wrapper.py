"""Wrapper that exposes only one team, using an opponent policy for the other."""

from __future__ import annotations

import functools

import gymnasium
import numpy as np
from pettingzoo import ParallelEnv

from futsal_env.env.config import GameConfig
from futsal_env.env.futsal_env import FutsalEnv
from futsal_env.opponents.base_opponent import BaseOpponent
from futsal_env.opponents.random_opponent import RandomOpponent


class SingleTeamWrapper(ParallelEnv):
    """Wraps FutsalEnv to expose only one team (5 agents).

    The other team is controlled by the provided opponent policy.
    This is what students use for training with SB3.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "futsal_single_team_v0",
        "is_parallelizable": True,
    }

    def __init__(
        self,
        env: FutsalEnv | None = None,
        config: GameConfig | None = None,
        team: int = 0,
        opponent: BaseOpponent | None = None,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.env = env or FutsalEnv(config=config, render_mode=render_mode)
        self.config = self.env.config
        self.team = team
        self.opponent = opponent or RandomOpponent()
        self.render_mode = render_mode

        n = self.config.num_players_per_team

        # Our team's agent names
        if team == 0:
            self._our_agents = [f"player_{i}" for i in range(n)]
            self._opp_agents = [f"player_{i}" for i in range(n, 2 * n)]
        else:
            self._our_agents = [f"player_{i}" for i in range(n, 2 * n)]
            self._opp_agents = [f"player_{i}" for i in range(n)]

        self.possible_agents = list(self._our_agents)
        self.agents = list(self.possible_agents)

        self._last_opp_obs: dict[str, np.ndarray] = {}

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> gymnasium.spaces.Space:
        return self.env.observation_space(agent)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> gymnasium.spaces.Space:
        return self.env.action_space(agent)

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
        all_obs, all_infos = self.env.reset(seed=seed, options=options)
        self.agents = list(self.possible_agents)
        self.opponent.reset()

        # Store opponent observations
        self._last_opp_obs = {a: all_obs[a] for a in self._opp_agents}

        # Return only our team's observations
        obs = {a: all_obs[a] for a in self._our_agents}
        infos = {a: all_infos[a] for a in self._our_agents}
        return obs, infos

    def step(
        self,
        actions: dict[str, int],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict],
    ]:
        # Get opponent actions
        opp_actions = self.opponent.get_actions(self._last_opp_obs)

        # Merge actions
        full_actions = {**actions, **opp_actions}

        # Step the full environment
        all_obs, all_rewards, all_terms, all_truncs, all_infos = self.env.step(full_actions)

        # Store opponent observations for next step
        self._last_opp_obs = {a: all_obs[a] for a in self._opp_agents if a in all_obs}

        # Filter to our team only
        obs = {a: all_obs[a] for a in self._our_agents if a in all_obs}
        rewards = {a: all_rewards[a] for a in self._our_agents if a in all_rewards}
        terms = {a: all_terms[a] for a in self._our_agents if a in all_terms}
        truncs = {a: all_truncs[a] for a in self._our_agents if a in all_truncs}
        infos = {a: all_infos[a] for a in self._our_agents if a in all_infos}

        # Update agent list if episode ended
        if not self.env.agents:
            self.agents = []

        return obs, rewards, terms, truncs, infos

    def state(self):
        return self.env.state()

    def get_state_dict(self) -> dict:
        return self.env.get_state_dict()
