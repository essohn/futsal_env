"""Tests for the PettingZoo FutsalEnv."""

import numpy as np
import pytest

from futsal_env.env.config import GameConfig
from futsal_env.env.futsal_env import FutsalEnv
from futsal_env.env.observations import OBS_DIM
from futsal_env.env.actions import NUM_ACTIONS


@pytest.fixture
def env():
    e = FutsalEnv()
    e.reset(seed=42)
    return e


class TestEnvInit:
    def test_agent_count(self, env):
        assert len(env.agents) == 10
        assert len(env.possible_agents) == 10

    def test_agent_names(self, env):
        for i in range(10):
            assert f"player_{i}" in env.agents

    def test_observation_space_shape(self, env):
        for agent in env.agents:
            assert env.observation_space(agent).shape == (OBS_DIM,)

    def test_action_space_size(self, env):
        for agent in env.agents:
            assert env.action_space(agent).n == NUM_ACTIONS


class TestReset:
    def test_reset_returns_obs_and_infos(self):
        env = FutsalEnv()
        obs, infos = env.reset(seed=42)

        assert isinstance(obs, dict)
        assert isinstance(infos, dict)
        assert len(obs) == 10
        assert len(infos) == 10

    def test_observations_are_correct_shape(self):
        env = FutsalEnv()
        obs, _ = env.reset(seed=42)

        for agent, ob in obs.items():
            assert ob.shape == (OBS_DIM,), f"{agent} obs shape mismatch"
            assert ob.dtype == np.float32

    def test_reset_is_deterministic_with_seed(self):
        env1 = FutsalEnv()
        obs1, _ = env1.reset(seed=123)

        env2 = FutsalEnv()
        obs2, _ = env2.reset(seed=123)

        for agent in env1.agents:
            np.testing.assert_array_equal(obs1[agent], obs2[agent])


class TestStep:
    def test_step_returns_correct_types(self, env):
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)

        assert isinstance(obs, dict)
        assert isinstance(rewards, dict)
        assert isinstance(terms, dict)
        assert isinstance(truncs, dict)
        assert isinstance(infos, dict)

    def test_step_obs_shape(self, env):
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        obs, _, _, _, _ = env.step(actions)

        for agent, ob in obs.items():
            assert ob.shape == (OBS_DIM,)

    def test_rewards_are_floats(self, env):
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        _, rewards, _, _, _ = env.step(actions)

        for agent, r in rewards.items():
            assert isinstance(r, float)

    def test_not_truncated_before_max_steps(self, env):
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        _, _, _, truncs, _ = env.step(actions)

        for trunc in truncs.values():
            assert not trunc

    def test_no_nan_in_observations(self, env):
        for _ in range(100):
            actions = {agent: env.action_space(agent).sample() for agent in env.agents}
            obs, _, _, truncs, _ = env.step(actions)
            if not env.agents:
                break
            for agent, ob in obs.items():
                assert not np.any(np.isnan(ob)), f"NaN found in {agent} obs"


class TestEpisode:
    def test_episode_truncates_at_max_steps(self):
        config = GameConfig(max_steps=10)
        env = FutsalEnv(config=config)
        obs, _ = env.reset(seed=42)

        for step in range(10):
            actions = {agent: env.action_space(agent).sample() for agent in env.agents}
            obs, rewards, terms, truncs, infos = env.step(actions)

        # After max_steps, should be truncated
        assert all(truncs.values())
        assert len(env.agents) == 0

    def test_full_episode_no_errors(self):
        config = GameConfig(max_steps=100)
        env = FutsalEnv(config=config)
        obs, _ = env.reset(seed=42)

        for _ in range(100):
            if not env.agents:
                break
            actions = {agent: env.action_space(agent).sample() for agent in env.agents}
            obs, rewards, terms, truncs, infos = env.step(actions)


class TestGetStateDict:
    def test_state_dict_structure(self, env):
        state_dict = env.get_state_dict()

        assert "ball" in state_dict
        assert "players" in state_dict
        assert "score" in state_dict
        assert "step" in state_dict
        assert len(state_dict["ball"]) == 4  # x, y, vx, vy
        assert len(state_dict["players"]) == 10
