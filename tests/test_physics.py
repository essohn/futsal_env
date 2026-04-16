"""Tests for the 2D physics engine."""

import numpy as np
import pytest

from futsal_env.env.config import GameConfig
from futsal_env.env.game_state import GameState
from futsal_env.env.physics import step_physics


@pytest.fixture
def config():
    return GameConfig()


@pytest.fixture
def state(config):
    return GameState.initial(config, seed=42)


class TestBallWallBounce:
    def test_ball_bounces_off_top_wall(self, config):
        state = GameState.initial(config, seed=42)
        state.ball_pos[:] = [0.0, config.half_width - 0.1]
        state.ball_vel[:] = [0.0, 5.0]

        step_physics(state, config)

        assert state.ball_vel[1] < 0, "Ball should bounce downward"
        assert state.ball_pos[1] <= config.half_width

    def test_ball_bounces_off_bottom_wall(self, config):
        state = GameState.initial(config, seed=42)
        state.ball_pos[:] = [0.0, -config.half_width + 0.1]
        state.ball_vel[:] = [0.0, -5.0]

        step_physics(state, config)

        assert state.ball_vel[1] > 0, "Ball should bounce upward"

    def test_ball_bounces_off_side_wall_outside_goal(self, config):
        state = GameState.initial(config, seed=42)
        # Place ball at right wall, outside goal area
        state.ball_pos[:] = [config.half_length - 0.1, config.half_width * 0.8]
        state.ball_vel[:] = [10.0, 0.0]

        step_physics(state, config)

        assert state.ball_vel[0] < 0, "Ball should bounce back"

    def test_ball_passes_through_goal_opening(self, config):
        state = GameState.initial(config, seed=42)
        # Place ball at goal line, inside goal area
        state.ball_pos[:] = [config.half_length - 0.1, 0.0]
        state.ball_vel[:] = [10.0, 0.0]

        goal = step_physics(state, config)

        assert goal == 0, "Team A should score"


class TestGoalDetection:
    def test_team_a_scores(self, config):
        state = GameState.initial(config, seed=42)
        state.ball_pos[:] = [config.half_length + 0.5, 0.0]

        goal = step_physics(state, config)
        assert goal == 0

    def test_team_b_scores(self, config):
        state = GameState.initial(config, seed=42)
        state.ball_pos[:] = [-config.half_length - 0.5, 0.0]

        goal = step_physics(state, config)
        assert goal == 1

    def test_no_goal_when_ball_outside_goal_width(self, config):
        state = GameState.initial(config, seed=42)
        state.ball_pos[:] = [config.half_length + 0.5, config.half_width * 0.8]

        goal = step_physics(state, config)
        assert goal == -1


class TestBallFriction:
    def test_ball_slows_down(self, config):
        state = GameState.initial(config, seed=42)
        state.ball_pos[:] = [0.0, 0.0]
        state.ball_vel[:] = [10.0, 0.0]
        initial_speed = np.linalg.norm(state.ball_vel)

        step_physics(state, config)

        final_speed = np.linalg.norm(state.ball_vel)
        assert final_speed < initial_speed


class TestPlayerBounds:
    def test_players_stay_in_field(self, config):
        state = GameState.initial(config, seed=42)
        # Push a player way out of bounds
        state.player_pos[0] = [config.half_length + 10, config.half_width + 10]
        state.player_vel[0] = [5.0, 5.0]

        step_physics(state, config)

        assert state.player_pos[0, 0] <= config.half_length
        assert state.player_pos[0, 1] <= config.half_width


class TestPlayerCollisions:
    def test_overlapping_players_separate(self, config):
        state = GameState.initial(config, seed=42)
        # Isolate two players far from others to avoid chain collisions
        state.player_pos[0] = [0.0, 0.0]
        state.player_pos[1] = [0.1, 0.0]  # Overlapping
        # Move all other players far away
        for i in range(2, config.total_players):
            state.player_pos[i] = [-config.half_length + 1.0 + i, -config.half_width + 1.0]
        state.player_vel[:] = 0.0

        # Run a few steps to let collision resolve
        for _ in range(3):
            step_physics(state, config)

        dist = np.linalg.norm(state.player_pos[0] - state.player_pos[1])
        assert dist >= config.player_radius * 2 - 0.01


class TestSpeedCaps:
    def test_ball_speed_capped(self, config):
        state = GameState.initial(config, seed=42)
        state.ball_vel[:] = [100.0, 100.0]

        step_physics(state, config)

        speed = np.linalg.norm(state.ball_vel)
        assert speed <= config.ball_max_speed + 0.01
