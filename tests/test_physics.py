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


class TestKickoffPossession:
    def test_initial_kickoff_places_opposing_team_outside_circle(self, config):
        # Team A kicks off (default) → Team B forwards must be outside 3m center circle.
        state = GameState.initial(config, seed=42)
        n = config.num_players_per_team

        team_b_dists_to_ball = np.linalg.norm(state.player_pos[n:], axis=1)
        # All team B field players (non-GK) should be at least ~3 m away.
        assert np.min(team_b_dists_to_ball[1:]) > 3.0

        # Team A forward (last index of team A) should be within the circle.
        team_a_forward_dist = np.linalg.norm(state.player_pos[n - 1])
        assert team_a_forward_dist < 2.0

    def test_initial_kickoff_gives_ball_to_possession_team(self, config):
        state = GameState.initial(config, seed=42, first_possession_team=0)
        assert state.ball_owned_by == config.num_players_per_team - 1  # team A forward

        state = GameState.initial(config, seed=42, first_possession_team=1)
        assert state.ball_owned_by == 2 * config.num_players_per_team - 1  # team B forward

    def test_after_goal_conceding_team_gets_kickoff(self, config):
        # Team A scored → Team B (conceding) takes kickoff.
        state = GameState.initial(config, seed=42)
        state.reset_after_goal(config, scored_team=0)
        n = config.num_players_per_team

        # Team B forward should now be inside center circle, Team A forward pushed back.
        team_b_forward_dist = np.linalg.norm(state.player_pos[2 * n - 1])
        team_a_forward_dist = np.linalg.norm(state.player_pos[n - 1])
        assert team_b_forward_dist < 2.0
        assert team_a_forward_dist > 3.0
        assert state.ball_owned_by == 2 * n - 1


class TestBallPlayerCollision:
    def test_fast_ball_bounces_off_stationary_player(self, config):
        # Regression for the "ball tunnels through goalkeeper" bug.
        state = GameState.initial(config, seed=42)
        # Clear the field: one stationary "keeper" in front of the ball.
        state.player_pos[:] = [[50.0, 50.0]] * config.total_players  # park everyone far away
        state.player_vel[:] = 0.0
        state.player_pos[0] = [0.0, 0.0]  # keeper at origin
        state.ball_pos[:] = [-1.5, 0.0]
        state.ball_vel[:] = [12.0, 0.0]  # fast shot toward keeper

        # Single tick would normally tunnel (ball moves 1.2 m, player diameter 0.8 m).
        step_physics(state, config)

        # Ball should be on the -X side of the keeper, not past it.
        assert state.ball_pos[0] < config.player_radius + config.ball_radius
        # Velocity should have reversed (bounced).
        assert state.ball_vel[0] < 0

    def test_teammate_can_receive_pass(self, config):
        # A pass from teammate should be trapped, not bounced away.
        state = GameState.initial(config, seed=42)
        state.player_pos[:] = [[50.0, 50.0]] * config.total_players
        state.player_vel[:] = 0.0
        state.player_pos[0] = [-5.0, 0.0]  # passer
        state.player_pos[1] = [0.0, 0.0]   # receiver (teammate)
        state.ball_pos[:] = [-1.2, 0.0]
        state.ball_vel[:] = [7.0, 0.0]
        state.last_kicker = 0  # teammate kicked the ball

        step_physics(state, config)

        # Receiver gains possession; ball does not fly past them.
        assert state.ball_owned_by == 1
        assert state.ball_pos[0] < 1.0

    def test_opponent_shot_does_not_grant_possession(self, config):
        # Opponent blasts a shot at a defender → ball deflects, defender does NOT own it.
        state = GameState.initial(config, seed=42)
        state.player_pos[:] = [[50.0, 50.0]] * config.total_players
        state.player_vel[:] = 0.0
        # Opponent (team B, index 5) passed the ball. Defender (team A, index 0) in front.
        state.player_pos[0] = [0.0, 0.0]  # team A defender
        state.player_pos[5] = [-8.0, 0.0]  # team B shooter
        state.ball_pos[:] = [-1.2, 0.0]
        state.ball_vel[:] = [13.0, 0.0]  # hard shot
        state.last_kicker = 5  # team B kicked it

        step_physics(state, config)

        # Hard opposition shot bounces — ball becomes loose, not possessed.
        assert state.ball_owned_by == -1
        assert state.ball_vel[0] < 0

    def test_dribbling_player_keeps_ball(self, config):
        # Player moving forward with ball should retain possession.
        state = GameState.initial(config, seed=42)
        state.player_pos[:] = [[50.0, 50.0]] * config.total_players
        state.player_vel[:] = 0.0
        state.player_pos[0] = [0.0, 0.0]
        state.player_vel[0] = [3.0, 0.0]
        state.ball_pos[:] = [0.5, 0.0]
        state.ball_vel[:] = [3.0, 0.0]
        state.ball_owned_by = 0

        step_physics(state, config)

        assert state.ball_owned_by == 0
