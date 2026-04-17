"""Rule-based opponent with dribbling, shooting, and tactical support."""

from __future__ import annotations

import numpy as np

from futsal_env.env.actions import Action, NUM_ACTIONS
from futsal_env.opponents.base_opponent import BaseOpponent

# Observation indices (see observations.py for layout)
# obs[2:4]  = own normalized pos (x / half_length, y / half_width)
# obs[4:6]  = ball_rel * spatial_scale  (spatial_scale = 1 / half_length = 1/20)
# obs[8]    = ball_owned_teammate
# obs[9]    = ball_owned_opponent
# obs[26:36] = opponent relative positions * spatial_scale (5 opps x 2)

# Thresholds in obs-normalized space (values / half_length)
KICK_DIST = 0.055       # ~1.1 m  – within kick range (1.0 m), small margin
PRESSURE_DIST = 0.12    # ~2.4 m  – opponent considered "close / pressuring"
DRIBBLE_ZONE_X = 0.25   # normalized x > this → already well into attacking half
SHOOT_ZONE_X = 0.5      # normalized x > this → shoot on sight


class RuleBasedOpponent(BaseOpponent):
    """Heuristic opponent that dribbles, passes, and shoots.

    Roles:
    - Player 0: goalkeeper (stay near own goal, track ball vertically).
    - Nearest field player to ball: active ball-carrier / chaser.
    - Remaining players: support runners that create passing lanes.
    """

    def get_actions(self, observations: dict[str, np.ndarray]) -> dict[str, int]:
        actions = {}
        agents = list(observations.keys())

        if not agents:
            return actions

        # Compute each agent's distance to the ball (in obs-normalised units)
        ball_dists = {}
        for agent in agents:
            obs = observations[agent]
            ball_rel = obs[4:6]
            ball_dists[agent] = float(np.linalg.norm(ball_rel))

        # Field players: indices 1+ (index 0 is goalkeeper)
        field_agents = [a for a in agents if int(a.split("_")[1]) % len(agents) != 0]
        if not field_agents:
            field_agents = agents[1:]
        nearest = min(field_agents, key=ball_dists.get) if field_agents else agents[0]

        for i, agent in enumerate(agents):
            obs = observations[agent]
            ball_rel = obs[4:6]
            ball_dist = ball_dists[agent]

            if i == 0:
                actions[agent] = self._goalkeeper_action(obs)
            elif agent == nearest:
                actions[agent] = self._carrier_action(obs, ball_rel, ball_dist)
            else:
                actions[agent] = self._support_action(obs, ball_rel)

        return actions

    # ------------------------------------------------------------------
    # Role implementations
    # ------------------------------------------------------------------

    def _goalkeeper_action(self, obs: np.ndarray) -> int:
        """Stay near own goal; shuffle laterally to mirror ball Y."""
        own_pos = obs[2:4]
        ball_rel = obs[4:6]
        ball_owned_opponent = obs[9]

        # Return to own half if too far forward
        if own_pos[0] > -0.55:
            return Action.MOVE_W

        # If opponent has ball, be more aggressive about tracking
        threshold = 0.03 if ball_owned_opponent > 0.5 else 0.08

        if ball_rel[1] > threshold:
            return Action.MOVE_N
        elif ball_rel[1] < -threshold:
            return Action.MOVE_S
        return Action.IDLE

    def _carrier_action(
        self, obs: np.ndarray, ball_rel: np.ndarray, ball_dist: float
    ) -> int:
        """Ball carrier: dribble forward, then shoot or pass under pressure."""
        if ball_dist >= KICK_DIST:
            # Not yet in contact – sprint-chase the ball
            action = self._direction_toward(ball_rel)
            # Sprint if ball is far away
            if ball_dist > 0.15:
                return Action.SPRINT
            return action

        # ----- We are in contact with the ball -----
        own_pos = obs[2:4]  # (x_norm, y_norm); x >0 = attacking half
        ball_owned_teammate = obs[8]

        # Check opponent pressure: obs[26:36] = 5 opponents' relative positions
        opp_rel = obs[26:36].reshape(5, 2)
        opp_dists = np.linalg.norm(opp_rel, axis=1)
        min_opp_dist = float(np.min(opp_dists))
        under_pressure = min_opp_dist < PRESSURE_DIST

        # --- Shoot if in good position ---
        if own_pos[0] > SHOOT_ZONE_X:
            return Action.SHOOT

        # --- Dribble forward if not under pressure ---
        if not under_pressure:
            # Aim diagonally toward center if too wide
            if own_pos[1] > 0.4:
                return Action.MOVE_SE  # forward-right toward center
            elif own_pos[1] < -0.4:
                return Action.MOVE_NE  # forward-left toward center
            else:
                return Action.MOVE_E   # straight toward opponent goal

        # --- Under pressure: decide pass type ---
        if own_pos[0] > DRIBBLE_ZONE_X:
            # In the attacking zone – try to shoot rather than retreat
            return Action.SHOOT
        elif own_pos[0] > -0.1:
            # Mid-field: long pass to most advanced teammate
            return Action.LONG_PASS
        else:
            # Own half: safe short pass
            return Action.SHORT_PASS

    def _support_action(self, obs: np.ndarray, ball_rel: np.ndarray) -> int:
        """Support players: make forward runs when team has ball; press when not."""
        own_pos = obs[2:4]
        ball_owned_teammate = obs[8]
        ball_owned_opponent = obs[9]

        if ball_owned_opponent > 0.5:
            # Opponent possesses ball → press toward ball
            return self._direction_toward(ball_rel)

        if ball_owned_teammate > 0.5:
            # Teammate has ball → make an overlapping forward run
            # Stay spread and ahead of the ball
            ball_x_approx = own_pos[0] + ball_rel[0]  # rough ball x in norm space
            if own_pos[0] < ball_x_approx + 0.05:
                # Behind or level with ball: sprint forward
                if own_pos[1] > 0.5:
                    return Action.MOVE_SE
                elif own_pos[1] < -0.5:
                    return Action.MOVE_NE
                return Action.MOVE_E
            else:
                # Already ahead: spread wide to create channel
                if own_pos[1] > 0.0:
                    return Action.MOVE_N
                else:
                    return Action.MOVE_S

        # Ball is free → chase it
        return self._direction_toward(ball_rel)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _direction_toward(self, target_rel: np.ndarray) -> int:
        """Return the 8-directional movement action closest to target_rel."""
        angle = np.arctan2(target_rel[1], target_rel[0])
        idx = int(round(angle / (np.pi / 4))) % 8
        direction_map = [
            Action.MOVE_E, Action.MOVE_NE, Action.MOVE_N, Action.MOVE_NW,
            Action.MOVE_W, Action.MOVE_SW, Action.MOVE_S, Action.MOVE_SE,
        ]
        return direction_map[idx]
