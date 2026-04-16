"""Rule-based opponent with simple chase-ball heuristic."""

from __future__ import annotations

import numpy as np

from futsal_env.env.actions import Action, NUM_ACTIONS
from futsal_env.opponents.base_opponent import BaseOpponent


class RuleBasedOpponent(BaseOpponent):
    """Simple heuristic opponent:
    - Nearest player to ball chases it
    - If close to ball, shoots or passes
    - Others maintain formation relative to ball
    - First player (goalkeeper) stays near own goal
    """

    def get_actions(self, observations: dict[str, np.ndarray]) -> dict[str, int]:
        actions = {}
        agents = list(observations.keys())

        if not agents:
            return actions

        # Find who is closest to ball (using ball_rel from obs)
        ball_dists = {}
        for agent in agents:
            obs = observations[agent]
            ball_rel = obs[4:6]  # ball relative position (indices 4,5)
            ball_dists[agent] = np.linalg.norm(ball_rel)

        nearest = min(ball_dists, key=ball_dists.get)

        for i, agent in enumerate(agents):
            obs = observations[agent]
            ball_rel = obs[4:6]
            ball_dist = ball_dists[agent]

            if i == 0:
                # Goalkeeper: move toward ball Y position, stay back
                actions[agent] = self._goalkeeper_action(obs)
            elif agent == nearest:
                # Chase ball and kick if close
                actions[agent] = self._chaser_action(obs, ball_rel, ball_dist)
            else:
                # Support: position relative to ball
                actions[agent] = self._support_action(obs, ball_rel)

        return actions

    def _goalkeeper_action(self, obs: np.ndarray) -> int:
        """Stay near goal, move vertically to track ball."""
        ball_rel = obs[4:6]
        own_pos = obs[2:4]  # normalized position

        # Stay back (own_pos[0] should be negative = near own goal)
        if own_pos[0] > -0.5:
            return Action.MOVE_W

        # Track ball vertically
        if ball_rel[1] > 0.5:
            return Action.MOVE_N
        elif ball_rel[1] < -0.5:
            return Action.MOVE_S
        return Action.IDLE

    def _chaser_action(self, obs: np.ndarray, ball_rel: np.ndarray, ball_dist: float) -> int:
        """Chase ball, kick if close enough.

        ball_dist is in normalized units. kick_range = 1.0m = 0.05 normalized.
        """
        # Only kick if truly within kick range (with small margin)
        if ball_dist < 0.045:
            own_pos = obs[2:4]
            if own_pos[0] > 0.3:  # In attacking half → shoot
                return Action.SHOOT
            elif own_pos[0] > -0.2:  # Mid → long pass forward
                return Action.LONG_PASS
            else:  # In own half → short pass
                return Action.SHORT_PASS

        # Otherwise move toward ball
        return self._direction_toward(ball_rel)

    def _support_action(self, obs: np.ndarray, ball_rel: np.ndarray) -> int:
        """Move to support position."""
        own_pos = obs[2:4]

        # Move forward if behind ball, stay spread
        if ball_rel[0] > 0.3:
            return Action.MOVE_E
        elif ball_rel[0] < -0.3:
            return Action.MOVE_W

        # Move toward center if too wide
        if own_pos[1] > 0.5:
            return Action.MOVE_S
        elif own_pos[1] < -0.5:
            return Action.MOVE_N

        return Action.IDLE

    def _direction_toward(self, target_rel: np.ndarray) -> int:
        """Get the discrete direction action toward a relative target."""
        angle = np.arctan2(target_rel[1], target_rel[0])
        # Map angle to 8 directions
        idx = int(round(angle / (np.pi / 4))) % 8
        # Mapping: 0=E, 1=NE, 2=N, 3=NW, 4=W, 5=SW, 6=S, 7=SE
        direction_map = [
            Action.MOVE_E, Action.MOVE_NE, Action.MOVE_N, Action.MOVE_NW,
            Action.MOVE_W, Action.MOVE_SW, Action.MOVE_S, Action.MOVE_SE,
        ]
        return direction_map[idx]
