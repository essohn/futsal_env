"""Random opponent that samples uniformly from action space."""

from __future__ import annotations

import numpy as np

from futsal_env.env.actions import NUM_ACTIONS
from futsal_env.opponents.base_opponent import BaseOpponent


class RandomOpponent(BaseOpponent):
    """Opponent that takes random actions."""

    def __init__(self, seed: int | None = None):
        self._rng = np.random.default_rng(seed)

    def get_actions(self, observations: dict[str, np.ndarray]) -> dict[str, int]:
        return {
            agent: int(self._rng.integers(NUM_ACTIONS))
            for agent in observations
        }
