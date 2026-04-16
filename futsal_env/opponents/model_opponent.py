"""Opponent that uses a saved SB3 model for inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from futsal_env.opponents.base_opponent import BaseOpponent


class ModelOpponent(BaseOpponent):
    """Load a saved Stable Baselines3 model and use it as opponent.

    The model should have been trained with the same observation space.
    """

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self._model = None

    def _load_model(self):
        if self._model is None:
            from stable_baselines3 import PPO
            self._model = PPO.load(self.model_path)

    def get_actions(self, observations: dict[str, np.ndarray]) -> dict[str, int]:
        self._load_model()
        actions = {}
        for agent, obs in observations.items():
            action, _ = self._model.predict(obs, deterministic=True)
            actions[agent] = int(action)
        return actions
