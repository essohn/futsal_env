"""Abstract base class for opponent policies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseOpponent(ABC):
    """Interface for opponent policies used in SingleTeamWrapper."""

    @abstractmethod
    def get_actions(self, observations: dict[str, np.ndarray]) -> dict[str, int]:
        """Given observations for opponent agents, return actions.

        Args:
            observations: Dict mapping agent name to observation array.

        Returns:
            Dict mapping agent name to action integer.
        """
        ...

    def reset(self) -> None:
        """Called when the environment resets. Override if stateful."""
        pass
