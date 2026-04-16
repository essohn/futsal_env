"""Handle human keyboard input from WebSocket messages."""

from __future__ import annotations

import json

from futsal_env.env.actions import Action


class HumanInputHandler:
    """Converts keyboard state from WebSocket into game actions.

    Expected input message format:
    {"keys": {"w": true, "a": false, "s": false, "d": true, "space": false, "shift": false}}
    """

    def __init__(self):
        self._keys: dict[str, bool] = {}

    def update(self, message: str) -> None:
        """Update key state from a WebSocket message."""
        try:
            data = json.loads(message)
            if "keys" in data:
                self._keys = data["keys"]
        except (json.JSONDecodeError, TypeError):
            pass

    def get_action(self) -> int:
        """Convert current key state to an action."""
        w = self._keys.get("w", False) or self._keys.get("ArrowUp", False)
        s = self._keys.get("s", False) or self._keys.get("ArrowDown", False)
        a = self._keys.get("a", False) or self._keys.get("ArrowLeft", False)
        d = self._keys.get("d", False) or self._keys.get("ArrowRight", False)
        kick = self._keys.get(" ", False) or self._keys.get("space", False)
        sprint = self._keys.get("Shift", False) or self._keys.get("shift", False)

        # Kick actions take priority
        if kick:
            return Action.SHOOT

        # Sprint
        if sprint:
            return Action.SPRINT

        # Movement
        if w and d:
            return Action.MOVE_NE
        elif w and a:
            return Action.MOVE_NW
        elif s and d:
            return Action.MOVE_SE
        elif s and a:
            return Action.MOVE_SW
        elif w:
            return Action.MOVE_N
        elif s:
            return Action.MOVE_S
        elif d:
            return Action.MOVE_E
        elif a:
            return Action.MOVE_W

        return Action.IDLE
