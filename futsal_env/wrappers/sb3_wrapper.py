"""Convenience function to create SB3-ready vectorized environment."""

from __future__ import annotations

import supersuit as ss

from futsal_env.env.config import GameConfig
from futsal_env.env.futsal_env import FutsalEnv
from futsal_env.opponents.base_opponent import BaseOpponent
from futsal_env.opponents.random_opponent import RandomOpponent
from futsal_env.wrappers.single_team_wrapper import SingleTeamWrapper


def make_sb3_env(
    config: GameConfig | None = None,
    team: int = 0,
    opponent: BaseOpponent | str | None = None,
    num_envs: int = 8,
    num_cpus: int = 1,
):
    """Create an SB3-compatible vectorized environment.

    This wraps the futsal env with SingleTeamWrapper (5 agents),
    then uses SuperSuit to create a vectorized env suitable for SB3.

    Args:
        config: Game configuration. Uses defaults if None.
        team: Which team to control (0 or 1).
        opponent: Opponent policy. Can be a BaseOpponent instance, or
            "random" / "rule_based" string shortcut.
        num_envs: Number of parallel environments.
        num_cpus: Number of CPUs for parallel envs.

    Returns:
        A vectorized environment compatible with Stable Baselines3.
    """
    opponent_policy = _resolve_opponent(opponent)

    def make_env():
        env = FutsalEnv(config=config)
        env = SingleTeamWrapper(env=env, team=team, opponent=opponent_policy)
        return env

    env = make_env()
    env.reset()
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(
        env,
        num_envs,
        num_cpus=num_cpus,
        base_class="stable_baselines3",
    )
    return env


def _resolve_opponent(opponent) -> BaseOpponent:
    """Resolve opponent from string or instance."""
    if opponent is None or opponent == "random":
        return RandomOpponent()
    elif opponent == "rule_based":
        from futsal_env.opponents.rule_based_opponent import RuleBasedOpponent
        return RuleBasedOpponent()
    elif isinstance(opponent, str):
        # Treat as model path
        from futsal_env.opponents.model_opponent import ModelOpponent
        return ModelOpponent(opponent)
    elif isinstance(opponent, BaseOpponent):
        return opponent
    else:
        raise ValueError(f"Unknown opponent type: {opponent}")
