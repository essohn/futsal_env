"""Futsal 5v5 Reinforcement Learning Environment."""

from futsal_env.env.futsal_env import FutsalEnv


def parallel_env(**kwargs):
    """Create a FutsalEnv instance (PettingZoo parallel API)."""
    return FutsalEnv(**kwargs)


def env(**kwargs):
    """Alias for parallel_env."""
    return parallel_env(**kwargs)
