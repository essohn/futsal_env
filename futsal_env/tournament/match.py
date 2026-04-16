"""Single match runner for tournament play."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from futsal_env.env.config import GameConfig
from futsal_env.env.futsal_env import FutsalEnv
from futsal_env.opponents import BaseOpponent, ModelOpponent, RuleBasedOpponent


@dataclass
class MatchResult:
    model_a: str
    model_b: str
    scores: list[tuple[int, int]]  # Per-game scores (team_a, team_b)
    winner: str | None = None  # 'a', 'b', or None (draw)

    @property
    def total_goals_a(self) -> int:
        return sum(s[0] for s in self.scores)

    @property
    def total_goals_b(self) -> int:
        return sum(s[1] for s in self.scores)

    @property
    def wins_a(self) -> int:
        return sum(1 for s in self.scores if s[0] > s[1])

    @property
    def wins_b(self) -> int:
        return sum(1 for s in self.scores if s[1] > s[0])

    @property
    def draws(self) -> int:
        return sum(1 for s in self.scores if s[0] == s[1])


def run_match(
    model_a_path: str | Path,
    model_b_path: str | Path,
    config: GameConfig | None = None,
    num_games: int = 3,
    seed: int = 42,
) -> MatchResult:
    """Run a match between two models.

    Plays num_games, alternating sides (home/away) each game.
    """
    config = config or GameConfig()
    scores = []

    for game_idx in range(num_games):
        # Alternate sides
        swap = game_idx % 2 == 1
        if swap:
            policy_a = _load_policy(model_b_path)
            policy_b = _load_policy(model_a_path)
        else:
            policy_a = _load_policy(model_a_path)
            policy_b = _load_policy(model_b_path)

        score = _play_game(policy_a, policy_b, config, seed=seed + game_idx)

        if swap:
            score = (score[1], score[0])  # Swap back
        scores.append(score)

    result = MatchResult(
        model_a=str(model_a_path),
        model_b=str(model_b_path),
        scores=scores,
    )

    # Determine winner by total goals
    if result.total_goals_a > result.total_goals_b:
        result.winner = 'a'
    elif result.total_goals_b > result.total_goals_a:
        result.winner = 'b'

    return result


def _play_game(
    policy_a: BaseOpponent,
    policy_b: BaseOpponent,
    config: GameConfig,
    seed: int,
) -> tuple[int, int]:
    """Play a single game, return (score_a, score_b)."""
    env = FutsalEnv(config=config)
    n = config.num_players_per_team
    agents_a = [f"player_{i}" for i in range(n)]
    agents_b = [f"player_{i}" for i in range(n, 2 * n)]

    obs, _ = env.reset(seed=seed)

    while env.agents:
        obs_a = {a: obs[a] for a in agents_a}
        obs_b = {a: obs[a] for a in agents_b}

        actions_a = policy_a.get_actions(obs_a)
        actions_b = policy_b.get_actions(obs_b)
        actions = {**actions_a, **actions_b}

        obs, rewards, terms, truncs, infos = env.step(actions)

    state = env.state()
    return (int(state.score[0]), int(state.score[1]))


def _load_policy(model_path: str | Path) -> BaseOpponent:
    """Load policy from path. Falls back to RuleBasedOpponent."""
    path = Path(model_path)
    if path.suffix == '.zip' and path.exists():
        return ModelOpponent(path)
    elif str(model_path) == 'rule_based':
        return RuleBasedOpponent()
    elif path.exists():
        return ModelOpponent(path)
    return RuleBasedOpponent()
