"""Leaderboard with Elo rating system."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from futsal_env.tournament.match import MatchResult


@dataclass
class PlayerStats:
    name: str
    elo: float = 1000.0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    goals_for: int = 0
    goals_against: int = 0

    @property
    def matches_played(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def goal_diff(self) -> int:
        return self.goals_for - self.goals_against

    @property
    def points(self) -> int:
        return self.wins * 3 + self.draws * 1


class Leaderboard:
    """Tracks tournament results and computes Elo ratings."""

    def __init__(self, k_factor: float = 32.0):
        self.stats: dict[str, PlayerStats] = {}
        self.k_factor = k_factor
        self.match_history: list[dict] = []

    def _ensure_player(self, name: str) -> PlayerStats:
        if name not in self.stats:
            self.stats[name] = PlayerStats(name=name)
        return self.stats[name]

    def record_match(self, result: MatchResult) -> None:
        """Record a match result and update Elo ratings."""
        a = self._ensure_player(result.model_a)
        b = self._ensure_player(result.model_b)

        # Update goals
        a.goals_for += result.total_goals_a
        a.goals_against += result.total_goals_b
        b.goals_for += result.total_goals_b
        b.goals_against += result.total_goals_a

        # Update W/D/L
        if result.winner == 'a':
            a.wins += 1
            b.losses += 1
            score_a = 1.0
        elif result.winner == 'b':
            a.losses += 1
            b.wins += 1
            score_a = 0.0
        else:
            a.draws += 1
            b.draws += 1
            score_a = 0.5

        # Elo update
        expected_a = 1.0 / (1.0 + 10.0 ** ((b.elo - a.elo) / 400.0))
        expected_b = 1.0 - expected_a

        a.elo += self.k_factor * (score_a - expected_a)
        b.elo += self.k_factor * ((1.0 - score_a) - expected_b)

        # History
        self.match_history.append({
            'model_a': result.model_a,
            'model_b': result.model_b,
            'scores': result.scores,
            'winner': result.winner,
        })

    def get_rankings(self) -> list[PlayerStats]:
        """Return players sorted by Elo (descending)."""
        return sorted(self.stats.values(), key=lambda s: s.elo, reverse=True)

    def print_leaderboard(self) -> str:
        """Print a formatted leaderboard table."""
        rankings = self.get_rankings()
        lines = []
        header = f"{'Rank':<5} {'Model':<30} {'Elo':>6} {'W':>3} {'D':>3} {'L':>3} {'GF':>4} {'GA':>4} {'GD':>4} {'Pts':>4}"
        lines.append(header)
        lines.append('=' * len(header))

        for i, s in enumerate(rankings, 1):
            name = Path(s.name).stem if '/' in s.name else s.name
            line = f"{i:<5} {name:<30} {s.elo:>6.0f} {s.wins:>3} {s.draws:>3} {s.losses:>3} {s.goals_for:>4} {s.goals_against:>4} {s.goal_diff:>+4} {s.points:>4}"
            lines.append(line)

        table = '\n'.join(lines)
        print(table)
        return table

    def save(self, path: str | Path) -> None:
        """Save leaderboard to JSON."""
        data = {
            'rankings': [
                {
                    'name': s.name,
                    'elo': s.elo,
                    'wins': s.wins,
                    'draws': s.draws,
                    'losses': s.losses,
                    'goals_for': s.goals_for,
                    'goals_against': s.goals_against,
                }
                for s in self.get_rankings()
            ],
            'matches': self.match_history,
        }
        Path(path).write_text(json.dumps(data, indent=2))

    def load(self, path: str | Path) -> None:
        """Load leaderboard from JSON."""
        data = json.loads(Path(path).read_text())
        for r in data['rankings']:
            s = self._ensure_player(r['name'])
            s.elo = r['elo']
            s.wins = r['wins']
            s.draws = r['draws']
            s.losses = r['losses']
            s.goals_for = r['goals_for']
            s.goals_against = r['goals_against']
        self.match_history = data.get('matches', [])
