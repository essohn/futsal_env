"""Tournament orchestrator — round-robin and single elimination."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

from futsal_env.env.config import GameConfig
from futsal_env.tournament.leaderboard import Leaderboard
from futsal_env.tournament.match import MatchResult, run_match


class Tournament:
    """Run a tournament between multiple models."""

    def __init__(
        self,
        model_paths: list[str | Path],
        config: GameConfig | None = None,
        games_per_match: int = 3,
        seed: int = 42,
    ):
        self.model_paths = [str(p) for p in model_paths]
        self.config = config or GameConfig()
        self.games_per_match = games_per_match
        self.seed = seed
        self.leaderboard = Leaderboard()
        self.results: list[MatchResult] = []

    def run_round_robin(self, verbose: bool = True) -> Leaderboard:
        """Run a round-robin tournament (every team plays every other team)."""
        matchups = list(combinations(self.model_paths, 2))
        total = len(matchups)

        if verbose:
            print(f"Round Robin: {len(self.model_paths)} teams, {total} matches")
            print(f"Games per match: {self.games_per_match}")
            print()

        for i, (model_a, model_b) in enumerate(matchups, 1):
            if verbose:
                name_a = Path(model_a).stem
                name_b = Path(model_b).stem
                print(f"Match {i}/{total}: {name_a} vs {name_b} ...", end=" ", flush=True)

            result = run_match(
                model_a,
                model_b,
                config=self.config,
                num_games=self.games_per_match,
                seed=self.seed + i * 100,
            )
            self.results.append(result)
            self.leaderboard.record_match(result)

            if verbose:
                scores_str = ", ".join(f"{s[0]}-{s[1]}" for s in result.scores)
                winner = result.winner or "draw"
                print(f"[{scores_str}] Winner: {winner}")

        if verbose:
            print()
            self.leaderboard.print_leaderboard()

        return self.leaderboard

    def run_single_elimination(self, verbose: bool = True) -> Leaderboard:
        """Run a single-elimination bracket tournament."""
        participants = list(self.model_paths)

        # Pad to power of 2 with byes
        n = 1
        while n < len(participants):
            n *= 2

        round_num = 1

        while len(participants) > 1:
            if verbose:
                print(f"\n--- Round {round_num} ({len(participants)} teams) ---")

            next_round = []
            for i in range(0, len(participants), 2):
                if i + 1 >= len(participants):
                    # Bye
                    next_round.append(participants[i])
                    if verbose:
                        print(f"  {Path(participants[i]).stem}: BYE")
                    continue

                model_a = participants[i]
                model_b = participants[i + 1]

                if verbose:
                    print(f"  {Path(model_a).stem} vs {Path(model_b).stem} ...", end=" ", flush=True)

                result = run_match(
                    model_a,
                    model_b,
                    config=self.config,
                    num_games=self.games_per_match,
                    seed=self.seed + round_num * 1000 + i,
                )
                self.results.append(result)
                self.leaderboard.record_match(result)

                if result.winner == 'b':
                    next_round.append(model_b)
                else:
                    next_round.append(model_a)  # A wins or draw → A advances

                if verbose:
                    scores_str = ", ".join(f"{s[0]}-{s[1]}" for s in result.scores)
                    winner_name = Path(next_round[-1]).stem
                    print(f"[{scores_str}] → {winner_name}")

            participants = next_round
            round_num += 1

        if verbose:
            print(f"\nChampion: {Path(participants[0]).stem}")
            print()
            self.leaderboard.print_leaderboard()

        return self.leaderboard
