#!/usr/bin/env python3
"""Run a tournament between trained models.

Usage:
    python scripts/tournament.py --models-dir ./submissions/
    python scripts/tournament.py --models-dir ./submissions/ --format elimination
    python scripts/tournament.py --models model1.zip model2.zip model3.zip
"""

import argparse
from pathlib import Path

from futsal_env.env.config import GameConfig
from futsal_env.tournament import Tournament


def main():
    parser = argparse.ArgumentParser(description="Run a Futsal tournament")
    parser.add_argument("--models-dir", type=str, default=None,
                        help="Directory containing model .zip files")
    parser.add_argument("--models", nargs="+", type=str, default=None,
                        help="List of model .zip file paths")
    parser.add_argument("--format", type=str, default="round_robin",
                        choices=["round_robin", "elimination"],
                        help="Tournament format")
    parser.add_argument("--games", type=int, default=3,
                        help="Games per match")
    parser.add_argument("--output", type=str, default="tournament_results.json",
                        help="Output file for results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Collect model paths
    model_paths = []
    if args.models_dir:
        model_dir = Path(args.models_dir)
        model_paths = sorted(model_dir.glob("*.zip"))
        if not model_paths:
            print(f"No .zip files found in {model_dir}")
            return
    elif args.models:
        model_paths = [Path(m) for m in args.models]
    else:
        print("Provide --models-dir or --models")
        return

    print(f"Models: {[p.stem for p in model_paths]}")
    print(f"Format: {args.format}")
    print()

    tournament = Tournament(
        model_paths=model_paths,
        games_per_match=args.games,
        seed=args.seed,
    )

    if args.format == "round_robin":
        leaderboard = tournament.run_round_robin()
    else:
        leaderboard = tournament.run_single_elimination()

    # Save results
    leaderboard.save(args.output)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
