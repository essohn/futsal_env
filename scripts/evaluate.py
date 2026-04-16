#!/usr/bin/env python3
"""Evaluate a trained model against an opponent.

Usage:
    python scripts/evaluate.py --model models/ppo_futsal.zip --opponent rule_based --episodes 10
"""

import argparse

import numpy as np
from stable_baselines3 import PPO

from futsal_env.env.config import GameConfig
from futsal_env.env.futsal_env import FutsalEnv
from futsal_env.opponents import RandomOpponent, RuleBasedOpponent, ModelOpponent
from futsal_env.wrappers import SingleTeamWrapper


def main():
    parser = argparse.ArgumentParser(description="Evaluate a futsal agent")
    parser.add_argument("--model", type=str, required=True, help="Path to model .zip")
    parser.add_argument("--opponent", type=str, default="rule_based",
                        help="Opponent: 'random', 'rule_based', or path to model .zip")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes to run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Resolve opponent
    if args.opponent == "random":
        opponent = RandomOpponent()
    elif args.opponent == "rule_based":
        opponent = RuleBasedOpponent()
    else:
        opponent = ModelOpponent(args.opponent)

    # Create env
    env = FutsalEnv()
    env = SingleTeamWrapper(env=env, team=0, opponent=opponent)

    # Load model
    model = PPO.load(args.model)

    wins, losses, draws = 0, 0, 0
    total_goals_for, total_goals_against = 0, 0

    for ep in range(args.episodes):
        obs, infos = env.reset(seed=args.seed + ep)
        done = False

        while env.agents:
            actions = {}
            for agent, ob in obs.items():
                action, _ = model.predict(ob, deterministic=True)
                actions[agent] = int(action)
            obs, rewards, terms, truncs, infos = env.step(actions)

        # Get final score from last info
        score = list(infos.values())[0]["score"] if infos else [0, 0]
        gf, ga = score[0], score[1]
        total_goals_for += gf
        total_goals_against += ga

        if gf > ga:
            wins += 1
            result = "WIN"
        elif gf < ga:
            losses += 1
            result = "LOSS"
        else:
            draws += 1
            result = "DRAW"

        print(f"Episode {ep+1}: {result} ({gf}-{ga})")

    print(f"\n{'='*40}")
    print(f"Results: {wins}W {draws}D {losses}L")
    print(f"Goals: {total_goals_for} for, {total_goals_against} against")
    print(f"Win rate: {wins/args.episodes*100:.1f}%")


if __name__ == "__main__":
    main()
