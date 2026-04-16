#!/usr/bin/env python3
"""Example training script for the Futsal environment.

Usage:
    python scripts/train.py --opponent random --timesteps 1000000
    python scripts/train.py --opponent rule_based --timesteps 2000000 --load models/ppo_v1.zip
    python scripts/train.py --opponent models/ppo_v2.zip --timesteps 5000000 --load models/ppo_v2.zip
"""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from futsal_env.env.config import GameConfig
from futsal_env.wrappers import make_sb3_env


def main():
    parser = argparse.ArgumentParser(description="Train a futsal agent")
    parser.add_argument("--opponent", type=str, default="random",
                        help="Opponent: 'random', 'rule_based', or path to model .zip")
    parser.add_argument("--timesteps", type=int, default=1_000_000,
                        help="Total training timesteps")
    parser.add_argument("--load", type=str, default=None,
                        help="Path to pretrained model to continue training")
    parser.add_argument("--save", type=str, default="models/ppo_futsal",
                        help="Path to save the trained model")
    parser.add_argument("--num-envs", type=int, default=8,
                        help="Number of parallel environments")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    # Create output directory
    save_dir = Path(args.save).parent
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training with opponent: {args.opponent}")
    print(f"Timesteps: {args.timesteps:,}")

    # Create training environment
    env = make_sb3_env(
        opponent=args.opponent,
        num_envs=args.num_envs,
    )

    # Create or load model
    if args.load:
        print(f"Loading model from {args.load}")
        model = PPO.load(args.load, env=env)
        model.learning_rate = args.lr
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=args.lr,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            seed=args.seed,
            tensorboard_log="logs/",
        )

    # Train
    model.learn(
        total_timesteps=args.timesteps,
        progress_bar=True,
    )

    # Save
    model.save(args.save)
    print(f"Model saved to {args.save}.zip")


if __name__ == "__main__":
    main()
