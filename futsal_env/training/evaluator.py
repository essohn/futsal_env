"""Evaluate a trained model against an opponent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from futsal_env.env.config import GameConfig
from futsal_env.env.futsal_env import FutsalEnv
from futsal_env.opponents import ModelOpponent, RandomOpponent, RuleBasedOpponent
from futsal_env.wrappers import SingleTeamWrapper


def evaluate_model(
    model_path: str | Path,
    opponent: str = "rule_based",
    episodes: int = 10,
    seed: int = 42,
    config: GameConfig | None = None,
    deterministic: bool = True,
) -> dict:
    """Run evaluation games and return aggregate stats."""
    if opponent == "random":
        opp = RandomOpponent()
    elif opponent == "rule_based":
        opp = RuleBasedOpponent()
    else:
        opp = ModelOpponent(opponent)

    env = FutsalEnv(config=config or GameConfig())
    env = SingleTeamWrapper(env=env, team=0, opponent=opp)
    model = PPO.load(str(model_path))

    wins = losses = draws = 0
    goals_for = goals_against = 0
    per_episode = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        while env.agents:
            actions = {}
            for a, ob in obs.items():
                action, _ = model.predict(ob, deterministic=deterministic)
                actions[a] = int(action)
            obs, _, _, _, infos = env.step(actions)

        score = list(infos.values())[0]["score"] if infos else [0, 0]
        gf, ga = int(score[0]), int(score[1])
        goals_for += gf
        goals_against += ga

        if gf > ga:
            wins += 1
            result = "W"
        elif gf < ga:
            losses += 1
            result = "L"
        else:
            draws += 1
            result = "D"
        per_episode.append({"episode": ep, "score_for": gf, "score_against": ga, "result": result})

    return {
        "opponent": opponent,
        "episodes": episodes,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "goals_for": goals_for,
        "goals_against": goals_against,
        "goal_diff": goals_for - goals_against,
        "win_rate": wins / episodes,
        "per_episode": per_episode,
    }
