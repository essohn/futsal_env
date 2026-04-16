"""Experiment configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AlgorithmConfig:
    name: str = "PPO"  # "PPO", "A2C", "DQN", "SAC"
    learning_rate: float = 3e-4
    gamma: float = 0.99
    n_steps: int = 2048
    batch_size: int = 256
    n_epochs: int = 10
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5


@dataclass
class NetworkConfig:
    # "MlpPolicy" is standard. "CnnPolicy" only if obs is image.
    policy: str = "MlpPolicy"
    # net_arch: hidden layer sizes for policy/value networks
    # Can be [64, 64] (shared) or dict like {"pi": [128, 128], "vf": [128, 128]}
    hidden_sizes: list[int] = field(default_factory=lambda: [128, 128])
    activation: str = "Tanh"  # "Tanh" or "ReLU"
    shared_backbone: bool = True  # If False, separate pi/vf networks


@dataclass
class EnvConfig:
    num_envs: int = 8
    num_cpus: int = 1
    team: int = 0
    max_steps: int = 3000


@dataclass
class CurriculumStage:
    name: str
    opponent: str  # "random", "rule_based", or path to model .zip
    timesteps: int


@dataclass
class ExperimentConfig:
    experiment_name: str = "my_agent"
    seed: int = 42
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    curriculum: list[CurriculumStage] = field(default_factory=lambda: [
        CurriculumStage(name="warmup", opponent="random", timesteps=200_000),
        CurriculumStage(name="tactics", opponent="rule_based", timesteps=500_000),
    ])
    # Evaluation
    eval_opponent: str = "rule_based"
    eval_episodes: int = 10
    save_freq: int = 100_000  # Save checkpoint every N steps
    description: str = ""  # Free-form notes


def load_config(path: str | Path) -> ExperimentConfig:
    """Load config from YAML file."""
    path = Path(path)
    with path.open() as f:
        data = yaml.safe_load(f)
    return _from_dict(data)


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    """Save config to YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(asdict(config), f, sort_keys=False, allow_unicode=True)


def _from_dict(data: dict) -> ExperimentConfig:
    """Convert dict to ExperimentConfig, handling nested dataclasses."""
    cfg = ExperimentConfig(
        experiment_name=data.get("experiment_name", "my_agent"),
        seed=data.get("seed", 42),
        description=data.get("description", ""),
        eval_opponent=data.get("eval_opponent", "rule_based"),
        eval_episodes=data.get("eval_episodes", 10),
        save_freq=data.get("save_freq", 100_000),
    )
    if "algorithm" in data:
        cfg.algorithm = AlgorithmConfig(**data["algorithm"])
    if "network" in data:
        cfg.network = NetworkConfig(**data["network"])
    if "env" in data:
        cfg.env = EnvConfig(**data["env"])
    if "curriculum" in data:
        cfg.curriculum = [CurriculumStage(**s) for s in data["curriculum"]]
    return cfg


def template_config(name: str) -> ExperimentConfig:
    """Create a fresh template config."""
    return ExperimentConfig(
        experiment_name=name,
        description="Describe your approach here.",
    )
