"""Training runner that uses ExperimentConfig."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from futsal_env.env.config import GameConfig
from futsal_env.training.config import ExperimentConfig, save_config
from futsal_env.wrappers import make_sb3_env

ACTIVATIONS = {"Tanh": torch.nn.Tanh, "ReLU": torch.nn.ReLU, "ELU": torch.nn.ELU}


class TrainingRun:
    """Manages a single training experiment with its outputs."""

    def __init__(self, config: ExperimentConfig, base_dir: str | Path = "runs"):
        self.config = config
        self.base_dir = Path(base_dir)
        self.run_dir = self.base_dir / config.experiment_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.checkpoints_dir.mkdir(exist_ok=True)

        self.logs_dir = self.run_dir / "logs"
        self.logs_dir.mkdir(exist_ok=True)

        self.metrics_file = self.run_dir / "metrics.json"
        self.final_model_path = self.run_dir / "model.zip"

    def save_config(self):
        save_config(self.config, self.run_dir / "config.yaml")

    def save_metrics(self, metrics: dict):
        self.metrics_file.write_text(json.dumps(metrics, indent=2))

    def load_metrics(self) -> dict:
        if self.metrics_file.exists():
            return json.loads(self.metrics_file.read_text())
        return {}


def _build_policy_kwargs(net_cfg) -> dict:
    """Build SB3 policy_kwargs from NetworkConfig."""
    activation_fn = ACTIVATIONS.get(net_cfg.activation, torch.nn.Tanh)
    if net_cfg.shared_backbone:
        net_arch = list(net_cfg.hidden_sizes)
    else:
        net_arch = dict(pi=list(net_cfg.hidden_sizes), vf=list(net_cfg.hidden_sizes))
    return dict(activation_fn=activation_fn, net_arch=net_arch)


def _build_algorithm(config: ExperimentConfig, env, tb_log: str | None = None):
    """Create an SB3 algorithm instance based on config."""
    import random
    # SuperSuit's ConcatVecEnv doesn't support env.seed(); set global seeds instead
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    alg_name = config.algorithm.name.upper()
    policy_kwargs = _build_policy_kwargs(config.network)

    common = dict(
        policy=config.network.policy,
        env=env,
        verbose=1,
        learning_rate=config.algorithm.learning_rate,
        gamma=config.algorithm.gamma,
        tensorboard_log=tb_log,
        policy_kwargs=policy_kwargs,
    )

    if alg_name == "PPO":
        return PPO(
            n_steps=config.algorithm.n_steps,
            batch_size=config.algorithm.batch_size,
            n_epochs=config.algorithm.n_epochs,
            gae_lambda=config.algorithm.gae_lambda,
            clip_range=config.algorithm.clip_range,
            ent_coef=config.algorithm.ent_coef,
            vf_coef=config.algorithm.vf_coef,
            max_grad_norm=config.algorithm.max_grad_norm,
            **common,
        )
    elif alg_name == "A2C":
        return A2C(
            n_steps=config.algorithm.n_steps,
            gae_lambda=config.algorithm.gae_lambda,
            ent_coef=config.algorithm.ent_coef,
            vf_coef=config.algorithm.vf_coef,
            max_grad_norm=config.algorithm.max_grad_norm,
            **common,
        )
    else:
        raise ValueError(f"Unknown algorithm: {alg_name}. Supported: PPO, A2C")


class ProgressCallback(BaseCallback):
    """Log training progress to metrics.json."""

    def __init__(self, run: TrainingRun, stage_name: str):
        super().__init__()
        self.run = run
        self.stage_name = stage_name
        self.history: list[dict] = []
        self.start_time = time.time()

    def _on_step(self) -> bool:
        if self.n_calls % 10000 == 0:
            elapsed = time.time() - self.start_time
            entry = {
                "stage": self.stage_name,
                "step": int(self.num_timesteps),
                "elapsed_seconds": elapsed,
            }
            # Try to get recent episode rewards from ep_info_buffer
            if hasattr(self.model, "ep_info_buffer") and len(self.model.ep_info_buffer) > 0:
                rewards = [ep["r"] for ep in self.model.ep_info_buffer]
                entry["ep_reward_mean"] = float(np.mean(rewards))
                entry["ep_reward_max"] = float(np.max(rewards))
            self.history.append(entry)
            # Persist periodically
            existing = self.run.load_metrics()
            existing.setdefault("training_progress", []).extend(self.history)
            self.run.save_metrics(existing)
            self.history = []
        return True


def train_from_config(
    config: ExperimentConfig,
    base_dir: str | Path = "runs",
    resume_from: str | Path | None = None,
) -> TrainingRun:
    """Train an agent from an experiment configuration.

    Runs the full curriculum defined in config.curriculum. Each stage trains
    against the specified opponent for the specified number of timesteps.
    The final model is saved to runs/{name}/model.zip.
    """
    run = TrainingRun(config, base_dir=base_dir)
    run.save_config()

    print(f"\n{'='*60}")
    print(f"Experiment: {config.experiment_name}")
    print(f"Algorithm: {config.algorithm.name}")
    print(f"Network: {config.network.hidden_sizes} ({config.network.activation})")
    print(f"Seed: {config.seed}")
    print(f"Output: {run.run_dir}")
    print(f"{'='*60}\n")

    game_config = GameConfig(max_steps=config.env.max_steps)
    model = None
    overall_metrics = {"experiment_name": config.experiment_name, "stages": []}

    for stage_idx, stage in enumerate(config.curriculum):
        print(f"\n--- Stage {stage_idx+1}/{len(config.curriculum)}: {stage.name} ---")
        print(f"Opponent: {stage.opponent}, Timesteps: {stage.timesteps:,}")

        # Build env for this stage
        env = make_sb3_env(
            config=game_config,
            team=config.env.team,
            opponent=stage.opponent,
            num_envs=config.env.num_envs,
            num_cpus=config.env.num_cpus,
        )

        # Build or reuse model
        if model is None:
            if resume_from:
                print(f"Resuming from {resume_from}")
                model = PPO.load(str(resume_from), env=env)
            else:
                # Only use tensorboard logging if tensorboard is available
                try:
                    import tensorboard  # noqa: F401
                    tb_log = str(run.logs_dir)
                except ImportError:
                    tb_log = None
                model = _build_algorithm(config, env, tb_log=tb_log)
        else:
            model.set_env(env)

        # Callbacks
        checkpoint_cb = CheckpointCallback(
            save_freq=max(1, config.save_freq // config.env.num_envs),
            save_path=str(run.checkpoints_dir),
            name_prefix=f"{stage.name}",
        )
        progress_cb = ProgressCallback(run, stage.name)

        # Train
        start = time.time()
        model.learn(
            total_timesteps=stage.timesteps,
            callback=[checkpoint_cb, progress_cb],
            reset_num_timesteps=(stage_idx == 0),
            progress_bar=False,
        )
        elapsed = time.time() - start

        # Save stage snapshot
        stage_model_path = run.run_dir / f"stage_{stage_idx+1}_{stage.name}.zip"
        model.save(stage_model_path)

        overall_metrics["stages"].append({
            "name": stage.name,
            "opponent": stage.opponent,
            "timesteps": stage.timesteps,
            "elapsed_seconds": elapsed,
            "stage_model": str(stage_model_path),
        })
        run.save_metrics({**run.load_metrics(), **overall_metrics})

        print(f"Stage complete in {elapsed:.1f}s → {stage_model_path.name}")

    # Save final model
    model.save(run.final_model_path)
    print(f"\n✓ Final model: {run.final_model_path}")
    return run
