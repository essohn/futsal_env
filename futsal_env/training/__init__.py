"""Student-friendly training workflow with YAML configs."""
from futsal_env.training.trainer import train_from_config, TrainingRun
from futsal_env.training.config import ExperimentConfig, load_config, save_config
