"""Unified CLI for training workflow.

Usage:
    python -m futsal_env.training.cli init <name>
    python -m futsal_env.training.cli train <name>
    python -m futsal_env.training.cli eval <name> [--opponent rule_based]
    python -m futsal_env.training.cli submit <name> [--author YOUR_NAME]
    python -m futsal_env.training.cli watch <name>
    python -m futsal_env.training.cli list
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from futsal_env.training.config import (
    ExperimentConfig,
    load_config,
    save_config,
    template_config,
)


CONFIGS_DIR = Path("configs")
RUNS_DIR = Path("runs")
SUBMISSIONS_DIR = Path("submissions")


def cmd_init(args):
    """Create a new experiment config from template."""
    name = args.name
    config_path = CONFIGS_DIR / f"{name}.yaml"
    if config_path.exists() and not args.force:
        print(f"Config already exists: {config_path}")
        print("Use --force to overwrite.")
        return 1

    cfg = template_config(name)
    save_config(cfg, config_path)
    print(f"✓ Created {config_path}")
    print(f"\nNext: edit {config_path} to customize, then run:")
    print(f"  python -m futsal_env.training.cli train {name}")
    return 0


def cmd_train(args):
    """Train from a config file."""
    from futsal_env.training.trainer import train_from_config

    config_path = _resolve_config(args.name)
    cfg = load_config(config_path)
    run = train_from_config(cfg, base_dir=RUNS_DIR, resume_from=args.resume)

    print(f"\nNext steps:")
    print(f"  python -m futsal_env.training.cli eval {cfg.experiment_name}")
    print(f"  python -m futsal_env.training.cli watch {cfg.experiment_name}")
    return 0


def cmd_eval(args):
    """Evaluate a trained model."""
    from futsal_env.training.evaluator import evaluate_model

    model_path = _resolve_model(args.name)
    cfg = _load_run_config(args.name)

    opponent = args.opponent or (cfg.eval_opponent if cfg else "rule_based")
    episodes = args.episodes or (cfg.eval_episodes if cfg else 10)

    print(f"\nEvaluating {args.name} vs {opponent} ({episodes} episodes)...")
    results = evaluate_model(
        model_path=model_path,
        opponent=opponent,
        episodes=episodes,
        seed=args.seed,
    )

    print(f"\n{'='*50}")
    print(f"Results: {results['wins']}W {results['draws']}D {results['losses']}L")
    print(f"Goals: {results['goals_for']} for / {results['goals_against']} against")
    print(f"Goal diff: {results['goal_diff']:+d}")
    print(f"Win rate: {results['win_rate']*100:.1f}%")
    print(f"{'='*50}")

    # Persist result alongside the run
    run_dir = RUNS_DIR / args.name
    if run_dir.exists():
        eval_file = run_dir / f"eval_{opponent.replace('/', '_').replace('.', '_')}.json"
        eval_file.write_text(json.dumps(results, indent=2))
        print(f"\nSaved: {eval_file}")
    return 0


def cmd_submit(args):
    """Package a trained model for submission."""
    model_path = _resolve_model(args.name)
    SUBMISSIONS_DIR.mkdir(exist_ok=True)

    # Copy model with author prefix
    author = args.author or "anonymous"
    submission_name = f"{author}__{args.name}.zip"
    dest = SUBMISSIONS_DIR / submission_name
    shutil.copy(model_path, dest)

    # Also copy a summary
    summary = {
        "author": author,
        "experiment_name": args.name,
        "model_path": str(dest),
    }
    run_dir = RUNS_DIR / args.name
    if run_dir.exists():
        config_file = run_dir / "config.yaml"
        if config_file.exists():
            summary["config"] = config_file.read_text()
        metrics_file = run_dir / "metrics.json"
        if metrics_file.exists():
            summary["metrics"] = json.loads(metrics_file.read_text())

    meta_path = SUBMISSIONS_DIR / f"{author}__{args.name}.json"
    meta_path.write_text(json.dumps(summary, indent=2, default=str))

    print(f"✓ Submitted: {dest}")
    print(f"  Metadata:   {meta_path}")
    return 0


def cmd_watch(args):
    """Launch web viewer with the specified model."""
    import webbrowser
    import uvicorn
    from futsal_env.server.app import create_app

    model_path = _resolve_model(args.name)
    # Pass via environment — simpler approach: just open the URL with params
    app = create_app()
    url = f"http://127.0.0.1:{args.port}/?model_a={model_path}"
    if not args.no_browser:
        webbrowser.open(url)
    print(f"Viewer: {url}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_list(args):
    """List all experiments and their status."""
    print("\n=== Configs ===")
    if CONFIGS_DIR.exists():
        for p in sorted(CONFIGS_DIR.glob("*.yaml")):
            print(f"  {p.stem}")

    print("\n=== Training Runs ===")
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir()):
            if d.is_dir():
                model_exists = (d / "model.zip").exists()
                status = "✓ trained" if model_exists else "  (in progress)"
                print(f"  {d.name:<30} {status}")

    print("\n=== Submissions ===")
    if SUBMISSIONS_DIR.exists():
        for p in sorted(SUBMISSIONS_DIR.glob("*.zip")):
            print(f"  {p.name}")
    return 0


def _resolve_config(name: str) -> Path:
    """Find config file by name."""
    candidates = [CONFIGS_DIR / f"{name}.yaml", Path(name), Path(f"{name}.yaml")]
    for p in candidates:
        if p.exists():
            return p
    print(f"Config not found: {name}", file=sys.stderr)
    print(f"Create one with: python -m futsal_env.training.cli init {name}", file=sys.stderr)
    sys.exit(1)


def _resolve_model(name: str) -> Path:
    """Find model file by experiment name."""
    candidates = [
        RUNS_DIR / name / "model.zip",
        Path(name),
        Path(f"{name}.zip"),
    ]
    for p in candidates:
        if p.exists():
            return p
    print(f"Model not found for: {name}", file=sys.stderr)
    print(f"Train one with: python -m futsal_env.training.cli train {name}", file=sys.stderr)
    sys.exit(1)


def _load_run_config(name: str) -> ExperimentConfig | None:
    """Load config from a run directory if it exists."""
    run_config = RUNS_DIR / name / "config.yaml"
    if run_config.exists():
        return load_config(run_config)
    return None


def main():
    parser = argparse.ArgumentParser(
        prog="futsal-train",
        description="Futsal RL training workflow CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Create a new experiment config")
    p_init.add_argument("name")
    p_init.add_argument("--force", action="store_true")

    p_train = sub.add_parser("train", help="Train from config")
    p_train.add_argument("name")
    p_train.add_argument("--resume", type=str, default=None)

    p_eval = sub.add_parser("eval", help="Evaluate a trained model")
    p_eval.add_argument("name")
    p_eval.add_argument("--opponent", type=str, default=None)
    p_eval.add_argument("--episodes", type=int, default=None)
    p_eval.add_argument("--seed", type=int, default=42)

    p_submit = sub.add_parser("submit", help="Package model for submission")
    p_submit.add_argument("name")
    p_submit.add_argument("--author", type=str, default=None)

    p_watch = sub.add_parser("watch", help="Launch web viewer")
    p_watch.add_argument("name")
    p_watch.add_argument("--host", type=str, default="127.0.0.1")
    p_watch.add_argument("--port", type=int, default=8000)
    p_watch.add_argument("--no-browser", action="store_true")

    p_list = sub.add_parser("list", help="List experiments")

    args = parser.parse_args()

    handlers = {
        "init": cmd_init,
        "train": cmd_train,
        "eval": cmd_eval,
        "submit": cmd_submit,
        "watch": cmd_watch,
        "list": cmd_list,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
