#!/usr/bin/env python3
"""Launch the web viewer to watch AI play or play as human.

Usage:
    python scripts/watch.py
    python scripts/watch.py --model-a models/ppo_v1.zip --model-b models/ppo_v2.zip
    python scripts/watch.py --port 8080
"""

import argparse
import webbrowser

import uvicorn

from futsal_env.server.app import create_app


def main():
    parser = argparse.ArgumentParser(description="Launch Futsal RL Viewer")
    parser.add_argument("--model-a", type=str, default=None,
                        help="Path to Team A model .zip")
    parser.add_argument("--model-b", type=str, default=None,
                        help="Path to Team B model .zip")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true",
                        help="Don't auto-open browser")
    args = parser.parse_args()

    app = create_app(model_a=args.model_a, model_b=args.model_b)

    if not args.no_browser:
        webbrowser.open(f"http://{args.host}:{args.port}")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
