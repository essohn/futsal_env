"""FastAPI application with WebSocket endpoints for game streaming."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from futsal_env.server.match_runner import MatchRunner

FRONTEND_DIR = Path(__file__).parent.parent.parent / "frontend"

app = FastAPI(title="Futsal RL Viewer")

# Serve static frontend files
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# Global match runner
_runner: MatchRunner | None = None


def get_runner() -> MatchRunner:
    global _runner
    if _runner is None:
        _runner = MatchRunner()
    return _runner


@app.get("/")
async def index():
    """Serve the main page."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text())
    return HTMLResponse("<h1>Futsal RL Viewer</h1><p>Frontend not found.</p>")


@app.websocket("/ws/watch")
async def watch_game(websocket: WebSocket):
    """WebSocket endpoint: stream a match for watching.

    Query params:
        model_a: path to team A model (optional, uses rule_based if missing)
        model_b: path to team B model (optional, uses rule_based if missing)
        speed: game speed multiplier (default 1.0)
    """
    await websocket.accept()
    runner = get_runner()

    model_a = websocket.query_params.get("model_a")
    model_b = websocket.query_params.get("model_b")
    speed = float(websocket.query_params.get("speed", "1.0"))

    try:
        async for state_dict in runner.run_match_async(
            model_a_path=model_a,
            model_b_path=model_b,
            speed=speed,
        ):
            await websocket.send_json(state_dict)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass


@app.websocket("/ws/play")
async def play_game(websocket: WebSocket):
    """WebSocket endpoint: human plays as one agent.

    Human controls player_0 (team A). Other 4 teammates use rule-based AI.
    Team B uses the specified model or rule-based AI.
    """
    await websocket.accept()
    runner = get_runner()

    model_b = websocket.query_params.get("model_b")

    try:
        async for state_dict in runner.run_human_match_async(
            websocket=websocket,
            opponent_path=model_b,
        ):
            await websocket.send_json(state_dict)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass


def create_app(
    model_a: str | None = None,
    model_b: str | None = None,
) -> FastAPI:
    """Create the app with optional default models."""
    global _runner
    _runner = MatchRunner()
    return app
