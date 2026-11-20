"""Tournament Game Execution Engine for WrongWay Quoridor.

Executes individual matches between two agents safely, capturing:
- Moves, wall placements, board states for replay
- Precise timing, illegal moves, and exceptions
- Strict point rules: Win = +3, Draw = +1, Loss = +0
"""

import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import environment

_LOADED_AGENTS = {}


def load_agent(path: str, time_limit: float = 0.5):
    """Dynamically load and configure a bot agent."""
    abs_path = str(Path(path).resolve())
    name = f"bot_{abs(hash(abs_path))}"
    spec = importlib.util.spec_from_file_location(name, abs_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load bot from {abs_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Configure time controls if bot supports them
    if hasattr(mod, "TIME_HARD"):
        mod.TIME_HARD = float(time_limit)
    if hasattr(mod, "TIME_BUDGET"):
        mod.TIME_BUDGET = float(time_limit)
    if hasattr(mod, "reset"):
        try:
            mod.reset()
        except Exception:
            pass
    return mod


def random_opening_action(obs, rng):
    """Generate a valid opening move or wall placement."""
    walls = obs.get("legal_walls") or []
    if walls and obs["you"]["walls_remaining"] > 0 and rng.random() < 0.2:
        w = rng.choice(walls)
        return {"type": "wall", "orientation": w["orientation"], "row": w["row"], "col": w["col"]}
    legal_moves = obs.get("legal_moves") or []
    if legal_moves:
        return {"type": "move", "to": list(rng.choice(legal_moves))}
    return {"type": "pass"}


def play_tournament_match(
    p0_path: str,
    p1_path: str,
    time_limit: float = 0.5,
    max_turns: int = 300,
    open_plies: int = 0,
    seed: int = 42,
    record_turns: bool = True,
):
    """Play a single match between P0 and P1.
    
    Returns structured result dict.
    """
    rng = random.Random(seed)
    env = environment.Environment(max_turns=max_turns, starting_player=0)

    p0_name = Path(p0_path).name
    p1_name = Path(p1_path).name

    # Load agents
    try:
        mod0 = load_agent(p0_path, time_limit)
    except Exception as e:
        return {
            "p0": p0_name,
            "p1": p1_name,
            "winner": 1,
            "p0_points": 0,
            "p1_points": 3,
            "forfeit": 0,
            "reason": f"P0 import error: {e}",
            "plies": 0,
            "time_p0": 0.0,
            "time_p1": 0.0,
            "turns": [],
        }

    try:
        mod1 = load_agent(p1_path, time_limit)
    except Exception as e:
        return {
            "p0": p0_name,
            "p1": p1_name,
            "winner": 0,
            "p0_points": 3,
            "p1_points": 0,
            "forfeit": 1,
            "reason": f"P1 import error: {e}",
            "plies": 0,
            "time_p0": 0.0,
            "time_p1": 0.0,
            "turns": [],
        }

    turns_record = []
    p0_times = []
    p1_times = []
    ply = 0
    forfeit = None
    reason = "goal"

    # Initial snapshot for replay
    if record_turns:
        turns_record.append({
            "ply": 0,
            "player": 0,
            "action": None,
            "p0_pos": list(env.positions[0]),
            "p1_pos": list(env.positions[1]),
            "walls_h": [[w[0], w[1]] for w in env.horizontal_walls],
            "walls_v": [[w[0], w[1]] for w in env.vertical_walls],
            "walls_remaining": list(env.walls_remaining),
        })

    while not env.done:
        cur_p = env.current_player
        obs = env.get_observation()
        mod = mod0 if cur_p == 0 else mod1

        t0 = time.perf_counter()
        action = None
        try:
            if ply < open_plies:
                action = random_opening_action(obs, rng)
            else:
                action = mod.choose_action(obs)
        except Exception as e:
            forfeit = cur_p
            reason = f"P{cur_p} Exception: {type(e).__name__} ({str(e)[:100]})"
            break
        dt = time.perf_counter() - t0

        if cur_p == 0:
            p0_times.append(dt)
        else:
            p1_times.append(dt)

        # Validate and step
        try:
            step_res = env.step(action)
            # Check if environment flagged it as invalid
            if step_res.get("status") == "invalid":
                # Step failed / illegal action
                forfeit = cur_p
                reason = f"P{cur_p} Illegal Move: {step_res.get('message', 'invalid')}"
                break
        except Exception as e:
            forfeit = cur_p
            reason = f"P{cur_p} Step Failure: {e}"
            break

        ply += 1
        if record_turns:
            turns_record.append({
                "ply": ply,
                "player": cur_p,
                "action": action,
                "p0_pos": list(env.positions[0]),
                "p1_pos": list(env.positions[1]),
                "walls_h": [[w[0], w[1]] for w in env.horizontal_walls],
                "walls_v": [[w[0], w[1]] for w in env.vertical_walls],
                "walls_remaining": list(env.walls_remaining),
                "move_time_ms": round(dt * 1000, 1),
            })

    # Determine winner and points
    if forfeit is not None:
        winner = 1 - forfeit
    elif env.winner is not None:
        winner = env.winner
        reason = f"P{winner} reached goal row"
    else:
        winner = None
        reason = f"Draw reached after {ply} plies"

    if winner == 0:
        p0_pts = 3
        p1_pts = 0
    elif winner == 1:
        p0_pts = 0
        p1_pts = 3
    else:
        p0_pts = 1
        p1_pts = 1

    return {
        "p0": p0_name,
        "p1": p1_name,
        "winner": winner,
        "p0_points": p0_pts,
        "p1_points": p1_pts,
        "forfeit": forfeit,
        "reason": reason,
        "plies": ply,
        "time_p0_avg_ms": round(sum(p0_times) / max(1, len(p0_times)) * 1000, 1),
        "time_p1_avg_ms": round(sum(p1_times) / max(1, len(p1_times)) * 1000, 1),
        "time_p0_max_ms": round(max(p0_times, default=0.0) * 1000, 1),
        "time_p1_max_ms": round(max(p1_times, default=0.0) * 1000, 1),
        "turns": turns_record if record_turns else [],
    }
