"""Wrapper for wrongway.app 'Chameleon' (Anti-Overfitting Multi-Style Bot).

Features:
- Dynamically selects a random core style each match:
    * Mauerer (Heavy wall placement)
    * Renner (Pure speedrun rushing)
    * Konter (Balanced counter-tactics)
- Applies dynamic weight jittering (botStilZiehen with BOT_ZITTERN),
  so heuristics vary by +-8% every single game.
- Solves overfitting: your agent must learn generalized Quoridor principles
  rather than memorizing counter-moves against one static opponent.
"""

import json
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOT_JS_PATH = ROOT / "logs" / "wrongway_bot.js"

JS_SCRIPT_TEMPLATE = """
const fs = require('fs');
eval(fs.readFileSync({bot_js_path}, 'utf8'));

const state = {state_json};

// Style selection with dynamic jitter
const baseStil = BOT_STILE.duel9.hard[{style_idx}];
const zw = {zw_json};
state.stil = botStilZiehen(baseStil, zw, BOT_ZITTERN);

const action = botZug(state);
console.log(JSON.stringify(action));
"""

_current_style_idx = 0
_current_zw = [0.0] * 6
_recent_positions = []
_game_initialized = False

def choose_action(observation):
    global _current_style_idx, _current_zw, _recent_positions, _game_initialized
    you = observation["you"]
    opp = observation["opponent"]
    curr_pos = {"r": you["position"][0], "c": you["position"][1]}

    # Detect new match start
    is_new_game = (
        not _game_initialized or
        (you["walls_remaining"] == 10 and opp["walls_remaining"] == 10 and you["position"] in ([8, 4], [0, 4]))
    )

    if is_new_game:
        _current_style_idx = random.randint(0, 2)
        _current_zw = [random.uniform(-1.0, 1.0) for _ in range(6)]
        _recent_positions = [curr_pos]
        _game_initialized = True
    else:
        _recent_positions.insert(0, curr_pos)
        if len(_recent_positions) > 6:
            _recent_positions.pop()

    walls_list = []
    for r, c in observation["walls"]["horizontal"]:
        walls_list.append(f"H-{r}-{c}")
    for r, c in observation["walls"]["vertical"]:
        walls_list.append(f"V-{r}-{c}")

    state = {
        "rows": 9,
        "cols": 9,
        "me": curr_pos,
        "opp": {"r": opp["position"][0], "c": opp["position"][1]},
        "meGoal": you["goal_row"],
        "oppGoal": opp["goal_row"],
        "walls": walls_list,
        "meBarr": you["walls_remaining"],
        "oppBarr": opp["walls_remaining"],
        "recent": _recent_positions
    }

    code = JS_SCRIPT_TEMPLATE.replace(
        "{bot_js_path}", json.dumps(str(BOT_JS_PATH))
    ).replace(
        "{state_json}", json.dumps(state)
    ).replace(
        "{style_idx}", str(_current_style_idx)
    ).replace(
        "{zw_json}", json.dumps(_current_zw)
    )

    try:
        proc = subprocess.run(
            ["node", "-e", code],
            capture_output=True,
            text=True,
            check=True,
            timeout=0.9
        )
        res = json.loads(proc.stdout.strip())
        if res["type"] == "move":
            return {"type": "move", "to": [res["pos"]["r"], res["pos"]["c"]]}
        elif res["type"] == "wall":
            parts = res["key"].split("-")
            return {
                "type": "wall",
                "orientation": parts[0],
                "row": int(parts[1]),
                "col": int(parts[2])
            }
    except Exception:
        moves = observation.get("legal_moves", [])
        if moves:
            return {"type": "move", "to": list(moves[0])}
    return {"type": "pass"}
