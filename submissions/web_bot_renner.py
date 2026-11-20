"""Wrapper for wrongway.app 'Renner' (Runner / Speedrun) Bot.

Playstyle:
- Aggressive pawn rushing directly toward goal (Vorwaertsdrang = 40).
- Negative wall bias (wb = -40): refuses to waste walls early.
- Saves walls exclusively for critical defensive lines or endgame traps.
- Excellent sparring partner to test if your agent can handle pure rushers
  without wasting walls or falling behind in distance races.
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOT_JS_PATH = ROOT / "logs" / "wrongway_bot.js"

JS_SCRIPT_TEMPLATE = """
const fs = require('fs');
eval(fs.readFileSync({bot_js_path}, 'utf8'));

const state = {state_json};
// Duel9 Hard - Renner style
const stil = BOT_STILE.duel9.hard[1];
state.stil = stil;

const action = botZug(state);
console.log(JSON.stringify(action));
"""

_recent_positions = []

def choose_action(observation):
    global _recent_positions
    you = observation["you"]
    opp = observation["opponent"]
    curr_pos = {"r": you["position"][0], "c": you["position"][1]}

    # Detect new match reset
    if you["walls_remaining"] == 10 and opp["walls_remaining"] == 10 and you["position"] in ([8, 4], [0, 4]):
        _recent_positions = [curr_pos]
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
