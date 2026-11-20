"""Wrapper for wrongway.app 'Grandmaster' (Deep Alpha-Beta Engine).

Playstyle:
- Extended computation budget (b = 650,000, ~2x standard budget).
- Expanded candidate branching (k = 8, k1 = 6, tl = 8).
- Multi-step trap preparation & anti-trap defense enabled (xp = 3).
- Deliberate, high-precision tactical calculations while strictly remaining
  within the ~0.2-0.3s execution window (well under the 1.0s Arena limit).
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
// Grandmaster: Konter base with upgraded search budget and branching
let stil = JSON.parse(JSON.stringify(BOT_STILE.duel9.hard[2]));
stil.b = 650000;
stil.k = 8;
stil.k1 = 6;
stil.tl = 8;
stil.xp = 3;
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
