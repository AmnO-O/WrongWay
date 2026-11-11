"""Wrapper for the official wrongway.app Hard bot (Alpha-Beta engine)."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOT_JS_PATH = ROOT / "logs" / "wrongway_bot.js"

JS_SCRIPT_TEMPLATE = """
const fs = require('fs');
eval(fs.readFileSync({bot_js_path}, 'utf8'));

const state = {state_json};
// Default to Mauerer (Hard) or Konter
const stil = BOT_STILE.race.hard[0];
state.stil = stil;

const action = botZug(state);
console.log(JSON.stringify(action));
"""

def choose_action(observation):
    you = observation["you"]
    opp = observation["opponent"]
    
    walls_list = []
    for r, c in observation["walls"]["horizontal"]:
        walls_list.append(f"H-{r}-{c}")
    for r, c in observation["walls"]["vertical"]:
        walls_list.append(f"V-{r}-{c}")

    state = {
        "rows": 9,
        "cols": 9,
        "me": {"r": you["position"][0], "c": you["position"][1]},
        "opp": {"r": opp["position"][0], "c": opp["position"][1]},
        "meGoal": you["goal_row"],
        "oppGoal": opp["goal_row"],
        "walls": walls_list,
        "meBarr": you["walls_remaining"],
        "oppBarr": opp["walls_remaining"],
        "recent": []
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
    except Exception as e:
        # Fallback to shortest move
        moves = observation.get("legal_moves", [])
        if moves:
            return {"type": "move", "to": list(moves[0])}
    return {"type": "pass"}
