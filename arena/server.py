"""Live Arena Server for Quoridor Web Visualizer.

Provides REST endpoints to:
1. List available bots (/api/bots)
2. Run a live match between any two bots (/api/run_match?p0=...&p1=...)
3. Serve viewer.html with real-time Evaluation Bar & Live Match controls.
"""

import http.server
import json
import os
import random
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import arena_match as am
from quoridor_agent_v3 import EVAL_W, make_masks, dist, features, evaluate


def get_available_bots():
    bots = []
    for pat in ["submissions/*.py", "score/*.py", "research/quoridor_agent*.py"]:
        for p in ROOT.glob(pat):
            rel = p.relative_to(ROOT).as_posix()
            if not rel.endswith("TEMPLATE.py") and not rel.endswith("spsa_tune.py"):
                bots.append(rel)
    return sorted(bots)


def run_full_game_with_eval(p0_path, p1_path, time_limit, open_plies, seed, starting_player=0):
    am._setup_env_path()
    import environment

    spec0 = {"path": p0_path, "tag": Path(p0_path).stem}
    spec1 = {"path": p1_path, "tag": Path(p1_path).stem}
    cfg = {"time": time_limit, "nodes": 0, "open_plies": open_plies, "max_turns": 300}

    mod0 = am.load_agent(spec0, cfg)
    mod1 = am.load_agent(spec1, cfg)
    rng = random.Random(seed)
    env = environment.Environment(max_turns=300, starting_player=starting_player)

    players_meta = [
        {"id": 0, "name": Path(p0_path).name, "path": str(Path(p0_path).resolve())},
        {"id": 1, "name": Path(p1_path).name, "path": str(Path(p1_path).resolve())}
    ]

    init_st = {
        "board_size": 9,
        "positions": [[env.positions[0][0], env.positions[0][1]],
                      [env.positions[1][0], env.positions[1][1]]],
        "goal_rows": [env.goal_rows[0], env.goal_rows[1]],
        "walls_remaining": [env.walls_remaining[0], env.walls_remaining[1]],
        "walls": {"horizontal": [], "vertical": []},
        "current_player": 0,
        "turn": 0,
        "max_turns": 300,
        "done": False,
        "winner": None
    }

    turns = []
    ply = 0
    winner = None

    while not env.done:
        cur_p = env.current_player
        obs = env.get_observation()
        if ply < open_plies:
            act = am.random_opening_action(obs, rng)
        else:
            mod = mod0 if cur_p == 0 else mod1
            t_s = time.perf_counter()
            act = mod.choose_action(obs)
            _ = time.perf_counter() - t_s

        try:
            env.step(act)
        except Exception as e:
            winner = 1 - cur_p
            break

        st_after = {
            "board_size": 9,
            "positions": [[env.positions[0][0], env.positions[0][1]],
                          [env.positions[1][0], env.positions[1][1]]],
            "goal_rows": [env.goal_rows[0], env.goal_rows[1]],
            "walls_remaining": [env.walls_remaining[0], env.walls_remaining[1]],
            "walls": {
                "horizontal": [[w[0], w[1]] for w in env.horizontal_walls],
                "vertical": [[w[0], w[1]] for w in env.vertical_walls]
            },
            "current_player": env.current_player,
            "turn": ply + 1,
            "max_turns": 300,
            "done": env.done,
            "winner": env.winner
        }

        # Calculate evaluation from Player 0's perspective
        p0_pos = st_after["positions"][0]
        p1_pos = st_after["positions"][1]
        p0_idx = p0_pos[0] * 9 + p0_pos[1]
        p1_idx = p1_pos[0] * 9 + p1_pos[1]

        bD = bR = 0
        for r, c in st_after["walls"]["horizontal"]:
            bD ^= (3 << (r * 9 + c))
        for r, c in st_after["walls"]["vertical"]:
            bR ^= ((1 << (r * 9 + c)) | (1 << ((r + 1) * 9 + c)))
        m = make_masks(bD, bR)

        # In the official arena: P0 starts at [8, 4] with goal row 0; P1 starts at [0, 4] with goal row 8
        d0 = dist(p0_idx, env.goal_rows[0], m)
        d1 = dist(p1_idx, env.goal_rows[1], m)
        w0 = st_after["walls_remaining"][0]
        w1 = st_after["walls_remaining"][1]

        if env.done:
            if env.winner == 0:
                score_p0 = 10000.0
                prob_p0 = 100.0
            elif env.winner == 1:
                score_p0 = -10000.0
                prob_p0 = 0.0
            else:
                score_p0 = 0.0
                prob_p0 = 50.0
        else:
            score_p0 = evaluate(d0, d1, w0, w1, p0_idx, p1_idx)
            prob_p0 = 100.0 / (1.0 + (2.718281828 ** (-score_p0 / 400.0)))

        turns.append({
            "turn": ply + 1,
            "player": cur_p,
            "action": act,
            "state": st_after,
            "eval": {
                "score_p0": round(score_p0, 1),
                "win_prob_p0": round(prob_p0, 1),
                "d0": d0,
                "d1": d1
            }
        })
        ply += 1

    if winner is None:
        winner = env.winner

    return {
        "format_version": 1,
        "players": players_meta,
        "initial_state": init_st,
        "turns": turns,
        "winner": winner,
        "total_turns": ply
    }


class LiveArenaHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/bots":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            bots = get_available_bots()
            self.wfile.write(json.dumps(bots).encode("utf-8"))
            return

        elif path == "/api/run_match":
            qs = urllib.parse.parse_qs(parsed.query)
            p0 = qs.get("p0", ["submissions/24125015.py"])[0]
            p1 = qs.get("p1", ["submissions/web_bot_hard.py"])[0]
            time_limit = float(qs.get("time", ["0.2"])[0])
            open_plies = int(qs.get("open", ["2"])[0])
            start_p = int(qs.get("start", ["0"])[0])

            data = run_full_game_with_eval(p0, p1, time_limit, open_plies, random.randint(1, 999999), starting_player=start_p)

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode("utf-8"))
            return

        super().do_GET()


def main():
    port = 8000
    server = http.server.HTTPServer(("127.0.0.1", port), LiveArenaHandler)
    print(f"Live Arena server ready at: http://127.0.0.1:{port}/viewer.html", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
