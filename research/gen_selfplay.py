"""Self-play data generator for evaluation fitting (Stage 2).

    python gen_selfplay.py --agent quoridor_agent.py --games 400 --workers 12 --time 0.1 --out data/sp_001.npz

For every position after the random opening it stores
    X      16 evaluation features from the side-to-move's point of view
    y      final result for the side to move (1 win / 0 loss / 0.5 draw)
    score  the engine's own search score for that position (centipawn-like units)
    gid, ply, mover
Variety comes from (a) random opening plies and (b) with probability --eps the mover plays a
near-best alternative (within --margin points) instead of the best root move.
Both sides run separate module instances, so per-game memory is not shared.
"""

import argparse
import concurrent.futures
import multiprocessing
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arena_match as am


def _alt_action(mod, obs, rng, eps, margin):
    """Maybe replace the best move by a near-best alternative from the last root search."""
    info = getattr(mod, "LAST_INFO", {})
    root = info.get("root") or []
    if len(root) < 2 or rng.random() >= eps:
        return None
    best = root[0][0]
    near = [r for r in root[1:] if r[0] >= best - margin]
    if not near:
        return None
    _, t, v = rng.choice(near)
    if t == "m":
        return {"type": "move", "to": [v // 9, v % 9]}
    return {"type": "wall", "orientation": "V" if v >= 64 else "H", "row": ((v - 64) if v >= 64 else v) // 8,
            "col": ((v - 64) if v >= 64 else v) % 8}


def play_record(path, opp_path, opp_ratio, params_a, params_b, seed, cfg):
    am._setup_env_path()
    import environment
    rng = random.Random(seed)
    is_vs_opp = (opp_path is not None) and (rng.random() < opp_ratio)
    agent_player = rng.randint(0, 1) if is_vs_opp else 0

    p0_path = path if (not is_vs_opp or agent_player == 0) else opp_path
    p1_path = path if (not is_vs_opp or agent_player == 1) else opp_path

    specs = [{"path": p0_path, "params": params_a, "tag": "P0"}, {"path": p1_path, "params": params_b, "tag": "P1"}]
    mods = [am.load_agent(specs[0], cfg), am.load_agent(specs[1], cfg)]
    base_agent = am.load_agent({"path": path}, cfg)

    env = environment.Environment(max_turns=cfg.get("max_turns", 300), starting_player=0)
    feats, movers, scores, plies = [], [], [], []
    ply = 0
    while not env.done:
        obs = env.get_observation()
        cur = env.current_player
        if ply < cfg["open_plies"]:
            act = am.random_opening_action(obs, rng)
        else:
            mod = mods[cur]
            act = mod.choose_action(obs)
            info = getattr(mod, "LAST_INFO", {})
            if "error" in info:
                return None
            feats.append(base_agent.features_from_obs(obs))
            movers.append(cur)
            scores.append(info.get("score", float("nan")))
            plies.append(ply)
            alt = _alt_action(mod, obs, rng, cfg["eps"], cfg["margin"])
            if alt is not None:
                act = alt
        try:
            env.step(act)
        except Exception:
            return None
        ply += 1
    w = env.winner
    y = [0.5 if w is None else (1.0 if m == w else 0.0) for m in movers]
    return feats, y, scores, movers, plies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="quoridor_agent.py")
    ap.add_argument("--opponent", default=None, help="opponent agent file (e.g. submissions/web_bot_hard.py)")
    ap.add_argument("--opp-ratio", type=float, default=0.70, help="fraction of games vs opponent (rest is selfplay)")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--time", type=float, default=0.1)
    ap.add_argument("--nodes", type=int, default=0)
    ap.add_argument("--open-plies", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=500)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/selfplay.npz")
    a = ap.parse_args()
    cfg = {"time": a.time, "nodes": a.nodes, "open_plies": a.open_plies,
           "max_turns": a.max_turns, "eps": a.eps, "margin": a.margin}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    X, Y, S, G, P, M = [], [], [], [], [], []
    ctx = multiprocessing.get_context("fork") if "fork" in multiprocessing.get_all_start_methods() else None
    t0 = time.time()
    ok = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex:
        futs = [ex.submit(play_record, a.agent, a.opponent, a.opp_ratio, None, None, a.seed + g, cfg) for g in range(a.games)]
        for gi, f in enumerate(futs):
            r = f.result()
            if r is None:
                continue
            feats, y, sc, mv, pl = r
            X += feats; Y += y; S += sc; M += mv; P += pl; G += [a.seed + gi] * len(y)
            ok += 1
            if (gi + 1) % 10 == 0 or gi + 1 == a.games:
                print("  %d/%d games | %d positions | %.0fs" % (gi + 1, a.games, len(X), time.time() - t0), flush=True)
    np.savez_compressed(a.out, X=np.array(X, np.float32), y=np.array(Y, np.float32),
                        score=np.array(S, np.float32), gid=np.array(G, np.int32),
                        ply=np.array(P, np.int16), mover=np.array(M, np.int8))
    print("saved %s: %d games, %d positions" % (a.out, ok, len(X)))


if __name__ == "__main__":
    main()
