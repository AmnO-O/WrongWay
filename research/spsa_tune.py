"""SPSA tuner for search / root parameters (Stage 3).

    python spsa_tune.py --agent quoridor_agent.py --iters 150 --games 160 --workers 12 --time 0.1 \
        [--eval eval_weights.json] --out tuned_params.json

Each iteration:  theta+ = theta + c*Delta,  theta- = theta - c*Delta  (Delta = +-1 per parameter)
play `games` paired games theta+ vs theta-, then  theta += a * (2*score-1)/(2c) * Delta.
Works in normalised coordinates u in [0,1]; integer parameters are rounded when played.
State is saved after every iteration (--state), so the run can be stopped and resumed.
Every --eval-every iterations the current theta is checked against the starting parameters.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arena_match as am

# name: (low, high, is_int)
SPACE = {
    "WB": (0.0, 120.0, False),
    "KR": (0.0, 400.0, False),
    "VD": (0.0, 150.0, False),
    "NM": (0.0, 150.0, False),
    "K": (3, 12, True),
    "K1": (2, 8, True),
    "KD": (2, 8, True),
    "TL": (3, 10, True),
    "XP": (0, 3, True),
    "TS": (2, 4, True),
    "TF": (0.05, 1.0, False),
    "WL": (0.3, 3.0, False),
    "AW": (0.0, 2.0, False),
    "PW": (0.0, 0.5, False),
    "WT": (0.0, 1.0, False),
    "WS": (10.0, 80.0, False),
    "KS": (1, 2, True),
    "LZ": (1.0, 8.0, False),
    "CD": (0, 1, True),
    "CG": (1, 4, True),
    "CN": (1, 6, True),
    "OT": (0, 1, True),
    "ON": (1, 6, True),
    "OD": (2, 5, True),
    "DK": (0, 8, True),
    "DT": (2, 10, True),
}


def to_params(u):
    out = {}
    for k, (lo, hi, is_int) in SPACE.items():
        v = lo + min(1.0, max(0.0, u[k])) * (hi - lo)
        out[k] = int(round(v)) if is_int else round(v, 3)
    return out


def from_params(p):
    return {k: (float(p[k]) - lo) / (hi - lo) for k, (lo, hi, _) in SPACE.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="quoridor_agent.py")
    ap.add_argument("--eval", default=None, help="eval_weights.json to use for both sides")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--games", type=int, default=160, help="games per iteration (even)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--time", type=float, default=0.1)
    ap.add_argument("--nodes", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=500)
    ap.add_argument("--a0", type=float, default=0.12)
    ap.add_argument("--c0", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--tune-params", nargs="+", default=None,
                    help="Subset of parameters to tune (e.g. K KD TF AW WL WS). Defaults to all.")
    ap.add_argument("--state", default="spsa_state.json")
    ap.add_argument("--out", default="tuned_params.json")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    import importlib.util
    s = importlib.util.spec_from_file_location("agent_p", a.agent)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    base = {k: m.PARAMS[k] for k in SPACE}
    ev = None
    if a.eval:
        d = json.load(open(a.eval))
        ev = d["EVAL_W"] if isinstance(d, dict) else d

    cfg = {"time": a.time, "nodes": a.nodes, "open_plies": 4, "max_turns": a.max_turns}
    tune_keys = [k for k in a.tune_params if k in SPACE] if a.tune_params else list(SPACE.keys())
    print("SPSA tuning target parameters:", tune_keys)
    state = {"it": 0, "u": from_params(base), "hist": []}
    if os.path.exists(a.state):
        state = json.load(open(a.state))
        print("resumed from iteration", state["it"])
    rng = random.Random(a.seed + state["it"])
    A_ = 0.1 * a.iters
    t0 = time.time()
    for it in range(state["it"], a.iters):
        ck = a.c0 / (it + 1) ** 0.101
        ak = a.a0 / (it + 1 + A_) ** 0.602
        delta = {k: (rng.choice((-1.0, 1.0)) if k in tune_keys else 0.0) for k in SPACE}
        up = to_params({k: (state["u"][k] + ck * delta[k] if k in tune_keys else state["u"][k]) for k in SPACE})
        dn = to_params({k: (state["u"][k] - ck * delta[k] if k in tune_keys else state["u"][k]) for k in SPACE})
        specP = {"path": a.agent, "params": up, "eval": ev, "tag": "plus"}
        specM = {"path": a.agent, "params": dn, "eval": ev, "tag": "minus"}
        r = am.run_match(specP, specM, a.games, a.workers, cfg, seed=10000 * (it + 1))
        if sum(r["illegal"].values()) or sum(r["errors"].values()):
            print("!! illegal moves / engine errors:", r["illegal"], r["errors"])
        g = (2 * r["score"] - 1.0) / (2 * ck)
        for k in tune_keys:
            state["u"][k] = min(1.0, max(0.0, state["u"][k] + ak * g * delta[k]))
        state["it"] = it + 1
        cur = to_params(state["u"])
        state["hist"].append({"it": it + 1, "score_plus": r["score"], "params": cur})
        json.dump(state, open(a.state, "w"))
        json.dump(cur, open(a.out, "w"), indent=1)
        print("iter %3d | +vs- %.3f (W%d D%d L%d) | a=%.3f c=%.3f | %s | %.0fs" %
              (it + 1, r["score"], r["w"], r["d"], r["l"], ak, ck,
               " ".join("%s=%s" % (k, cur[k]) for k in tune_keys), time.time() - t0), flush=True)
        if a.eval_every and (it + 1) % a.eval_every == 0:
            rr = am.run_match({"path": a.agent, "params": cur, "eval": ev, "tag": "cur"},
                              {"path": a.agent, "params": base, "eval": ev, "tag": "base"},
                              a.eval_games, a.workers, cfg, seed=777000 + it)
            print("   CHECK current vs starting params: score %.3f  Elo %+.0f [%+.0f,%+.0f]" %
                  (rr["score"], rr["elo"], rr["elo_lo"], rr["elo_hi"]), flush=True)
    print("done. tuned parameters written to", a.out)
    print("NEXT: confirm with  arena_match.py --a <agent> --a-params %s --b <agent> --sprt" % a.out)


if __name__ == "__main__":
    main()
