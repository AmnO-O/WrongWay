"""Match harness: play two agent files against each other with the real `environment` module.

    python arena_match.py --a quoridor_agent.py --b submissions/relative_hybrid_master.py \
        --games 200 --workers 12 --time 0.1 --sprt

* Every opening is played twice with colours swapped (paired games).
* The first --open-plies plies are random (pawn moves, sometimes a wall) for diversity.
* --time / --nodes set TIME_HARD or TIME_BUDGET / NODE_LIMIT on agents that expose them.
  Agents without them (old bots) just use their own internal clock.
* Reports W/D/L, score, Elo +- 95% CI, SPRT log-likelihood ratio, move-time stats and
  illegal-move / engine-error counts (these must be zero).
"""

import argparse
import concurrent.futures
import importlib.util
import json
import math
import multiprocessing
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _setup_env_path():
    extra = os.environ.get("QUORIDOR_ENV_DIR")
    cands = [Path(extra)] if extra else []
    cands += [HERE, HERE.parent, HERE.parent.parent]
    for c in cands:
        if (c / "environment.py").exists():
            sys.path.insert(0, str(c))
            return
    raise SystemExit("environment.py not found; put this script next to it or set QUORIDOR_ENV_DIR")


_MODCACHE = {}


def load_agent(spec, cfg):
    """spec = {"path":..., "params": {...}|None, "eval": [...]|None}. One module instance per (spec, cfg) per process."""
    key = json.dumps([spec.get("path"), spec.get("params"), spec.get("eval"), spec.get("tag", ""),
                      cfg.get("time"), cfg.get("nodes")], sort_keys=True)
    mod = _MODCACHE.get(key)
    if mod is None:
        name = "agent_%d" % len(_MODCACHE)
        s = importlib.util.spec_from_file_location(name, spec["path"])
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
        if spec.get("params") and hasattr(mod, "set_params"):
            mod.set_params(spec["params"])
        if spec.get("eval") and hasattr(mod, "set_eval"):
            mod.set_eval(spec["eval"])
        if cfg.get("time") and hasattr(mod, "TIME_HARD"):
            mod.TIME_HARD = float(cfg["time"])
        if cfg.get("time") and hasattr(mod, "TIME_BUDGET"):
            mod.TIME_BUDGET = float(cfg["time"])
        if hasattr(mod, "NODE_LIMIT"):
            mod.NODE_LIMIT = int(cfg.get("nodes") or 0)
        _MODCACHE[key] = mod
    if hasattr(mod, "reset"):
        mod.reset()
    return mod


def random_opening_action(obs, rng):
    walls = obs.get("legal_walls") or []
    if walls and obs["you"]["walls_remaining"] > 0 and rng.random() < 0.2:
        w = rng.choice(walls)
        return {"type": "wall", "orientation": w["orientation"], "row": w["row"], "col": w["col"]}
    return {"type": "move", "to": list(rng.choice(obs["legal_moves"]))}


def play_game(specA, specB, a_is_p0, seed, cfg):
    """Returns dict(score for A in {1,.5,0}, plies, per-agent time stats, illegal/error counts)."""
    _setup_env_path()
    import environment
    A = load_agent(specA, cfg)
    B = load_agent(specB, cfg)
    rng = random.Random(seed)
    env = environment.Environment(max_turns=cfg.get("max_turns", 300), starting_player=0)
    st = {"A": [0.0, 0, 0.0], "B": [0.0, 0, 0.0]}   # sum, n, max
    illegal = {"A": 0, "B": 0}
    errors = {"A": 0, "B": 0}
    book_hits = {"A": 0, "B": 0}
    forfeit = None
    ply = 0
    while not env.done:
        obs = env.get_observation()
        cur = env.current_player
        who = "A" if (cur == 0) == a_is_p0 else "B"
        if ply < cfg.get("open_plies", 4):
            act = random_opening_action(obs, rng)
        else:
            mod = A if who == "A" else B
            t = time.perf_counter()
            act = mod.choose_action(obs)
            dt = time.perf_counter() - t
            s = st[who]
            s[0] += dt
            s[1] += 1
            s[2] = max(s[2], dt)
            if getattr(mod, "LAST_INFO", {}).get("error"):
                errors[who] += 1
            if getattr(mod, "LAST_INFO", {}).get("mode") == "frontier_book":
                book_hits[who] += 1
        try:
            env.step(act)
        except Exception:
            illegal[who] += 1
            forfeit = who
            break
        ply += 1
    if forfeit is not None:
        score = 0.0 if forfeit == "A" else 1.0
    elif env.winner is None:
        score = 0.5
    else:
        score = 1.0 if (env.winner == 0) == a_is_p0 else 0.0
    return {"score": score, "plies": ply, "st": st, "illegal": illegal, "errors": errors,
            "book_hits": book_hits,
            "a_is_p0": a_is_p0}


# ------------------------------------------------------------------ statistics
def elo_from_score(s):
    s = min(max(s, 1e-3), 1 - 1e-3)
    return -400.0 * math.log10(1.0 / s - 1.0)


def sprt_llr(w, d, l, elo0, elo1):
    p0 = 1.0 / (1.0 + 10 ** (-elo0 / 400.0))
    p1 = 1.0 / (1.0 + 10 ** (-elo1 / 400.0))
    S = w + 0.5 * d
    n = w + d + l
    return S * math.log(p1 / p0) + (n - S) * math.log((1 - p1) / (1 - p0))


SPRT_BOUND = math.log(0.95 / 0.05)   # alpha = beta = 0.05


def summarize(scores):
    n = len(scores)
    w = sum(1 for s in scores if s == 1.0)
    d = sum(1 for s in scores if s == 0.5)
    l = n - w - d
    mean = sum(scores) / n if n else 0.5
    var = sum((s - mean) ** 2 for s in scores) / max(1, n - 1) if n > 1 else 0.25
    se = math.sqrt(var / max(1, n))
    return {"n": n, "w": w, "d": d, "l": l, "score": mean,
            "elo": elo_from_score(mean),
            "elo_lo": elo_from_score(mean - 1.96 * se), "elo_hi": elo_from_score(mean + 1.96 * se)}


def run_match(specA, specB, games, workers, cfg, seed=0, sprt=None, verbose=False):
    """sprt = (elo0, elo1) or None. Returns stats dict (also usable from SPSA)."""
    games += games % 2
    scores, results = [], []
    ctx = multiprocessing.get_context("fork") if "fork" in multiprocessing.get_all_start_methods() else None
    batch = max(2, workers * 2) // 2 * 2
    done = 0
    t0 = time.time()
    stop = None
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        while done < games and stop is None:
            n = min(batch, games - done)
            futs = [ex.submit(play_game, specA, specB, (g % 2 == 0), seed + (done + g) // 2, cfg)
                    for g in range(n)]
            for f in futs:
                r = f.result()
                results.append(r)
                scores.append(r["score"])
            done += n
            s = summarize(scores)
            if sprt:
                llr = sprt_llr(s["w"], s["d"], s["l"], sprt[0], sprt[1])
                if llr >= SPRT_BOUND:
                    stop = "H1 accepted (A is better)"
                elif llr <= -SPRT_BOUND:
                    stop = "H0 accepted (A is not better)"
            if verbose:
                print("  [%4d/%d] W%d D%d L%d  score %.3f  Elo %+.0f  (%.0fs)" %
                      (done, games, s["w"], s["d"], s["l"], s["score"], s["elo"], time.time() - t0), flush=True)
    s = summarize(scores)
    # Aggregate colour score can hide exactly the first/second-player failure
    # mode this harness is used to diagnose.
    s["by_color"] = {
        "A_P0": summarize([r["score"] for r in results if r["a_is_p0"]]),
        "A_P1": summarize([r["score"] for r in results if not r["a_is_p0"]]),
    }
    s["sprt"] = stop
    if sprt:
        s["llr"] = sprt_llr(s["w"], s["d"], s["l"], sprt[0], sprt[1])
    agg = {"A": [0.0, 0, 0.0], "B": [0.0, 0, 0.0]}
    ill = {"A": 0, "B": 0}
    err = {"A": 0, "B": 0}
    hits = {"A": 0, "B": 0}
    for r in results:
        for k in "AB":
            agg[k][0] += r["st"][k][0]
            agg[k][1] += r["st"][k][1]
            agg[k][2] = max(agg[k][2], r["st"][k][2])
            ill[k] += r["illegal"][k]
            err[k] += r["errors"][k]
            hits[k] += r.get("book_hits", {}).get(k, 0)
    s["time_mean_ms"] = {k: 1000 * agg[k][0] / max(1, agg[k][1]) for k in "AB"}
    s["time_max_ms"] = {k: 1000 * agg[k][2] for k in "AB"}
    s["illegal"] = ill
    s["errors"] = err
    s["book_hits"] = hits
    s["avg_plies"] = sum(r["plies"] for r in results) / max(1, len(results))
    return s


def _json_arg(x):
    if not x:
        return None
    if os.path.exists(x):
        with open(x) as f:
            d = json.load(f)
        return d
    return json.loads(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="agent A file (the candidate)")
    ap.add_argument("--b", required=True, help="agent B file (the baseline)")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--time", type=float, default=0.0, help="TIME_HARD seconds per move (0 = agent default)")
    ap.add_argument("--nodes", type=int, default=0, help="NODE_LIMIT per move (0 = off)")
    ap.add_argument("--open-plies", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sprt", action="store_true", help="stop early with SPRT (alpha=beta=0.05)")
    ap.add_argument("--elo0", type=float, default=0.0)
    ap.add_argument("--elo1", type=float, default=10.0)
    ap.add_argument("--a-params", default=None, help="JSON string or file overriding PARAMS of A")
    ap.add_argument("--b-params", default=None)
    ap.add_argument("--a-eval", default=None, help="JSON file with EVAL_W (or {'EVAL_W': [...]})")
    ap.add_argument("--b-eval", default=None)
    ap.add_argument("--json", type=Path, default=None, help="write the full match summary here")
    a = ap.parse_args()

    def ev(x):
        d = _json_arg(x)
        return d["EVAL_W"] if isinstance(d, dict) else d

    specA = {"path": a.a, "params": _json_arg(a.a_params), "eval": ev(a.a_eval), "tag": "A"}
    specB = {"path": a.b, "params": _json_arg(a.b_params), "eval": ev(a.b_eval), "tag": "B"}
    cfg = {"time": a.time, "nodes": a.nodes, "open_plies": a.open_plies, "max_turns": a.max_turns}
    s = run_match(specA, specB, a.games, a.workers, cfg, a.seed,
                  (a.elo0, a.elo1) if a.sprt else None, verbose=True)
    print("\nA = %s\nB = %s" % (a.a, a.b))
    print("W %d  D %d  L %d   score %.3f   Elo %+.0f  [%+.0f, %+.0f] (95%%)" %
          (s["w"], s["d"], s["l"], s["score"], s["elo"], s["elo_lo"], s["elo_hi"]))
    if a.sprt:
        print("SPRT(%g,%g) LLR %.2f (bounds +-%.2f): %s" % (a.elo0, a.elo1, s["llr"], SPRT_BOUND, s["sprt"] or "undecided"))
    print("avg plies %.1f | move time mean ms %s | max ms %s" %
          (s["avg_plies"], {k: round(v) for k, v in s["time_mean_ms"].items()},
           {k: round(v) for k, v in s["time_max_ms"].items()}))
    print("illegal moves %s | engine errors %s   (both must be 0)" % (s["illegal"], s["errors"]))
    print("frontier book hits %s" % s["book_hits"])
    print("A by colour: P0 W%d D%d L%d | P1 W%d D%d L%d" %
          (s["by_color"]["A_P0"]["w"], s["by_color"]["A_P0"]["d"], s["by_color"]["A_P0"]["l"],
           s["by_color"]["A_P1"]["w"], s["by_color"]["A_P1"]["d"], s["by_color"]["A_P1"]["l"]))
    if a.json:
        a.json = Path(a.json)
        a.json.parent.mkdir(parents=True, exist_ok=True)
        s.update({"agent_a": a.a, "agent_b": a.b, "seed": a.seed,
                  "time_limit": a.time, "max_turns": a.max_turns,
                  "open_plies": a.open_plies, "games_requested": a.games,
                  "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        a.json.write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
        print("json: %s" % a.json)


if __name__ == "__main__":
    main()
