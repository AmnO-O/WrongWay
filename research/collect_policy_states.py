"""Collect reachable WrongWay positions for policy distillation.

Example:
  python research/collect_policy_states.py --games 200 --time 0.05 \
      --out data/policy_states.jsonl.gz
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

import arena_match as am
from policy_distill_common import compact_observation


def collect_game(agent_path, opponent_path, cfg, seed, swap, sample_every):
    am._setup_env_path()
    import environment
    rng = random.Random(seed)
    paths = [agent_path, opponent_path]
    if swap:
        paths.reverse()
    mods = [am.load_agent({"path": paths[0], "tag": "p0"}, cfg),
            am.load_agent({"path": paths[1], "tag": "p1"}, cfg)]
    env = environment.Environment(max_turns=cfg["max_turns"], starting_player=0)
    records = []
    ply = 0
    while not env.done:
        obs = env.get_observation()
        if ply >= cfg["open_plies"] and (ply - cfg["open_plies"]) % sample_every == 0:
            rec = compact_observation(obs)
            rec["game"] = seed
            rec["ply"] = ply
            records.append(rec)
        if ply < cfg["open_plies"]:
            action = am.random_opening_action(obs, rng)
        else:
            action = mods[env.current_player].choose_action(obs)
        try:
            env.step(action)
        except Exception:
            break
        ply += 1
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="submissions/trong_mcts_v1.py")
    ap.add_argument("--opponent", default="submissions/trong_alpha_beta_v1.py")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--time", type=float, default=0.05)
    ap.add_argument("--open-plies", type=int, default=4)
    ap.add_argument("--sample-every", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/policy_states.jsonl.gz")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {"time": args.time, "nodes": 0, "open_plies": args.open_plies,
           "max_turns": args.max_turns}
    count = 0
    with gzip.open(out, "wt", encoding="utf-8") as fh, \
            concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(collect_game, args.agent, args.opponent, cfg,
                             args.seed + game, game & 1, args.sample_every)
                   for game in range(args.games)]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            for rec in future.result():
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                count += 1
            if done % 10 == 0 or done == args.games:
                print(f"{done}/{args.games} games | {count} states", flush=True)
    print(f"wrote {out}: {count} states")


if __name__ == "__main__":
    main()
