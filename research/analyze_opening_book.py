"""Validate legality, balance, depth and confidence of an exact-state book."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from policy_distill_common import load_agent

ROOT = Path(__file__).resolve().parent.parent


def percentile(values, fraction):
    if not values:
        return 0.0
    row = sorted(values)
    return row[min(len(row) - 1, round((len(row) - 1) * fraction))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True)
    ap.add_argument("--agent", default="submissions/trong_mcts_v1.py")
    args = ap.parse_args()
    agent = load_agent(ROOT / args.agent)
    entries = json.loads((ROOT / args.book).read_text(encoding="utf-8"))["entries"]
    sides = Counter(); plies = Counter(); illegal = []
    shares = []; occurrences = []
    for key, item in entries.items():
        values = tuple(map(int, key.split(",")))
        st, goals = values[:7], values[7:9]
        sides[goals] += 1
        plies[item.get("ply", -1)] += 1
        shares.append(float(item.get("share", 0.0)))
        occurrences.append(int(item.get("occurrences", 1)))
        action = item["action"]
        if action < 81:
            valid = action in agent.pawn_moves(st[0], st[1], agent._mask_cached(st[4], st[5]))
        else:
            wall = action - 81
            valid = (st[2] > 0 and not st[6] & agent.CONF[wall] and
                     agent.wall_legal(st, wall, goals))
        if not valid:
            illegal.append((key, action))
    print(f"entries={len(entries)} illegal={len(illegal)} sides={dict(sides)}")
    print("by_ply=", dict(sorted(plies.items())))
    print("share p10/median/p90/min=%.3f/%.3f/%.3f/%.3f" %
          (percentile(shares, .1), statistics.median(shares) if shares else 0,
           percentile(shares, .9), min(shares) if shares else 0))
    print("repeated_roots=%d max_occurrences=%d" %
          (sum(x > 1 for x in occurrences), max(occurrences, default=0)))
    if illegal:
        for key, action in illegal[:10]:
            print("ILLEGAL", action, key)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
