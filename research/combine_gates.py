"""Combine match summaries into a single Elo estimate.

    py -3 research/combine_gates.py runs/a.json runs/b.json

Each input is a JSON file written by ``arena_match.py --json`` (or any object
with w/d/l).  The script sums the games and reports the combined score, Elo and
95% normal-approximation interval, so two fixed-size samples can be pooled
without optional stopping.

Draws count as half a point, matching tournament scoring for Elo purposes.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def elo_from_score(score: float) -> float:
    if score <= 0.0:
        return -math.inf
    if score >= 1.0:
        return math.inf
    return -400.0 * math.log10(1.0 / score - 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--z", type=float, default=1.96, help="normal quantile for the interval")
    args = ap.parse_args()

    w = d = l = 0
    rows = []
    for name in args.files:
        p = Path(name)
        data = json.loads(p.read_text(encoding="utf-8"))
        rw, rd, rl = int(data.get("w", 0)), int(data.get("d", 0)), int(data.get("l", 0))
        n = rw + rd + rl
        if n == 0:
            raise SystemExit("no games in %s" % p)
        w += rw
        d += rd
        l += rl
        rows.append((p.name, rw, rd, rl, (rw + 0.5 * rd) / n))

    n = w + d + l
    score = (w + 0.5 * d) / n
    elo = elo_from_score(score)
    se = math.sqrt(max(score * (1.0 - score), 1e-12) / n)
    lo = elo_from_score(max(1e-9, min(1.0 - 1e-9, score - args.z * se)))
    hi = elo_from_score(max(1e-9, min(1.0 - 1e-9, score + args.z * se)))
    passed = score > 0.5 and lo > 0.0

    for name, rw, rd, rl, s in rows:
        print("  %-40s %3dW %2dD %3dL  score %.3f" % (name, rw, rd, rl, s))
    print("-" * 76)
    print("combined: %dW %dD %dL | n=%d | score %.4f | Elo %+.1f [%+.1f, %+.1f] (95%%)"
          % (w, d, l, n, score, elo, lo, hi))
    print("gate: %s" % ("PASS (score > 0.5 and lower CI > 0)" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
