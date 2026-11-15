"""Texel-style fit of the evaluation weights (Stage 2).

    python fit_eval.py --data "data/*.npz" --agent quoridor_agent.py --out eval_weights.json

Model:   P(side to move wins) = sigmoid( (EVAL_W . features) / K )
Target:  (1 - blend) * game result  +  blend * sigmoid(engine search score / K)
Fit:     Newton / IRLS on the cross-entropy with an L2 prior pulling the weights toward the
         current EVAL_W (so the fit starts from, and stays close to, your proven evaluation).
Check:   validation split BY GAME; reports log-loss and sign accuracy of prior vs fitted weights.
Then:    ALWAYS confirm with arena_match.py (SPRT) - a better loss is not a better bot until it wins.
"""

import argparse
import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def load_agent_weights(path):
    s = importlib.util.spec_from_file_location("agent_w", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return np.array(m.EVAL_W, dtype=np.float64)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logloss(p, t):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean())


def fit(X, t, w0, lam, iters=30):
    n, d = X.shape
    sc = X.std(axis=0)
    sc[sc < 1e-3] = 1e-3
    pen = lam * n * (sc ** 2)
    w = w0.copy()
    for _ in range(iters):
        p = sigmoid(X @ w)
        g = X.T @ (p - t) + pen * (w - w0)
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen) + 1e-9 * np.eye(d)
        step = np.linalg.solve(H, g)
        w_new = w - step
        if np.max(np.abs(step)) < 1e-7:
            w = w_new
            break
        w = w_new
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="glob of .npz files from gen_selfplay.py")
    ap.add_argument("--agent", default="quoridor_agent.py")
    ap.add_argument("--out", default="eval_weights.json")
    ap.add_argument("--K", type=float, default=200.0, help="score units per logit")
    ap.add_argument("--blend", type=float, default=0.3, help="weight of the search-score target")
    ap.add_argument("--lam", type=float, default=0.01, help="prior strength per sample (relative)")
    ap.add_argument("--min-ply", type=int, default=0)
    a = ap.parse_args()

    files = sorted(glob.glob(a.data))
    if not files:
        sys.exit("no data files match " + a.data)
    parts = [np.load(f) for f in files]
    X = np.concatenate([p["X"] for p in parts]).astype(np.float64)
    y = np.concatenate([p["y"] for p in parts]).astype(np.float64)
    sc = np.concatenate([p["score"] for p in parts]).astype(np.float64)
    gid = np.concatenate([p["gid"] + 100000 * i for i, p in enumerate(parts)])
    ply = np.concatenate([p["ply"] for p in parts])

    keep = (ply >= a.min_ply) & np.isfinite(sc) & (np.abs(sc) < 50000)    # drop forced-win positions
    X, y, sc, gid = X[keep], y[keep], sc[keep], gid[keep]
    t = (1 - a.blend) * y + a.blend * sigmoid(np.clip(sc, -1500, 1500) / a.K)
    print("positions: %d from %d games   mean result %.3f" % (len(X), len(np.unique(gid)), y.mean()))

    w0 = load_agent_weights(a.agent) / a.K          # model weights in logit units
    games = np.unique(gid)
    rng = np.random.RandomState(0)
    rng.shuffle(games)
    val_games = set(games[: max(1, len(games) // 5)].tolist())
    is_val = np.array([g in val_games for g in gid])
    Xtr, ttr, Xva, yva, tva = X[~is_val], t[~is_val], X[is_val], y[is_val], t[is_val]

    w_tr = fit(Xtr, ttr, w0, a.lam)
    def report(name, w):
        p = sigmoid(Xva @ w)
        dec = yva != 0.5
        acc = float(((p[dec] > 0.5) == (yva[dec] > 0.5)).mean()) if dec.any() else float("nan")
        print("  %-8s val log-loss (target) %.4f | val log-loss (result) %.4f | sign accuracy %.3f" %
              (name, logloss(p, tva), logloss(p, yva), acc))
        return logloss(p, yva)
    print("validation (by game):")
    l0 = report("prior", w0)
    l1 = report("fitted", w_tr)

    w_all = fit(X, t, w0, a.lam)                     # final weights use all data
    W = (w_all * a.K).tolist()
    out = {"EVAL_W": [round(x, 3) for x in W], "K": a.K, "val_logloss_prior": l0, "val_logloss_fit": l1,
           "positions": int(len(X))}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    names = ["bias", "dOp-dMe", "wMe-wOp", "min(w,d) diff", "race", "exhaust", "diff*phase", "diff|wMe=0",
             "diff|wOp=0", "(dMe+dOp)/32", "wd*mind", "me edge col", "op edge col", "adjacent", "dMe<=3", "dOp<=3"]
    print("\n  %-15s %9s %9s" % ("feature", "prior", "fitted"))
    for n, p0, p1 in zip(names, (w0 * a.K), W):
        print("  %-15s %9.1f %9.1f" % (n, p0, p1))
    print("\nwrote %s  (val log-loss %.4f -> %.4f)" % (a.out, l0, l1))


if __name__ == "__main__":
    main()
