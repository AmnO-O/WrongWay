"""Distill champion.pt value predictions directly into the 16-weight EVAL_W vector.

This gives 0.000ms runtime overhead in MCTS (TreeNode.mm, 5-ply rollout,
simulate cutoffs, and 3-ply tactical_guard all use trained_eval with EVAL_W).

Example:
  python research/fit_eval_champion.py \
      --data data/value_teacher_fixed.npz \
      --base submissions/trong_mcts_frontier_combined_v5.py \
      --lam 0.05 --K 260.0 \
      --out submissions/trong_mcts_frontier_combined_v5_evalw.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import py_compile
import re
from pathlib import Path

import numpy as np


def load_eval_w(path: Path) -> np.ndarray:
    spec = importlib.util.spec_from_file_location("agent_eval_w", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return np.asarray(mod.EVAL_W, dtype=np.float64)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def extract_16_features(X32: np.ndarray) -> np.ndarray:
    """Reconstruct the exact 16 features of trained_eval from the 32-dim value_features."""
    dme = X32[:, 1] * 20.0
    dop = X32[:, 2] * 20.0
    diff = dop - dme
    wme = X32[:, 4] * 10.0
    wop = X32[:, 5] * 10.0
    wd = wme - wop
    mwd = X32[:, 29] * 20.0
    race = (X32[:, 24] > 0.5) * np.where(X32[:, 27] > 0.5, 1.0, -1.0)
    exh = np.where(
        X32[:, 26] > 0.5,
        np.where(X32[:, 25] > 0.5, 0.0, -1.0),
        np.where(X32[:, 25] > 0.5, 1.0, 0.0),
    )
    dp = diff * (wme + wop) / 20.0
    dw0 = (X32[:, 26] > 0.5) * diff
    dwo0 = (X32[:, 25] > 0.5) * diff
    dsum = (dme + dop) / 32.0
    wdm = wd * np.minimum(dme, dop) / 8.0
    return np.column_stack([
        np.ones(len(X32)),
        diff,
        wd,
        mwd,
        race,
        exh,
        dp,
        dw0,
        dwo0,
        dsum,
        wdm,
        X32[:, 20],
        X32[:, 21],
        X32[:, 15],
        X32[:, 22],
        X32[:, 23],
    ])


def fit_irls(F: np.ndarray, target_prob: np.ndarray, w0: np.ndarray, lam: float, iters: int = 30) -> np.ndarray:
    n, d = F.shape
    sc = F.std(axis=0)
    sc[sc < 1e-3] = 1e-3
    pen = lam * n * (sc ** 2)
    w = w0.copy()
    for _ in range(iters):
        p = sigmoid(F @ w)
        grad = F.T @ (p - target_prob) + pen * (w - w0)
        H = (F * (p * (1.0 - p))[:, None]).T @ F + np.diag(pen) + 1e-9 * np.eye(d)
        step = np.linalg.solve(H, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/value_teacher_fixed.npz")
    ap.add_argument("--base", default="submissions/trong_mcts_frontier_combined_v4_fixed.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json-out", default="data/eval_w_champion.json")
    ap.add_argument("--K", type=float, default=260.0)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    payload = np.load(args.data)
    X32 = payload["X"].astype(np.float64)
    y = payload["y"].astype(np.float64)
    games = payload["game"]
    F = extract_16_features(X32)

    base_path = Path(args.base)
    w0_raw = load_eval_w(base_path)
    w0 = w0_raw / args.K
    target_prob = 0.5 * (y + 1.0)

    ug = np.unique(games)
    rng = np.random.RandomState(args.seed)
    rng.shuffle(ug)
    val_games = set(ug[: max(1, len(ug) // 5)].tolist())
    is_val = np.array([g in val_games for g in games])
    tr = ~is_val

    w_tr = fit_irls(F[tr], target_prob[tr], w0, args.lam)
    p0 = np.tanh((F[is_val] @ w0_raw) / 520.0)
    p1 = np.tanh((F[is_val] @ (w_tr * args.K)) / 520.0)
    mask = np.abs(y[is_val]) > 0.05
    corr0 = float(np.corrcoef(p0, y[is_val])[0, 1])
    corr1 = float(np.corrcoef(p1, y[is_val])[0, 1])
    sign0 = float(((p0 > 0) == (y[is_val] > 0))[mask].mean())
    sign1 = float(((p1 > 0) == (y[is_val] > 0))[mask].mean())
    mae0 = float(np.abs(p0 - y[is_val]).mean())
    mae1 = float(np.abs(p1 - y[is_val]).mean())
    print(f"Validation (prior):  corr={corr0:.4f} sign={sign0:.4f} mae={mae0:.4f}")
    print(f"Validation (fitted): corr={corr1:.4f} sign={sign1:.4f} mae={mae1:.4f}")

    w_all = fit_irls(F, target_prob, w0, args.lam)
    W = [round(float(x), 3) for x in (w_all * args.K)]

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({
                "EVAL_W": W,
                "K": args.K,
                "lam": args.lam,
                "val_corr_prior": corr0,
                "val_corr_fit": corr1,
                "val_sign_prior": sign0,
                "val_sign_fit": sign1,
                "val_mae_prior": mae0,
                "val_mae_fit": mae1,
            }, indent=2),
            encoding="utf-8",
        )

    src = base_path.read_text(encoding="utf-8")
    new_tuple = "EVAL_W=(" + ",".join(str(x) for x in W) + ")"
    src_new, count = re.subn(r"EVAL_W=\([^\)]+\)", new_tuple, src, count=1)
    if count != 1:
        raise SystemExit("EVAL_W=(...) anchor not found in base agent")
    out_path = Path(args.out)
    out_path.write_text(src_new, encoding="utf-8")
    py_compile.compile(str(out_path), doraise=True)
    print(f"wrote {out_path} with {new_tuple}")


if __name__ == "__main__":
    main()
