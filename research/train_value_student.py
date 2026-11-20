"""Train a compact state-value MLP from champion value labels."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ValueStudent(nn.Module):
    def __init__(self, n_features, h1, h2):
        super().__init__()
        self.fc1 = nn.Linear(n_features, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.out(x)).squeeze(-1)


def metrics(model, X, y, device):
    with torch.inference_mode():
        pred = model(torch.from_numpy(X).to(device)).cpu().numpy()
    err = pred - y
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt(np.mean(err * err)))
    sign = float(((pred >= 0) == (y >= 0)).mean())
    corr = float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 0 and np.std(y) > 0 else 0.0
    return mae, rmse, sign, corr


def arr(t):
    return t.detach().cpu().numpy().astype(float).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="data/value_student_001.json")
    ap.add_argument("--hidden1", type=int, default=32)
    ap.add_argument("--hidden2", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    device = torch.device(args.device)
    d = np.load(args.data)
    X = d["X"].astype(np.float32); y = d["y"].astype(np.float32)
    games = d["game"].astype(np.int64)
    unique = np.unique(games); np.random.shuffle(unique)
    val_games = set(unique[:max(1, len(unique) // 5)].tolist())
    is_val = np.array([g in val_games for g in games])
    Xtr0, ytr = X[~is_val], y[~is_val]
    Xva0, yva = X[is_val], y[is_val]
    mean = Xtr0.mean(0); std = Xtr0.std(0); std[std < 1e-3] = 1.0
    Xtr = ((Xtr0 - mean) / std).astype(np.float32)
    Xva = ((Xva0 - mean) / std).astype(np.float32)

    model = ValueStudent(X.shape[1], args.hidden1, args.hidden2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    order = np.arange(len(Xtr))
    for epoch in range(1, args.epochs + 1):
        np.random.shuffle(order); model.train(); total = 0.0
        for start in range(0, len(order), args.batch_size):
            ids = order[start:start + args.batch_size]
            xb = torch.from_numpy(Xtr[ids]).to(device)
            yb = torch.from_numpy(ytr[ids]).to(device)
            pred = model(xb)
            loss = F.smooth_l1_loss(pred, yb, beta=0.15)
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss.detach()) * len(ids)
        model.eval(); mae, rmse, sign, corr = metrics(model, Xva, yva, device)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:02d} loss={total/len(order):.5f} val_mae={mae:.4f} "
                  f"rmse={rmse:.4f} sign={sign:.3f} corr={corr:.3f}")

    payload = {
        "n_features": int(X.shape[1]), "hidden1": args.hidden1, "hidden2": args.hidden2,
        "mean": mean.astype(float).tolist(), "std": std.astype(float).tolist(),
        "w1": arr(model.fc1.weight), "b1": arr(model.fc1.bias),
        "w2": arr(model.fc2.weight), "b2": arr(model.fc2.bias),
        "wo": arr(model.out.weight[0]), "bo": float(model.out.bias[0].detach()),
        "validation": {"mae": mae, "rmse": rmse, "sign": sign, "corr": corr},
        "states": int(len(X)), "games": int(len(unique)),
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
