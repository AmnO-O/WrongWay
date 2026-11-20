"""Train a tiny state-action policy scorer from teacher logits.

The output JSON is consumed by ``export_student_mcts.py`` and contains only
small dense-layer weights plus feature normalization constants.
"""

from __future__ import annotations

import argparse
import json
import random
import glob
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Student(nn.Module):
    def __init__(self, n_features, hidden):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x))).squeeze(-1)


def make_batch(X, logits, offsets, ids, mean, std, device):
    width = max(int(offsets[i + 1] - offsets[i]) for i in ids)
    xb = np.zeros((len(ids), width, X.shape[1]), np.float32)
    yb = np.full((len(ids), width), -1e9, np.float32)
    mask = np.zeros((len(ids), width), bool)
    for row, i in enumerate(ids):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        n = hi - lo
        xb[row, :n] = (X[lo:hi] - mean) / std
        yb[row, :n] = logits[lo:hi]
        mask[row, :n] = True
    return (torch.from_numpy(xb).to(device), torch.from_numpy(yb).to(device),
            torch.from_numpy(mask).to(device))


def metrics(model, X, logits, offsets, ids, mean, std, device, temperature):
    hits1 = hits3 = hits8 = total = 0
    ce = 0.0
    with torch.inference_mode():
        for start in range(0, len(ids), 256):
            batch_ids = ids[start:start + 256]
            xb, yb, mask = make_batch(X, logits, offsets, batch_ids, mean, std, device)
            pred = model(xb).masked_fill(~mask, -1e9)
            target = (yb / temperature).masked_fill(~mask, -1e9)
            probs = torch.softmax(target, dim=1)
            ce += float((-(probs * torch.log_softmax(pred, dim=1)).sum(1)).sum())
            truth = target.argmax(1)
            order = pred.argsort(1, descending=True)
            hits1 += int((order[:, 0] == truth).sum())
            hits3 += int((order[:, :3] == truth[:, None]).any(1).sum())
            hits8 += int((order[:, :8] == truth[:, None]).any(1).sum())
            total += len(batch_ids)
    return ce / total, hits1 / total, hits3 / total, hits8 / total


def nested(tensor):
    return tensor.detach().cpu().numpy().astype(float).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs='+', help='one or more NPZ files/globs')
    ap.add_argument("--last-source-repeat",type=int,default=1,
                    help="repeat the final matched dataset to upweight a targeted corpus")
    ap.add_argument("--out", default="data/policy_student.json")
    ap.add_argument("--hidden", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-states", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.75)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    device = torch.device(args.device)
    files=[]
    for pattern in args.data:files.extend(sorted(glob.glob(pattern)))
    if not files:raise SystemExit('no --data files matched')
    xs=[];ys=[];offs=[0]
    for file_index,name in enumerate(files):
        data=np.load(name);x=data['X'].astype(np.float32);y=data['teacher_logits'].astype(np.float32);o=data['offsets'].astype(np.int64)
        repeats=args.last_source_repeat if file_index==len(files)-1 else 1
        for _ in range(repeats):
            xs.append(x);ys.append(y);base=offs[-1];offs.extend((base+o[1:]).tolist())
    X=np.concatenate(xs);logits=np.concatenate(ys);offsets=np.asarray(offs,np.int64)
    n_states = len(offsets) - 1
    ids = np.random.permutation(n_states)
    n_val = max(1, n_states // 5)
    val_ids = ids[:n_val].tolist()
    train_ids = ids[n_val:].tolist()
    train_rows = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in train_ids])
    mean = X[train_rows].mean(0)
    std = X[train_rows].std(0)
    std[std < 1e-3] = 1.0

    model = Student(X.shape[1], args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_score = -1e9
    best_state = None
    best_metrics = None
    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_ids)
        model.train()
        total_loss = total_n = 0
        for start in range(0, len(train_ids), args.batch_states):
            group = train_ids[start:start + args.batch_states]
            xb, yb, mask = make_batch(X, logits, offsets, group, mean, std, device)
            pred = model(xb).masked_fill(~mask, -1e9)
            target = (yb / args.temperature).masked_fill(~mask, -1e9)
            target_prob = torch.softmax(target, dim=1)
            loss = -(target_prob * torch.log_softmax(pred, dim=1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += float(loss.detach()) * len(group); total_n += len(group)
        model.eval()
        ce, top1, top3, top8 = metrics(model, X, logits, offsets, val_ids,
                                       mean, std, device, args.temperature)
        score = top1 + 0.3 * top3 + 0.2 * top8 - 0.1 * ce
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_metrics = (ce, top1, top3, top8)
        print(f"epoch {epoch:02d} train_ce={total_loss/total_n:.4f} "
              f"val_ce={ce:.4f} top1={top1:.3f} top3={top3:.3f} top8={top8:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        ce, top1, top3, top8 = best_metrics

    payload = {
        "n_features": int(X.shape[1]), "hidden": args.hidden,
        "temperature": args.temperature,
        "mean": mean.astype(float).tolist(), "std": std.astype(float).tolist(),
        "w1": nested(model.fc1.weight), "b1": nested(model.fc1.bias),
        "w2": nested(model.fc2.weight[0]), "b2": float(model.fc2.bias[0].detach()),
        "validation": {"cross_entropy": ce, "top1": top1, "top3": top3, "top8": top8},
        "states": n_states, "action_rows": int(len(X)),
        "sources": files,
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
