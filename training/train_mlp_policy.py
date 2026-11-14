"""Train a Direct Policy MLP (36 -> 128 -> 209) on the 27,858 Quoridor Dataset."""

import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.train_pure_python_distill import extract_features

DATASET_PATH = ROOT / "training" / "dagger_dataset.npz"


class DirectPolicyMLP(nn.Module):
    def __init__(self, in_features=36, hidden=128, out_actions=209):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_actions)
        )

    def forward(self, x):
        return self.net(x)


def main():
    print("=" * 70)
    print("[*] DIRECT POLICY MLP TRAINING (36 -> 128 -> 128 -> 209)")
    print("=" * 70)

    data = np.load(DATASET_PATH)
    states = data["states"]
    actions = data["actions"].astype(np.int64)
    N = len(states)
    print(f"    Loaded {N:,} samples.")

    print("[*] Extracting 36 semantic features...")
    t0 = perf_counter()
    X = extract_features(states)
    y = actions
    print(f"    Done in {perf_counter() - t0:.2f}s | Features shape: {X.shape}")

    np.random.seed(42)
    perm = np.random.permutation(N)
    split = int(0.85 * N)
    train_idx, val_idx = perm[:split], perm[split:]

    X_train = torch.from_numpy(X[train_idx]).float()
    y_train = torch.from_numpy(y[train_idx]).long()
    X_val = torch.from_numpy(X[val_idx]).float()
    y_val = torch.from_numpy(y[val_idx]).long()

    model = DirectPolicyMLP(in_features=36, hidden=128, out_actions=209)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[*] Initialized DirectPolicyMLP | Total params: {total_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    batch_size = 64
    epochs = 40

    print("\n" + "=" * 70)
    print(f"{'Epoch':^6} | {'Train Loss':^11} | {'Val Top-1 Acc':^15} | {'Val Top-3 Acc':^15} | {'Time':^6}")
    print("=" * 70)

    for epoch in range(1, epochs + 1):
        t_ep = perf_counter()
        model.train()
        indices = torch.randperm(len(X_train))
        epoch_loss = 0.0

        for b in range(0, len(X_train), batch_size):
            b_idx = indices[b : b + batch_size]
            bx, by = X_train[b_idx], y_train[b_idx]

            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(bx)

        scheduler.step()
        train_loss = epoch_loss / len(X_train)

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            # Top-1
            pred_t1 = torch.argmax(val_logits, dim=1)
            t1_acc = (pred_t1 == y_val).float().mean().item() * 100.0

            # Top-3
            _, top3_idx = torch.topk(val_logits, k=3, dim=1)
            t3_match = (top3_idx == y_val.unsqueeze(1)).any(dim=1)
            t3_acc = t3_match.float().mean().item() * 100.0

        elapsed = perf_counter() - t_ep
        if epoch % 2 == 0 or epoch == 1 or epoch == epochs:
            print(f"{epoch:^6d} | {train_loss:^11.4f} | {t1_acc:^14.1f}% | {t3_acc:^14.1f}% | {elapsed:^5.1f}s")

    print("=" * 70)
    print(f"[+] Policy MLP Training Completed!")
    print(f"    Final Val Top-1 Accuracy: {t1_acc:.1f}%")
    print(f"    Final Val Top-3 Accuracy: {t3_acc:.1f}%")


if __name__ == "__main__":
    main()
