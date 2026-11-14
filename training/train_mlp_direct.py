"""Direct MLP Training Experiment on the 27,858-sample Quoridor Dataset.

Compares:
1. MLP trained directly on raw game outcomes (y in {-1, +1})
2. Evaluates Train MSE, Val MSE, and Directional Win/Loss Accuracy.
"""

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


class DirectValueMLP(nn.Module):
    def __init__(self, in_features=36, hidden1=64, hidden2=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)


def main():
    print("=" * 70)
    print("[*] DIRECT MLP TRAINING EXPERIMENT ON QUORIDOR DATASET")
    print("=" * 70)

    print("[*] Loading dataset...")
    data = np.load(DATASET_PATH)
    states = data["states"]
    values = data["values"].astype(np.float32)
    N = len(states)
    print(f"    Loaded {N:,} samples.")

    print("[*] Extracting 36 semantic features...")
    t0 = perf_counter()
    X = extract_features(states)
    y = values.reshape(-1, 1)
    print(f"    Done in {perf_counter() - t0:.2f}s | Features shape: {X.shape}")

    # 85% Train / 15% Val Split
    np.random.seed(42)
    perm = np.random.permutation(N)
    split = int(0.85 * N)
    train_idx, val_idx = perm[:split], perm[split:]

    X_train = torch.from_numpy(X[train_idx]).float()
    y_train = torch.from_numpy(y[train_idx]).float()
    X_val = torch.from_numpy(X[val_idx]).float()
    y_val = torch.from_numpy(y[val_idx]).float()

    model = DirectValueMLP(in_features=36, hidden1=64, hidden2=32)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[*] Initialized DirectValueMLP (36 -> 64 -> 32 -> 1) | Total params: {total_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)
    criterion = nn.MSELoss()

    batch_size = 64
    epochs = 40

    print("\n" + "=" * 70)
    print(f"{'Epoch':^6} | {'Train MSE':^11} | {'Val MSE':^11} | {'Val Win/Loss Acc':^18} | {'Time':^6}")
    print("=" * 70)

    for epoch in range(1, epochs + 1):
        t_ep = perf_counter()
        model.train()
        indices = torch.randperm(len(X_train))
        epoch_loss = 0.0
        n_batches = 0

        for b in range(0, len(X_train), batch_size):
            b_idx = indices[b : b + batch_size]
            bx, by = X_train[b_idx], y_train[b_idx]

            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(bx)
            n_batches += 1

        scheduler.step()
        train_loss = epoch_loss / len(X_train)

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = criterion(val_pred, y_val).item()

            # Directional Win/Loss Accuracy: sign(pred) == sign(y)
            pred_sign = torch.sign(val_pred)
            true_sign = torch.sign(y_val)
            correct_sign = (pred_sign == true_sign).float().mean().item() * 100.0

        elapsed = perf_counter() - t_ep
        if epoch % 2 == 0 or epoch == 1 or epoch == epochs:
            print(f"{epoch:^6d} | {train_loss:^11.4f} | {val_loss:^11.4f} | {correct_sign:^17.1f}% | {elapsed:^5.1f}s")

    print("=" * 70)
    print(f"[+] Direct MLP Training Completed!")
    print(f"    Final Train MSE: {train_loss:.4f}")
    print(f"    Final Val MSE:   {val_loss:.4f}")
    print(f"    Final Win/Loss Accuracy: {correct_sign:.1f}%")


if __name__ == "__main__":
    main()
