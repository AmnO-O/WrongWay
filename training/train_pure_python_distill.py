"""Train a compact Distilled Value Network and export it to 100% Pure Python."""

import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATASET_PATH = ROOT / "training" / "dagger_dataset.npz"


def extract_features(states: np.ndarray) -> np.ndarray:
    """Extracts 36 semantic features from canonical states (N, 8, 9, 9)."""
    N = states.shape[0]
    feats = np.zeros((N, 36), dtype=np.float32)

    for i in range(N):
        s = states[i]
        # Positions
        my_idx = np.argmax(s[0])
        my_r, my_c = my_idx // 9, my_idx % 9
        opp_idx = np.argmax(s[1])
        opp_r, opp_c = opp_idx // 9, opp_idx % 9

        # Distances
        my_dist = s[4, my_r, my_c] * 16.0
        opp_dist = s[5, opp_r, opp_c] * 16.0
        dist_diff = opp_dist - my_dist

        # Walls
        my_walls = s[6, 0, 0] * 10.0
        opp_walls = s[7, 0, 0] * 10.0
        wall_diff = my_walls - opp_walls

        # Wall counts
        h_count = s[2].sum() / 2.0
        v_count = s[3].sum() / 2.0

        # Features
        feats[i, 0] = my_r / 8.0
        feats[i, 1] = my_c / 8.0
        feats[i, 2] = opp_r / 8.0
        feats[i, 3] = opp_c / 8.0
        feats[i, 4] = my_dist / 16.0
        feats[i, 5] = opp_dist / 16.0
        feats[i, 6] = dist_diff / 16.0
        feats[i, 7] = my_walls / 10.0
        feats[i, 8] = opp_walls / 10.0
        feats[i, 9] = wall_diff / 10.0
        feats[i, 10] = (my_r - opp_r) / 8.0
        feats[i, 11] = (my_c - opp_c) / 8.0
        feats[i, 12] = abs(my_r - opp_r) / 8.0
        feats[i, 13] = abs(my_c - opp_c) / 8.0
        feats[i, 14] = h_count / 10.0
        feats[i, 15] = v_count / 10.0
        feats[i, 16] = (min(my_walls, opp_dist) - min(opp_walls, my_dist)) / 10.0
        feats[i, 17] = 1.0 if (my_walls == 0 and opp_walls == 0) else 0.0

        # Local wall density near me & opp
        r_min, r_max = max(0, my_r - 1), min(9, my_r + 2)
        c_min, c_max = max(0, my_c - 1), min(9, my_c + 2)
        feats[i, 18] = (s[2, r_min:r_max, c_min:c_max].sum() + s[3, r_min:r_max, c_min:c_max].sum()) / 18.0

        r_min, r_max = max(0, opp_r - 1), min(9, opp_r + 2)
        c_min, c_max = max(0, opp_r - 1), min(9, opp_r + 2)
        feats[i, 19] = (s[2, r_min:r_max, c_min:c_max].sum() + s[3, r_min:r_max, c_min:c_max].sum()) / 18.0

        # Row-wise H wall counts (8 rows)
        for r in range(8):
            feats[i, 20 + r] = s[2, r].sum() / 8.0

        # Col-wise V wall counts (8 cols)
        for c in range(8):
            feats[i, 28 + c] = s[3, :, c].sum() / 8.0

    return feats


class CompactValueMLP(nn.Module):
    def __init__(self, in_features=36, hidden1=32, hidden2=16):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden2, 1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        h = self.relu1(self.fc1(x))
        h = self.relu2(self.fc2(h))
        return self.tanh(self.fc3(h))


def main():
    print("[*] Loading dataset...")
    data = np.load(DATASET_PATH)
    states = data["states"]
    values = data["values"].astype(np.float32)
    N = len(states)
    print(f"    Loaded {N} states.")

    print("[*] Extracting 36 semantic features...")
    t0 = perf_counter()
    X = extract_features(states)
    y = values.reshape(-1, 1)
    print(f"    Features extracted in {perf_counter() - t0:.2f}s, shape: {X.shape}")

    # Train / Val Split (90/10)
    perm = np.random.RandomState(42).permutation(N)
    n_val = int(N * 0.1)
    train_idx, val_idx = perm[n_val:], perm[:n_val]

    X_train, y_train = torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx])
    X_val, y_val = torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx])

    model = CompactValueMLP(36, 32, 16)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    batch_size = 64
    epochs = 30
    print(f"[*] Training CompactValueMLP for {epochs} epochs...")

    for epoch in range(1, epochs + 1):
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

            epoch_loss += loss.item()
            n_batches += 1

        train_loss = epoch_loss / n_batches

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = criterion(val_pred, y_val).item()

        if epoch % 5 == 0 or epoch == epochs:
            print(f"    Epoch {epoch:2d}/{epochs} | Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f}")

    # Export weights to pure Python
    w1 = model.fc1.weight.detach().cpu().numpy().tolist()
    b1 = model.fc1.bias.detach().cpu().numpy().tolist()
    w2 = model.fc2.weight.detach().cpu().numpy().tolist()
    b2 = model.fc2.bias.detach().cpu().numpy().tolist()
    w3 = model.fc3.weight.detach().cpu().numpy().tolist()
    b3 = model.fc3.bias.detach().cpu().numpy().tolist()

    export_path = ROOT / "training" / "distilled_weights.py"
    with open(export_path, "w", encoding="utf-8") as f:
        f.write("# Auto-generated distilled neural weights for Pure Python QuoridorNet\n")
        f.write(f"W1 = {w1}\n")
        f.write(f"B1 = {b1}\n")
        f.write(f"W2 = {w2}\n")
        f.write(f"B2 = {b2}\n")
        f.write(f"W3 = {w3}\n")
        f.write(f"B3 = {b3}\n")

    print(f"[+] Distilled weights exported to: {export_path}")


if __name__ == "__main__":
    main()
