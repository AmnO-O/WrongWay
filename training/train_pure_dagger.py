"""Training script for Pure Relative Policy MLP on pure_web_dagger_60.npz."""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class RelativePolicyMLP(nn.Module):
    """Spatial Policy MLP with Relative Pawn Move encoding (648 -> 96 -> 140)."""
    def __init__(self, in_features=648, hidden=96, out_actions=140):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_actions)
        )

    def forward(self, x):
        return self.net(x)

def train_pure_policy(dataset_path: str = "training/pure_web_dagger_60.npz"):
    print("=" * 60)
    print(f"[*] TRAINING PURE RELATIVE POLICY MLP ON {dataset_path}...")
    print("=" * 60)
    t_start = time.time()

    data = np.load(dataset_path)
    states = data["states"]    # (N, 8, 9, 9)
    actions = data["actions"]  # (N,)
    total_N = len(states)
    print(f"[*] Loaded dataset: {total_N} samples (already augmented with flip symmetry).")

    X = states.reshape(total_N, 648)
    y = actions

    # Split train/val (85% train, 15% val)
    split = int(0.85 * total_N)
    rng = np.random.RandomState(42)
    perm = rng.permutation(total_N)
    train_idx, val_idx = perm[:split], perm[split:]

    X_train = torch.tensor(X[train_idx], dtype=torch.float32)
    y_train = torch.tensor(y[train_idx], dtype=torch.long)
    X_val = torch.tensor(X[val_idx], dtype=torch.float32)
    y_val = torch.tensor(y[val_idx], dtype=torch.long)

    hidden_dim = 96
    model = RelativePolicyMLP(648, hidden_dim, 140)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)

    num_epochs = 40
    batch_size = 128

    print(f"[*] Training on {len(X_train)} samples, validating on {len(X_val)} samples...")

    best_val_loss = float("inf")
    best_weights = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_perm = torch.randperm(len(X_train))
        total_loss = 0.0

        for b in range(0, len(X_train), batch_size):
            b_idx = train_perm[b:b+batch_size]
            bx, by = X_train[b_idx], y_train[b_idx]

            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_out = model(X_val)
            val_loss = criterion(val_out, y_val).item()
            pred_top1 = val_out.argmax(dim=-1)
            top1_acc = (pred_top1 == y_val).float().mean().item()

            top3 = torch.topk(val_out, k=3, dim=-1).indices
            top3_acc = (top3 == y_val.unsqueeze(1)).any(dim=-1).float().mean().item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            w1 = model.net[0].weight.detach().cpu().numpy().tolist()
            b1 = model.net[0].bias.detach().cpu().numpy().tolist()
            w2 = model.net[2].weight.detach().cpu().numpy().tolist()
            b2 = model.net[2].bias.detach().cpu().numpy().tolist()
            best_weights = (w1, b1, w2, b2)

        if epoch % 5 == 0 or epoch == num_epochs:
            lr_curr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:2d}/{num_epochs:2d} | LR: {lr_curr:.5f} | Val Loss: {val_loss:.4f} | Top-1: {top1_acc*100:.2f}% | Top-3: {top3_acc*100:.2f}%")

    t_elapsed = time.time() - t_start
    print(f"\n[*] Training finished in {t_elapsed:.1f}s!")

    # Export best weights
    w1, b1, w2, b2 = best_weights
    out_file = "training/pure_web_relative_weights.py"
    with open(out_file, "w") as f:
        f.write(f"# Pure Relative Policy MLP Weights (648 -> {hidden_dim} -> 140)\n")
        f.write(f"HIDDEN_DIM = {hidden_dim}\n")
        f.write(f"PW1 = {w1}\n")
        f.write(f"PB1 = {b1}\n")
        f.write(f"PW2 = {w2}\n")
        f.write(f"PB2 = {b2}\n")

    print(f"[+] Successfully exported best weights to {out_file}!")

if __name__ == "__main__":
    import sys
    ds = sys.argv[1] if len(sys.argv) > 1 else "training/pure_web_dagger_60.npz"
    train_pure_policy(ds)
