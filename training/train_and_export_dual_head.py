"""Train and Export Dual-Head Neural Weights (Value MLP + Spatial Policy MLP)."""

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


class ValueMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(36, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)


class PolicyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(648, 64),
            nn.ReLU(),
            nn.Linear(64, 209)
        )

    def forward(self, x):
        return self.net(x)


def main():
    print("=" * 70)
    print("[*] TRAINING DUAL-HEAD NEURAL ARCHITECTURE ON 27,858 DATASET")
    print("=" * 70)

    data = np.load(DATASET_PATH)
    states = data["states"]  # (N, 8, 9, 9)
    actions = data["actions"].astype(np.int64)
    values = data["values"].astype(np.float32).reshape(-1, 1)
    N = len(states)
    print(f"    Loaded {N:,} samples.")

    # 1. Feature extraction
    print("[*] Extracting 36 semantic features for Value Head...")
    X_val_feats = extract_features(states)
    X_spatial = states.reshape(N, 648)

    np.random.seed(42)
    perm = np.random.permutation(N)
    split = int(0.88 * N)
    tr_idx, va_idx = perm[:split], perm[split:]

    # Tensors
    X_v_tr = torch.from_numpy(X_val_feats[tr_idx]).float()
    X_v_va = torch.from_numpy(X_val_feats[va_idx]).float()
    y_v_tr = torch.from_numpy(values[tr_idx]).float()
    y_v_va = torch.from_numpy(values[va_idx]).float()

    X_p_tr = torch.from_numpy(X_spatial[tr_idx]).float()
    X_p_va = torch.from_numpy(X_spatial[va_idx]).float()
    y_p_tr = torch.from_numpy(actions[tr_idx]).long()
    y_p_va = torch.from_numpy(actions[va_idx]).long()

    # ==================================================================
    # STEP 1: TRAIN VALUE MLP
    # ==================================================================
    print("\n[*] 1. Training Value MLP (36 -> 64 -> 32 -> 1)...")
    val_model = ValueMLP()
    v_opt = optim.AdamW(val_model.parameters(), lr=1e-3, weight_decay=1e-4)
    v_crit = nn.MSELoss()

    for ep in range(1, 31):
        val_model.train()
        p = torch.randperm(len(X_v_tr))
        for b in range(0, len(X_v_tr), 64):
            bx = X_v_tr[p[b:b+64]]
            by = y_v_tr[p[b:b+64]]
            v_opt.zero_grad()
            loss = v_crit(val_model(bx), by)
            loss.backward()
            v_opt.step()

    val_model.eval()
    with torch.no_grad():
        v_pred = val_model(X_v_va)
        v_mse = v_crit(v_pred, y_v_va).item()
        v_acc = (torch.sign(v_pred) == torch.sign(y_v_va)).float().mean().item() * 100.0
    print(f"    Value MLP Done! Val MSE: {v_mse:.4f} | Win/Loss Direction Acc: {v_acc:.1f}%")

    # ==================================================================
    # STEP 2: TRAIN SPATIAL POLICY MLP
    # ==================================================================
    print("\n[*] 2. Training Spatial Policy MLP (648 -> 64 -> 209)...")
    pol_model = PolicyMLP()
    p_opt = optim.AdamW(pol_model.parameters(), lr=1e-3, weight_decay=1e-4)
    p_sched = optim.lr_scheduler.CosineAnnealingLR(p_opt, T_max=35)
    p_crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    for ep in range(1, 36):
        pol_model.train()
        p = torch.randperm(len(X_p_tr))
        for b in range(0, len(X_p_tr), 64):
            bx = X_p_tr[p[b:b+64]]
            by = y_p_tr[p[b:b+64]]
            p_opt.zero_grad()
            loss = p_crit(pol_model(bx), by)
            loss.backward()
            p_opt.step()
        p_sched.step()

    pol_model.eval()
    with torch.no_grad():
        p_logits = pol_model(X_p_va)
        t1_acc = (torch.argmax(p_logits, dim=1) == y_p_va).float().mean().item() * 100.0
        _, top3 = torch.topk(p_logits, k=3, dim=1)
        t3_acc = (top3 == y_p_va.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0
    print(f"    Policy MLP Done! Val Top-1: {t1_acc:.1f}% | Val Top-3: {t3_acc:.1f}%")

    # ==================================================================
    # STEP 3: EXPORT WEIGHTS TO PURE PYTHON
    # ==================================================================
    print("\n[*] 3. Exporting weights to Pure Python...")
    # Value weights
    vw1 = val_model.net[0].weight.detach().cpu().numpy().tolist()
    vb1 = val_model.net[0].bias.detach().cpu().numpy().tolist()
    vw2 = val_model.net[2].weight.detach().cpu().numpy().tolist()
    vb2 = val_model.net[2].bias.detach().cpu().numpy().tolist()
    vw3 = val_model.net[4].weight.detach().cpu().numpy().tolist()
    vb3 = val_model.net[4].bias.detach().cpu().numpy().tolist()

    # Policy weights
    pw1 = pol_model.net[0].weight.detach().cpu().numpy().tolist()
    pb1 = pol_model.net[0].bias.detach().cpu().numpy().tolist()
    pw2 = pol_model.net[2].weight.detach().cpu().numpy().tolist()
    pb2 = pol_model.net[2].bias.detach().cpu().numpy().tolist()

    out_file = ROOT / "training" / "dual_head_weights.py"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("# Dual-Head Pure Python Weights (Value MLP + Policy MLP)\n")
        f.write(f"VW1 = {vw1}\nVB1 = {vb1}\n")
        f.write(f"VW2 = {vw2}\nVB2 = {vb2}\n")
        f.write(f"VW3 = {vw3}\nVB3 = {vb3}\n")
        f.write(f"PW1 = {pw1}\nPB1 = {pb1}\n")
        f.write(f"PW2 = {pw2}\nPB2 = {pb2}\n")

    print(f"[+] Successfully exported to: {out_file}")


if __name__ == "__main__":
    main()
