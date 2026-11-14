import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

DELTA_TO_IDX = {
    (-1, 0): 0,   # Up (Forward)
    (0, 1): 1,    # Right
    (0, -1): 2,   # Left
    (1, 0): 3,    # Down (Backward)
    (-2, 0): 4,   # Jump Up
    (0, -2): 5,   # Jump Left
    (0, 2): 6,    # Jump Right
    (2, 0): 7,    # Jump Down
    (-1, -1): 8,  # Diagonal Up-Left
    (-1, 1): 9,   # Diagonal Up-Right
    (1, -1): 10,  # Diagonal Down-Left
    (1, 1): 11    # Diagonal Down-Right
}

IDX_TO_DELTA = {v: k for k, v in DELTA_TO_IDX.items()}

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

def augment_horizontal_flip(states, actions_140):
    """Applies horizontal symmetry flipping to double the dataset."""
    N = len(states)
    flipped_states = np.zeros_like(states)
    flipped_actions = np.zeros_like(actions_140)

    # Flip states along column axis (axis=3 in N, 8, 9, 9)
    for c in range(8):
        flipped_states[:, c] = np.flip(states[:, c], axis=2)

    # Flip actions
    for i in range(N):
        act = actions_140[i]
        if act < 12:
            dr, dc = IDX_TO_DELTA[act]
            flipped_actions[i] = DELTA_TO_IDX.get((dr, -dc), act)
        elif act < 12 + 64:
            # Wall H: row r, col c -> row r, col 7 - c
            w_idx = act - 12
            r, c = w_idx // 8, w_idx % 8
            flipped_actions[i] = 12 + (r * 8 + (7 - c))
        else:
            # Wall V: row r, col c -> row r, col 7 - c
            w_idx = act - 12 - 64
            r, c = w_idx // 8, w_idx % 8
            flipped_actions[i] = 12 + 64 + (r * 8 + (7 - c))

    all_states = np.concatenate([states, flipped_states], axis=0)
    all_actions = np.concatenate([actions_140, flipped_actions], axis=0)
    return all_states, all_actions

def train_relative_policy():
    print("[*] LOADING DATASET FOR RELATIVE POLICY RETRAINING...")
    data = np.load("training/dagger_dataset_consistent.npz")
    states = data["states"]  # (N, 8, 9, 9)
    actions_209 = data["actions"]
    N = len(actions_209)

    # 1. Convert actions from 209 to 140
    actions_140 = np.zeros(N, dtype=np.int64)
    for i in range(N):
        act = actions_209[i]
        if act < 81:
            my_idx = np.argmax(states[i, 0])
            my_r, my_c = my_idx // 9, my_idx % 9
            dest_r, dest_c = act // 9, act % 9
            dr, dc = dest_r - my_r, dest_c - my_c
            actions_140[i] = DELTA_TO_IDX.get((dr, dc), 0)
        else:
            actions_140[i] = 12 + (act - 81)

    # 2. Horizontal Flip Data Augmentation
    print("[*] Applying Horizontal Symmetry Augmentation (x2 data)...")
    aug_states, aug_actions = augment_horizontal_flip(states, actions_140)
    total_N = len(aug_states)
    print(f"[*] Total augmented dataset: {total_N} samples (original: {N})")

    X = aug_states.reshape(total_N, 648)
    y = aug_actions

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
    optimizer = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    batch_size = 256
    num_epochs = 30

    print(f"[*] Starting Training (Architecture: 648 -> {hidden_dim} -> 140, Epochs: {num_epochs})...")
    t_start = time.time()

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

        if epoch % 5 == 0 or epoch == num_epochs:
            lr_curr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:2d}/{num_epochs:2d} | LR: {lr_curr:.5f} | Val Loss: {val_loss:.4f} | Top-1: {top1_acc*100:.2f}% | Top-3: {top3_acc*100:.2f}%")

    t_elapsed = time.time() - t_start
    print(f"[*] Training finished in {t_elapsed:.1f}s!")

    # Export weights
    w1 = model.net[0].weight.detach().cpu().numpy().tolist() # (96, 648)
    b1 = model.net[0].bias.detach().cpu().numpy().tolist()   # (96,)
    w2 = model.net[2].weight.detach().cpu().numpy().tolist() # (140, 96)
    b2 = model.net[2].bias.detach().cpu().numpy().tolist()   # (140,)

    with open("training/relative_policy_weights.py", "w") as f:
        f.write(f"# Relative Policy MLP Weights (648 -> {hidden_dim} -> 140)\n")
        f.write(f"HIDDEN_DIM = {hidden_dim}\n")
        f.write(f"PW1 = {w1}\n")
        f.write(f"PB1 = {b1}\n")
        f.write(f"PW2 = {w2}\n")
        f.write(f"PB2 = {b2}\n")

    print("[+] Successfully saved weights to training/relative_policy_weights.py!")

if __name__ == "__main__":
    train_relative_policy()
