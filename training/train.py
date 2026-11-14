"""Training script for QuoridorNet using Behavior Cloning and Value Regression.

Trains both Policy Head (CrossEntropy on expert moves) and Value Head (MSE on outcomes).
Logs Top-1 and Top-3 action prediction accuracy and Value MSE on a validation split.
"""

import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.model import QuoridorNet


class QuoridorDataset(Dataset):
    def __init__(self, states, actions, values):
        self.states = torch.from_numpy(states).float()
        self.actions = torch.from_numpy(actions).long()
        self.values = torch.from_numpy(values).float().unsqueeze(1)

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx], self.values[idx]


def train(
    dataset_path: str = "training/expert_dataset.npz",
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    save_path: str = "training/quoridor_net_best.pt"
):
    print(f"[*] Loading dataset from: {dataset_path}")
    data = np.load(dataset_path)
    states = data["states"]
    actions = data["actions"]
    values = data["values"]

    total_samples = len(states)
    print(f"    Loaded {total_samples} samples.")

    # Train / Val Split (85% / 15%)
    indices = np.random.permutation(total_samples)
    split = int(0.85 * total_samples)
    train_idx, val_idx = indices[:split], indices[split:]

    train_ds = QuoridorDataset(states[train_idx], actions[train_idx], values[train_idx])
    val_ds = QuoridorDataset(states[val_idx], actions[val_idx], values[val_idx])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cpu")
    print(f"[*] Initializing QuoridorNet on device: {device}")
    model = QuoridorNet(in_channels=8, hidden_dim=64, num_res_blocks=3).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"    Model parameters: {total_params:,}")

    policy_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    value_criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")

    print("\n" + "=" * 70)
    print(f"{'Epoch':^6} | {'Train Loss':^10} | {'Val Policy Acc (T1/T3)':^22} | {'Val Value MSE':^14} | {'Time':^6}")
    print("=" * 70)

    for epoch in range(1, epochs + 1):
        t0 = perf_counter()
        model.train()
        train_loss = 0.0

        for b_states, b_actions, b_values in train_loader:
            b_states = b_states.to(device)
            b_actions = b_actions.to(device)
            b_values = b_values.to(device)

            optimizer.zero_grad()
            p_logits, v_pred = model(b_states)

            loss_p = policy_criterion(p_logits, b_actions)
            loss_v = value_criterion(v_pred, b_values)
            loss = loss_p + 1.5 * loss_v

            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(b_states)

        scheduler.step()
        train_loss /= len(train_ds)

        # Validation
        model.eval()
        val_loss = 0.0
        val_v_loss = 0.0
        correct_t1 = 0
        correct_t3 = 0
        total_val = 0

        with torch.no_grad():
            for b_states, b_actions, b_values in val_loader:
                b_states = b_states.to(device)
                b_actions = b_actions.to(device)
                b_values = b_values.to(device)

                p_logits, v_pred = model(b_states)
                loss_p = policy_criterion(p_logits, b_actions)
                loss_v = value_criterion(v_pred, b_values)
                loss = loss_p + 1.5 * loss_v

                val_loss += loss.item() * len(b_states)
                val_v_loss += loss_v.item() * len(b_states)

                # Accuracy
                _, top1_pred = p_logits.topk(1, dim=1)
                _, top3_pred = p_logits.topk(3, dim=1)

                correct_t1 += (top1_pred.squeeze(1) == b_actions).sum().item()
                for i in range(len(b_actions)):
                    if b_actions[i] in top3_pred[i]:
                        correct_t3 += 1
                total_val += len(b_actions)

        val_loss /= len(val_ds)
        val_v_loss /= len(val_ds)
        acc_t1 = (correct_t1 / total_val) * 100.0
        acc_t3 = (correct_t3 / total_val) * 100.0
        t_epoch = perf_counter() - t0

        print(f"{epoch:6d} | {train_loss:10.4f} | {acc_t1:6.1f}% / {acc_t3:6.1f}% | {val_v_loss:14.4f} | {t_epoch:5.1f}s", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)

    print("=" * 70)
    print(f"[+] Training completed! Best model saved to: {save_path}")


if __name__ == "__main__":
    train(dataset_path="training/expert_dataset.npz", epochs=30)
