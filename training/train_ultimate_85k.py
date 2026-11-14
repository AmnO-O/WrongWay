import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Load 85,606 ultimate grandmaster dataset
data_path = 'training/grandmaster_ultimate_85k.npz'
data = np.load(data_path)
states = data['states']   # (85606, 8, 9, 9)
actions = data['actions'] # (85606,)
print(f"Loaded {len(states)} samples from '{data_path}'.")

X = states.reshape(len(states), -1).astype(np.float32)
y = actions.astype(np.int64)

# 90% train / 10% val
np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(0.9 * len(X))
train_idx, val_idx = indices[:split], indices[split:]

X_train, y_train = torch.tensor(X[train_idx]), torch.tensor(y[train_idx])
X_val, y_val = torch.tensor(X[val_idx]), torch.tensor(y[val_idx])

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=128, shuffle=False)

# Architecture: 648 -> 96 -> 140
class PolicyMLP(nn.Module):
    def __init__(self, in_features=648, hidden=96, num_actions=140):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions)
        )

    def forward(self, x):
        return self.net(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training Policy MLP on device: {device}")
model = PolicyMLP().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-5)

print("\n--- Training Ultimate Policy (40 Epochs) ---")
best_val_loss = float('inf')

for epoch in range(1, 41):
    model.train()
    total_loss = 0.0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        out = model(bx)
        loss = criterion(out, by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(bx)
    scheduler.step()

    train_loss = total_loss / len(X_train)

    # Validation
    model.eval()
    val_loss = 0.0
    top1 = 0
    top3 = 0
    with torch.no_grad():
        for bx, by in val_loader:
            bx, by = bx.to(device), by.to(device)
            out = model(bx)
            loss = criterion(out, by)
            val_loss += loss.item() * len(bx)
            
            preds = torch.topk(out, k=3, dim=1).indices
            by_exp = by.unsqueeze(1)
            top1 += torch.sum(preds[:, 0] == by).item()
            top3 += torch.sum(preds == by_exp).item()

    val_loss = val_loss / len(X_val)
    top1_pct = (top1 / len(X_val)) * 100.0
    top3_pct = (top3 / len(X_val)) * 100.0

    if epoch % 5 == 0 or epoch == 1 or epoch == 40:
        print(f"Epoch {epoch:2d}/40 | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Top-1: {top1_pct:.2f}% | Top-3: {top3_pct:.2f}% | LR: {scheduler.get_last_lr()[0]:.6f}")

# Export weights
model.eval().cpu()
torch.save(model.state_dict(), 'training/grandmaster_ultimate_policy.pt')

weights_code = "# Auto-generated Ultimate 85k Policy weights (648 -> 96 -> 140)\n"
weights_code += f"PW1 = {model.net[0].weight.detach().numpy().round(5).tolist()}\n"
weights_code += f"PB1 = {model.net[0].bias.detach().numpy().round(5).tolist()}\n"
weights_code += f"PW2 = {model.net[2].weight.detach().numpy().round(5).tolist()}\n"
weights_code += f"PB2 = {model.net[2].bias.detach().numpy().round(5).tolist()}\n"

with open('training/pure_web_relative_weights.py', 'w', encoding='utf-8') as f:
    f.write(weights_code)

print("\nModel saved to 'training/grandmaster_ultimate_policy.pt' and weights exported to 'training/pure_web_relative_weights.py'!")
