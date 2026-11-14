import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# 1. Load dataset
data = np.load('training/pure_web_dagger_combined.npz')
states = data['states'] # (18896, 8, 9, 9)
values = data['values'] # (18896,) in {-1.0, 1.0}

print(f"Loaded {len(states)} samples.")
print(f"Values distribution: +1={np.sum(values == 1.0)}, -1={np.sum(values == -1.0)}")

# Flatten states to 648 features (8 * 9 * 9)
X = states.reshape(len(states), -1).astype(np.float32)
# Value targets in [-1.0, 1.0]
y = values.astype(np.float32).reshape(-1, 1)

# Split train / val (90% / 10%)
np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(0.9 * len(X))
train_idx, val_idx = indices[:split], indices[split:]

X_train, y_train = torch.tensor(X[train_idx]), torch.tensor(y[train_idx])
X_val, y_val = torch.tensor(X[val_idx]), torch.tensor(y[val_idx])

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=128, shuffle=False)

# 2. Define Value MLP (648 -> 64 -> 32 -> 1 with Tanh)
class ValueMLP(nn.Module):
    def __init__(self, in_features=648, hidden1=64, hidden2=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
            nn.Tanh() # Output in [-1.0, 1.0]
        )

    def forward(self, x):
        return self.net(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training on device: {device}")
model = ValueMLP().to(device)

criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-5)

print("\n--- Training Value MLP (40 Epochs) ---")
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
    correct_sign = 0
    with torch.no_grad():
        for bx, by in val_loader:
            bx, by = bx.to(device), by.to(device)
            out = model(bx)
            loss = criterion(out, by)
            val_loss += loss.item() * len(bx)
            # Accuracy of predicting the winner (sign match)
            correct_sign += torch.sum((out * by) > 0).item()

    val_loss = val_loss / len(X_val)
    val_acc = (correct_sign / len(X_val)) * 100.0

    if epoch % 5 == 0 or epoch == 1 or epoch == 40:
        print(f"Epoch {epoch:2d}/40 | Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f} | Sign Accuracy: {val_acc:.2f}% | LR: {scheduler.get_last_lr()[0]:.6f}")

# 3. Export weights to python format for pure stdlib inference
model.eval().cpu()
torch.save(model.state_dict(), 'training/value_mlp.pt')

# Extract weights as nested lists
weights_code = "# Auto-generated Value MLP weights (648 -> 64 -> 32 -> 1)\n"
weights_code += f"VW1 = {model.net[0].weight.detach().numpy().round(5).tolist()}\n"
weights_code += f"VB1 = {model.net[0].bias.detach().numpy().round(5).tolist()}\n"
weights_code += f"VW2 = {model.net[2].weight.detach().numpy().round(5).tolist()}\n"
weights_code += f"VB2 = {model.net[2].bias.detach().numpy().round(5).tolist()}\n"
weights_code += f"VW3 = {model.net[4].weight.detach().numpy().round(5).tolist()}\n"
weights_code += f"VB3 = {model.net[4].bias.detach().numpy().round(5).tolist()}\n"

with open('training/value_weights.py', 'w', encoding='utf-8') as f:
    f.write(weights_code)

print("\nValue model saved to 'training/value_mlp.pt' and weights exported to 'training/value_weights.py'!")
