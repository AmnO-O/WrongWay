"""End-to-End DAgger Training Pipeline for Wrongway Arena.
Collects expert demonstrations against WebBot Hard (Oracle),
applies horizontal symmetry augmentation, trains the Policy MLP,
and exports compressed tournament-ready weights.
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import concurrent.futures

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import environment
import submissions.web_bot_hard as web_bot_hard
import submissions.relative_hybrid_master as hybrid_bot
from training.dataset_generator import encode_state_canonical

DELTA_TO_IDX = {
    (-1, 0): 0, (0, 1): 1, (0, -1): 2, (1, 0): 3,
    (-2, 0): 4, (0, -2): 5, (0, 2): 6, (2, 0): 7,
    (-1, -1): 8, (-1, 1): 9, (1, -1): 10, (1, 1): 11
}
IDX_TO_DELTA = {v: k for k, v in DELTA_TO_IDX.items()}

def action_to_relative_index(action: dict, my_pos: tuple, flip_v: bool) -> int:
    act_type = action.get("type")
    if act_type == "move":
        tr, tc = action["to"]
        mr, mc = my_pos
        if flip_v:
            tr = 8 - tr
            mr = 8 - mr
        dr, dc = tr - mr, tc - mc
        return DELTA_TO_IDX.get((dr, dc), 0)
    elif act_type == "wall":
        orientation = action["orientation"]
        r = action["row"]
        c = action["col"]
        if flip_v:
            r = 7 - r
        if orientation == "H":
            return 12 + r * 8 + c
        else:
            return 12 + 64 + r * 8 + c
    return 0

def augment_horizontal_flip(states, actions):
    N = len(states)
    flipped_states = np.zeros_like(states)
    flipped_actions = np.zeros_like(actions)

    for c in range(8):
        flipped_states[:, c] = np.flip(states[:, c], axis=2)

    for i in range(N):
        act = actions[i]
        if act < 12:
            dr, dc = IDX_TO_DELTA[act]
            flipped_actions[i] = DELTA_TO_IDX.get((dr, -dc), act)
        elif act < 76:
            w_idx = act - 12
            r, c = w_idx // 8, w_idx % 8
            flipped_actions[i] = 12 + (r * 8 + (7 - c))
        else:
            w_idx = act - 76
            r, c = w_idx // 8, w_idx % 8
            flipped_actions[i] = 76 + (r * 8 + (7 - c))

    return np.concatenate([states, flipped_states], axis=0), np.concatenate([actions, flipped_actions], axis=0)

def run_single_game(game_idx: int, num_games: int):
    t0 = time.perf_counter()
    hybrid_is_p0 = (game_idx % 2 == 0)
    env = environment.Environment(max_turns=300, starting_player=0)
    obs = env.get_observation()

    game_states = []
    game_actions = []
    turn_count = 0

    while not env.done and turn_count < 160:
        turn_count += 1
        cur_p = env.current_player
        is_hybrid_turn = (cur_p == 0 and hybrid_is_p0) or (cur_p == 1 and not hybrid_is_p0)

        flip_v = (obs["you"]["goal_row"] == 8)
        s_tensor = encode_state_canonical(obs)
        my_pos = tuple(obs["you"]["position"])

        expert_act = web_bot_hard.choose_action(obs)
        rel_act_idx = action_to_relative_index(expert_act, my_pos, flip_v)

        game_states.append(s_tensor)
        game_actions.append(rel_act_idx)

        act = hybrid_bot.choose_action(obs) if is_hybrid_turn else expert_act
        env.step(act)
        if not env.done:
            obs = env.get_observation()

    winner = env.winner
    hybrid_win = (winner == 0 and hybrid_is_p0) or (winner == 1 and not hybrid_is_p0)
    dur = time.perf_counter() - t0

    return {
        "states": game_states,
        "actions": game_actions,
        "hybrid_win": hybrid_win,
        "turns": turn_count,
        "dur": dur
    }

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

def train_pipeline(num_games: int = 50, epochs: int = 40):
    print("=" * 70)
    print(f"[*] STARTING DAGGER TRAINING PIPELINE ({num_games} Games, {epochs} Epochs)")
    print("=" * 70)

    workers = min(12, os.cpu_count() or 4)
    all_states, all_actions = [], []
    wins = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_single_game, i, num_games) for i in range(num_games)]
        for i, f in enumerate(concurrent.futures.as_completed(futures), 1):
            res = f.result()
            all_states.extend(res["states"])
            all_actions.extend(res["actions"])
            if res["hybrid_win"]:
                wins += 1
            if i % 10 == 0 or i == num_games:
                print(f"  [{i:3d}/{num_games}] Games collected | Wins: {wins}/{i} ({wins*100/i:.1f}%)")

    raw_s = np.array(all_states, dtype=np.float32)
    raw_a = np.array(all_actions, dtype=np.int64)
    aug_s, aug_a = augment_horizontal_flip(raw_s, raw_a)
    print(f"\n[*] Total samples after horizontal symmetry: {len(aug_s)}")

    # Consensus Majority Filter
    state_dict = {}
    for i in range(len(aug_s)):
        sb = aug_s[i].tobytes()
        act = int(aug_a[i])
        if sb not in state_dict:
            state_dict[sb] = {}
        state_dict[sb][act] = state_dict[sb].get(act, 0) + 1

    consensus_act = {sb: max(counts.items(), key=lambda x: x[1])[0] for sb, counts in state_dict.items()}
    for i in range(len(aug_s)):
        aug_a[i] = consensus_act[aug_s[i].tobytes()]

    # Train PyTorch Policy
    X = aug_s.reshape(len(aug_s), -1)
    y = aug_a
    indices = np.random.permutation(len(X))
    split = int(0.9 * len(X))

    X_train, y_train = torch.tensor(X[indices[:split]]), torch.tensor(y[indices[:split]])
    X_val, y_val = torch.tensor(X[indices[split:]]), torch.tensor(y[indices[split:]])

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=128, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PolicyMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    print("\n--- Training Policy MLP ---")
    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            top1, top3 = 0, 0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(device), by.to(device)
                    out = model(bx)
                    preds = torch.topk(out, k=3, dim=1).indices
                    top1 += torch.sum(preds[:, 0] == by).item()
                    top3 += torch.sum(preds == by.unsqueeze(1)).item()
            print(f"Epoch {epoch:2d}/{epochs} | Top-1: {top1*100/len(X_val):.2f}% | Top-3: {top3*100/len(X_val):.2f}%")

    # Export weights
    model.eval().cpu()
    weights_code = "# Auto-generated Policy weights\n"
    weights_code += f"PW1 = {model.net[0].weight.detach().numpy().round(5).tolist()}\n"
    weights_code += f"PB1 = {model.net[0].bias.detach().numpy().round(5).tolist()}\n"
    weights_code += f"PW2 = {model.net[2].weight.detach().numpy().round(5).tolist()}\n"
    weights_code += f"PB2 = {model.net[2].bias.detach().numpy().round(5).tolist()}\n"

    out_weights = Path(__file__).resolve().parent / "pure_web_relative_weights.py"
    with open(out_weights, "w", encoding="utf-8") as f:
        f.write(weights_code)
    print(f"\n[+] Weights successfully exported to '{out_weights}'!")

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    train_pipeline(num_games=n)
