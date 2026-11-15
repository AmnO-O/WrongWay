"""Search-Guided Expert Iteration (AlphaZero-style Policy Fine-Tuning).
Plays competitive matches between Hybrid Minimax Agent and WebBot Hard Grandmaster,
collects deep search decisions, and distills them back into PolicyMLP.
"""

import os
import sys
import time
import zlib
import base64
import struct
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import concurrent.futures

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import environment
import submissions.relative_hybrid_master as hybrid_bot
import submissions.web_bot_hard as web_bot_hard
from training.dataset_generator import encode_state_canonical

DELTA_TO_IDX = {
    (-1, 0): 0, (0, 1): 1, (0, -1): 2, (1, 0): 3,
    (-2, 0): 4, (0, -2): 5, (0, 2): 6, (2, 0): 7,
    (-1, -1): 8, (-1, 1): 9, (1, -1): 10, (1, 1): 11
}

def action_to_index(action, obs):
    my_r, my_c = obs["you"]["position"]
    flip_v = (obs["you"]["goal_row"] == 8)
    if action["type"] == "move":
        to_r, to_c = action["to"]
        dr = (my_r - to_r) if flip_v else (to_r - my_r)
        dc = to_c - my_c
        return DELTA_TO_IDX.get((dr, dc), None)
    elif action["type"] == "wall":
        orientation = action["orientation"]
        r, c = action["row"], action["col"]
        wr = (7 - r) if flip_v else r
        wc = c
        if orientation == "H":
            return 12 + wr * 8 + wc
        else:
            return 12 + 64 + wr * 8 + wc
    return None

def play_one_search_game(game_id):
    hybrid_p = game_id % 2
    env = environment.Environment(max_turns=300, starting_player=0)
    obs = env.get_observation()

    hybrid_moves = []
    web_moves = []
    turn_count = 0

    while not env.done and turn_count < 140:
        turn_count += 1
        cur_p = env.current_player
        s_tensor = encode_state_canonical(obs)

        if cur_p == hybrid_p:
            act = hybrid_bot.choose_action(obs)
            a_idx = action_to_index(act, obs)
            if a_idx is not None:
                hybrid_moves.append((s_tensor.reshape(-1), a_idx))
            env.step(act)
        else:
            act = web_bot_hard.choose_action(obs)
            a_idx = action_to_index(act, obs)
            if a_idx is not None:
                web_moves.append((s_tensor.reshape(-1), a_idx))
            env.step(act)

        if not env.done:
            obs = env.get_observation()

    winner = env.winner
    hybrid_won = (winner == hybrid_p)

    return {
        "game_id": game_id,
        "hybrid_player": hybrid_p,
        "winner": winner,
        "hybrid_won": hybrid_won,
        "hybrid_moves": hybrid_moves,
        "web_moves": web_moves,
        "turns": turn_count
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

def run_search_guided_rl(num_games=40, epochs=25, lr=2e-4):
    print("=" * 76)
    print("  🏆 SEARCH-GUIDED EXPERT ITERATION (ALPHAZERO-STYLE RL)")
    print(f"  • Rollout: {num_games} Full Matches (Hybrid Minimax vs WebBot Hard)")
    print(f"  • Multi-core: 12 Parallel CPU Workers")
    print(f"  • Target: Distill Minimax & Grandmaster search decisions into Policy")
    print("=" * 76, flush=True)

    workers = min(12, os.cpu_count() or 4)
    t0 = time.perf_counter()

    hybrid_wins = 0
    all_samples = []

    print("[*] Generating match rollouts...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(play_one_search_game, gid) for gid in range(num_games)]
        for f in concurrent.futures.as_completed(futures):
            res = f.result()
            if res["hybrid_won"]:
                hybrid_wins += 1
                # High-weight for winning moves
                for s, a in res["hybrid_moves"]:
                    all_samples.append((s, a, 2.0))
            else:
                for s, a in res["hybrid_moves"]:
                    all_samples.append((s, a, 1.0))

            # Also learn from WebBot moves (Oracle guidance)
            for s, a in res["web_moves"]:
                all_samples.append((s, a, 1.5))

    elapsed_rollout = time.perf_counter() - t0
    win_rate = (hybrid_wins * 100.0 / num_games)
    print(f"[+] Rollouts Complete in {elapsed_rollout:.1f}s!")
    print(f"    Hybrid Wins: {hybrid_wins}/{num_games} ({win_rate:.1f}%)")
    print(f"    Collected {len(all_samples):,} search-distillation samples.", flush=True)

    # Convert to Tensors
    X_list = [s[0] for s in all_samples]
    y_list = [s[1] for s in all_samples]
    w_list = [s[2] for s in all_samples]

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    weights = np.array(w_list, dtype=np.float32)

    # Train / Val Split (85 / 15)
    indices = np.arange(len(X))
    np.random.seed(42)
    np.random.shuffle(indices)
    split = int(len(X) * 0.85)
    train_idx, val_idx = indices[:split], indices[split:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PolicyMLP(in_features=648, hidden=96, num_actions=140).to(device)

    # Warm-start
    from training.pure_web_relative_weights import PW1, PB1, PW2, PB2
    model.net[0].weight.data = torch.tensor(PW1, dtype=torch.float32)
    model.net[0].bias.data = torch.tensor(PB1, dtype=torch.float32)
    model.net[2].weight.data = torch.tensor(PW2, dtype=torch.float32)
    model.net[2].bias.data = torch.tensor(PB2, dtype=torch.float32)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(reduction='none')

    X_train = torch.tensor(X[train_idx], device=device)
    y_train = torch.tensor(y[train_idx], device=device)
    w_train = torch.tensor(weights[train_idx], device=device)

    X_val = torch.tensor(X[val_idx], device=device)
    y_val = torch.tensor(y[val_idx], device=device)

    print("\n[*] Fine-Tuning Policy Network with Cosine Annealing...", flush=True)
    batch_size = 256
    num_train = len(train_idx)
    num_batches = (num_train + batch_size - 1) // batch_size

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(num_train, device=device)
        total_loss = 0.0

        for b in range(num_batches):
            b_idx = perm[b * batch_size : (b + 1) * batch_size]
            bx, by, bw = X_train[b_idx], y_train[b_idx], w_train[b_idx]

            optimizer.zero_grad()
            out = model(bx)
            loss_raw = criterion(out, by)
            loss = (loss_raw * bw).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(b_idx)

        train_loss = total_loss / num_train

        # Eval
        model.eval()
        with torch.no_grad():
            val_out = model(X_val)
            val_loss = criterion(val_out, y_val).mean().item()
            pred_top1 = val_out.argmax(dim=1)
            acc_top1 = (pred_top1 == y_val).float().mean().item() * 100.0
            _, top3_idx = val_out.topk(3, dim=1)
            acc_top3 = (top3_idx == y_val.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0

        if ep % 5 == 0 or ep == epochs:
            print(f"  Epoch [{ep:2d}/{epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Top-1: {acc_top1:.2f}% | Top-3: {acc_top3:.2f}%", flush=True)

    # Export updated weights
    pw1 = model.net[0].weight.detach().cpu().numpy().round(5).tolist()
    pb1 = model.net[0].bias.detach().cpu().numpy().round(5).tolist()
    pw2 = model.net[2].weight.detach().cpu().numpy().round(5).tolist()
    pb2 = model.net[2].bias.detach().cpu().numpy().round(5).tolist()

    w_file = "training/pure_web_relative_weights.py"
    with open(w_file, "w", encoding="utf-8") as f:
        f.write("# Auto-generated after Search-Guided AlphaZero Distillation\n")
        f.write(f"PW1 = {pw1}\nPB1 = {pb1}\nPW2 = {pw2}\nPB2 = {pb2}\n")
    print(f"\n[+] Updated weights saved to '{w_file}'.")

    # Update relative_hybrid_master.py
    master_path = "submissions/relative_hybrid_master.py"
    with open(master_path, "r", encoding="utf-8") as f:
        content = f.read()

    idx_pw1 = content.find("PW1 = ")
    idx_end = content.find("\nDELTA_MAP = ")
    if idx_pw1 != -1 and idx_end != -1:
        new_w_block = f"PW1 = {pw1}\nPB1 = {pb1}\nPW2 = {pw2}\nPB2 = {pb2}"
        new_content = content[:idx_pw1] + new_w_block + content[idx_end:]
        with open(master_path, "w", encoding="utf-8") as f:
            f.write(new_content)
        print(f"[+] Updated '{master_path}' with newly fine-tuned weights.")

    # Re-compress to relative_hybrid_zip.py
    zip_path = "submissions/relative_hybrid_zip.py"
    compress_master_to_zip(master_path, zip_path, pw1, pb1, pw2, pb2)
    print(f"[+] Re-packaged '{zip_path}'.")

def compress_master_to_zip(master_path, zip_path, pw1, pb1, pw2, pb2):
    pw1_arr = np.array(pw1, dtype=np.float16)
    pb1_arr = np.array(pb1, dtype=np.float16)
    pw2_arr = np.array(pw2, dtype=np.float16)
    pb2_arr = np.array(pb2, dtype=np.float16)

    raw_bytes = pw1_arr.tobytes() + pb1_arr.tobytes() + pw2_arr.tobytes() + pb2_arr.tobytes()
    comp_bytes = zlib.compress(raw_bytes, level=9)
    b64_str = base64.b64encode(comp_bytes).decode('ascii')

    with open(master_path, "r", encoding="utf-8") as f:
        master_code = f.read()

    idx_start = master_code.find("PW1 = ")
    idx_end = master_code.find("\nDELTA_MAP = ")

    header_block = f'''import base64
import struct
import zlib

_B64_WEIGHTS = (
"{b64_str}"
)

def _load_compressed_weights():
    raw = zlib.decompress(base64.b64decode(_B64_WEIGHTS))
    n_w1 = 96 * 648
    n_b1 = 96
    n_w2 = 140 * 96
    n_b2 = 140
    
    total_floats = n_w1 + n_b1 + n_w2 + n_b2
    all_floats = struct.unpack(f"{{total_floats}}e", raw)
    
    offset = 0
    w1_vals = all_floats[offset : offset + n_w1]
    offset += n_w1
    b1_vals = list(all_floats[offset : offset + n_b1])
    offset += n_b1
    w2_vals = all_floats[offset : offset + n_w2]
    offset += n_w2
    b2_vals = list(all_floats[offset : offset + n_b2])
    
    w1 = [list(w1_vals[i * 648 : (i + 1) * 648]) for i in range(96)]
    w2 = [list(w2_vals[i * 96 : (i + 1) * 96]) for i in range(140)]
    
    return w1, b1_vals, w2, b2_vals

PW1, PB1, PW2, PB2 = _load_compressed_weights()
'''
    zip_code = master_code[:idx_start] + header_block + master_code[idx_end:]
    with open(zip_path, "w", encoding="utf-8") as f:
        f.write(zip_code)

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    run_search_guided_rl(num_games=n)
