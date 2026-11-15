"""Curriculum Reinforcement Learning (REINFORCE with Potential-Based BFS Reward Shaping)
Opponent Distribution:
- 70% vs Grandmaster WebBot Hard (Oracle opponent)
- 30% vs Self-Play (Current Policy against its clone)

Features:
- Action Masking (140 discrete relative actions)
- Potential-Based Reward Shaping (BFS distance differential + wall waste penalty)
- Multi-processing parallel rollouts (12 CPU workers)
- Warm-Start from pre-trained Grandmaster Policy
"""

import os
import sys
import time
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import concurrent.futures

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import environment
import submissions.web_bot_hard as web_bot_hard
from training.dataset_generator import encode_state_canonical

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

DELTA_TO_IDX = {
    (-1, 0): 0, (0, 1): 1, (0, -1): 2, (1, 0): 3,
    (-2, 0): 4, (0, -2): 5, (0, 2): 6, (2, 0): 7,
    (-1, -1): 8, (-1, 1): 9, (1, -1): 10, (1, 1): 11
}
IDX_TO_DELTA = {v: k for k, v in DELTA_TO_IDX.items()}

def get_legal_action_mask(obs):
    mask = [False] * 140
    my_r, my_c = obs["you"]["position"]
    flip_v = (obs["you"]["goal_row"] == 8)

    for to_r, to_c in obs["legal_moves"]:
        dr = (my_r - to_r) if flip_v else (to_r - my_r)
        dc = to_c - my_c
        idx = DELTA_TO_IDX.get((dr, dc), None)
        if idx is not None:
            mask[idx] = True

    for wall in obs["legal_walls"]:
        orientation = wall["orientation"]
        r, c = wall["row"], wall["col"]
        wr = (7 - r) if flip_v else r
        wc = c
        idx = (12 + wr * 8 + wc) if orientation == "H" else (12 + 64 + wr * 8 + wc)
        if 0 <= idx < 140:
            mask[idx] = True

    return mask

def index_to_action(idx, obs):
    my_r, my_c = obs["you"]["position"]
    flip_v = (obs["you"]["goal_row"] == 8)

    if idx < 12:
        dr, dc = IDX_TO_DELTA[idx]
        to_r = (my_r - dr) if flip_v else (my_r + dr)
        to_c = my_c + dc
        return {"type": "move", "to": [to_r, to_c]}
    elif idx < 76:
        w_idx = idx - 12
        wr, wc = w_idx // 8, w_idx % 8
        r = (7 - wr) if flip_v else wr
        return {"type": "wall", "orientation": "H", "row": r, "col": wc}
    else:
        w_idx = idx - 76
        wr, wc = w_idx // 8, w_idx % 8
        r = (7 - wr) if flip_v else wr
        return {"type": "wall", "orientation": "V", "row": r, "col": wc}

def play_one_curriculum_episode(model_weights_path, episode_id):
    """Plays 1 match: 70% vs WebBot Hard, 30% vs Self-Play."""
    model = PolicyMLP(in_features=648, hidden=96, num_actions=140)
    if os.path.exists(model_weights_path):
        model.load_state_dict(torch.load(model_weights_path, map_location="cpu"))
    model.eval()

    is_self_play = (random.random() < 0.30)
    agent_player = episode_id % 2  # Alternate P0 / P1

    env = environment.Environment(max_turns=300, starting_player=0)
    obs = env.get_observation()

    trajectories = []  # list of (state, action_idx, shaped_reward)
    turn_count = 0

    while not env.done and turn_count < 150:
        turn_count += 1
        cur_p = env.current_player
        is_rl_turn = is_self_play or (cur_p == agent_player)

        # Potential before action: Phi(s) = d_opp - d_me
        d_me_before = obs["distances"][obs["you"]["position"][0]][obs["you"]["position"][1]]
        d_op_before = obs["distances"][obs["opponent"]["position"][0]][obs["opponent"]["position"][1]]
        phi_before = (d_op_before - d_me_before)

        if is_rl_turn:
            s_tensor = encode_state_canonical(obs)
            x = torch.tensor(s_tensor.reshape(1, -1), dtype=torch.float32)

            with torch.no_grad():
                logits = model(x).squeeze(0).numpy()

            mask = get_legal_action_mask(obs)
            legal_indices = [i for i, m in enumerate(mask) if m]

            if not legal_indices:
                act = {"type": "move", "to": obs["legal_moves"][0]} if obs["legal_moves"] else {"type": "pass"}
                env.step(act)
                if not env.done:
                    obs = env.get_observation()
                continue

            masked_logits = np.full_like(logits, -1e9)
            for i in legal_indices:
                masked_logits[i] = logits[i]

            # Softmax with exploration temperature
            exp_logits = np.exp((masked_logits - np.max(masked_logits)) / 1.0)
            probs = exp_logits / np.sum(exp_logits)
            chosen_idx = np.random.choice(len(probs), p=probs)
            act = index_to_action(chosen_idx, obs)

            env.step(act)
            if not env.done:
                next_obs = env.get_observation()
                # Potential after action: Phi(s')
                d_me_after = next_obs["distances"][next_obs["opponent"]["position"][0]][next_obs["opponent"]["position"][1]]
                d_op_after = next_obs["distances"][next_obs["you"]["position"][0]][next_obs["you"]["position"][1]]
                phi_after = (d_op_after - d_me_after)
                obs = next_obs
            else:
                phi_after = phi_before

            # Shaped reward: 0.1 * Delta_Phi
            step_reward = 0.10 * (phi_after - phi_before)

            # Penalize useless wall placements (wall placed but opponent distance did not increase)
            if act["type"] == "wall" and (d_op_after <= d_op_before):
                step_reward -= 0.15

            trajectories.append((s_tensor, chosen_idx, cur_p, step_reward))
        else:
            # Grandmaster Oracle turn
            act = web_bot_hard.choose_action(obs)
            env.step(act)
            if not env.done:
                obs = env.get_observation()

    winner = env.winner
    agent_won = (winner == agent_player) if not is_self_play else (winner is not None)

    # Compute discounted cumulative returns
    final_records = []
    gamma = 0.98

    # Process rewards for each player
    for p in ([0, 1] if is_self_play else [agent_player]):
        p_steps = [t for t in trajectories if t[2] == p]
        T = len(p_steps)
        if T == 0:
            continue

        # Terminal reward: +1.0 for win, -1.0 for loss
        terminal = 1.0 if winner == p else (-1.0 if winner is not None else 0.0)

        # Backward return accumulation: G_t = r_t + gamma * G_{t+1}
        G = terminal
        returns = [0.0] * T
        for t in reversed(range(T)):
            G = p_steps[t][3] + gamma * G
            returns[t] = G

        for t in range(T):
            final_records.append((p_steps[t][0], p_steps[t][1], returns[t]))

    return {
        "episode_id": episode_id,
        "is_self_play": is_self_play,
        "agent_won": agent_won,
        "turns": turn_count,
        "records": final_records
    }

def train_curriculum_rl(num_episodes=100, batch_size=20, lr=1e-4):
    print("=" * 72)
    print(f"[*] LAUNCHING CURRICULUM REINFORCEMENT LEARNING")
    print(f"    • Mix: 70% vs WebBot Hard (Oracle) | 30% vs Self-Play")
    print(f"    • Potential-Based BFS Reward Shaping (Dense Gradient)")
    print(f"    • Total Episodes: {num_episodes} (Batch: {batch_size})")
    print("=" * 72)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PolicyMLP(in_features=648, hidden=96, num_actions=140).to(device)

    # Warm-Start from pre-trained Grandmaster weights
    from training.pure_web_relative_weights import PW1, PB1, PW2, PB2
    model.net[0].weight.data = torch.tensor(PW1, dtype=torch.float32)
    model.net[0].bias.data = torch.tensor(PB1, dtype=torch.float32)
    model.net[2].weight.data = torch.tensor(PW2, dtype=torch.float32)
    model.net[2].bias.data = torch.tensor(PB2, dtype=torch.float32)
    print("[*] Successfully Warm-Started from Grandmaster 85k weights!")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    workers = min(12, os.cpu_count() or 4)

    temp_weights = "training/temp_curriculum_model.pt"
    torch.save(model.state_dict(), temp_weights)

    num_iterations = num_episodes // batch_size
    t_start = time.perf_counter()

    for it in range(1, num_iterations + 1):
        t0 = time.perf_counter()
        batch_records = []
        vs_web_wins = 0
        vs_web_total = 0

        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(play_one_curriculum_episode, temp_weights, (it - 1) * batch_size + i)
                for i in range(batch_size)
            ]
            for f in concurrent.futures.as_completed(futures):
                res = f.result()
                batch_records.extend(res["records"])
                if not res["is_self_play"]:
                    vs_web_total += 1
                    if res["agent_won"]:
                        vs_web_wins += 1

        states = torch.tensor(
            np.array([r[0].reshape(-1) for r in batch_records]), dtype=torch.float32, device=device
        )
        actions = torch.tensor(
            np.array([r[1] for r in batch_records]), dtype=torch.long, device=device
        )
        returns = torch.tensor(
            np.array([r[2] for r in batch_records]), dtype=torch.float32, device=device
        )

        # Advantage normalization (variance reduction)
        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Policy Gradient loss
        model.train()
        optimizer.zero_grad()
        logits = model(states)
        log_probs = nn.functional.log_softmax(logits, dim=1)
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        loss = -(action_log_probs * advantages).mean()
        loss.backward()
        optimizer.step()

        # Update weights for next iteration
        torch.save(model.state_dict(), temp_weights)

        elapsed_it = time.perf_counter() - t0
        win_rate_str = f"{vs_web_wins}/{vs_web_total} ({vs_web_wins*100/max(1,vs_web_total):.1f}%)"
        print(
            f"Iter {it:2d}/{num_iterations} | Samples: {len(batch_records):4d} | "
            f"Vs WebBot Wins: {win_rate_str:13s} | Loss: {loss.item():.4f} | Time: {elapsed_it:.1f}s",
            flush=True
        )

    # Export final weights
    weights_code = "# Auto-generated Policy weights after Curriculum RL (70% WebBot / 30% Self-Play)\n"
    weights_code += f"PW1 = {model.net[0].weight.detach().cpu().numpy().round(5).tolist()}\n"
    weights_code += f"PB1 = {model.net[0].bias.detach().cpu().numpy().round(5).tolist()}\n"
    weights_code += f"PW2 = {model.net[2].weight.detach().cpu().numpy().round(5).tolist()}\n"
    weights_code += f"PB2 = {model.net[2].bias.detach().cpu().numpy().round(5).tolist()}\n"

    out_path = "training/rl_curriculum_weights.py"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(weights_code)

    if os.path.exists(temp_weights):
        os.remove(temp_weights)

    print("=" * 72)
    print(f"[+] CURRICULUM RL COMPLETED IN {time.perf_counter() - t_start:.1f}s!")
    print(f"[*] Exported RL weights to '{out_path}'.")
    print("=" * 72)

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    train_curriculum_rl(num_episodes=n, batch_size=20)
