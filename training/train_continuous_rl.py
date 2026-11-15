"""Continuous Reinforcement Learning Pipeline for Quoridor.
Features:
- Continuous iterations of 50-game parallel rollouts on 12 CPU workers.
- 70% vs WebBot Hard (Oracle), 30% Self-Play.
- Potential-Based BFS Reward Shaping + Step Penalty.
- Temperature Annealing (from 0.6 down to 0.25) to eliminate random blunder moves.
- PPO/REINFORCE with Advantage Normalization & Entropy Regularization.
- Auto-checkpointing the best weights to 'training/best_rl_weights.pt' and 'training/best_rl_weights.py'.
"""

import os
import sys
import time
import math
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

def play_one_rl_episode(model_weights_path, episode_id, temperature=0.35):
    model = PolicyMLP(in_features=648, hidden=96, num_actions=140)
    if os.path.exists(model_weights_path):
        model.load_state_dict(torch.load(model_weights_path, map_location="cpu"))
    model.eval()

    is_self_play = (random.random() < 0.30)
    agent_player = episode_id % 2

    env = environment.Environment(max_turns=300, starting_player=0)
    obs = env.get_observation()

    trajectories = []
    turn_count = 0

    while not env.done and turn_count < 140:
        turn_count += 1
        cur_p = env.current_player
        is_rl_turn = is_self_play or (cur_p == agent_player)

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

            # Softmax with temperature
            t = max(0.15, temperature)
            scaled = (masked_logits - np.max(masked_logits)) / t
            exp_logits = np.exp(np.clip(scaled, -50.0, 50.0))
            sum_exp = np.sum(exp_logits)
            if sum_exp > 0:
                probs = exp_logits / sum_exp
            else:
                probs = np.zeros_like(exp_logits)
                probs[legal_indices[0]] = 1.0

            chosen_idx = np.random.choice(len(probs), p=probs)
            act = index_to_action(chosen_idx, obs)

            env.step(act)
            if not env.done:
                next_obs = env.get_observation()
                d_me_after = next_obs["distances"][next_obs["opponent"]["position"][0]][next_obs["opponent"]["position"][1]]
                d_op_after = next_obs["distances"][next_obs["you"]["position"][0]][next_obs["you"]["position"][1]]
                phi_after = (d_op_after - d_me_after)
                obs = next_obs
            else:
                phi_after = phi_before
                d_op_after = d_op_before

            # Dense Reward Shaping:
            # 1. Delta phi gives credit for advancing or hindering opponent
            step_reward = 0.15 * (phi_after - phi_before) - 0.01  # -0.01 step penalty
            if act["type"] == "wall" and (d_op_after <= d_op_before):
                step_reward -= 0.20  # punish futile walls

            trajectories.append((s_tensor, chosen_idx, cur_p, step_reward))
        else:
            act = web_bot_hard.choose_action(obs)
            env.step(act)
            if not env.done:
                obs = env.get_observation()

    winner = env.winner
    agent_won = (winner == agent_player) if not is_self_play else (winner is not None)

    final_records = []
    gamma = 0.98

    for p in ([0, 1] if is_self_play else [agent_player]):
        p_steps = [t for t in trajectories if t[2] == p]
        T = len(p_steps)
        if T == 0:
            continue

        terminal = 2.0 if winner == p else (-2.0 if winner is not None else 0.0)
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

def play_greedy_eval_match(model_weights_path, match_id):
    """Greedy evaluation match vs WebBot Hard (no temperature, deterministic best)."""
    model = PolicyMLP(in_features=648, hidden=96, num_actions=140)
    if os.path.exists(model_weights_path):
        model.load_state_dict(torch.load(model_weights_path, map_location="cpu"))
    model.eval()

    agent_p = match_id % 2
    env = environment.Environment(max_turns=300, starting_player=0)
    obs = env.get_observation()

    turn_count = 0
    while not env.done and turn_count < 150:
        turn_count += 1
        if env.current_player == agent_p:
            s_tensor = encode_state_canonical(obs)
            x = torch.tensor(s_tensor.reshape(1, -1), dtype=torch.float32)
            with torch.no_grad():
                logits = model(x).squeeze(0).numpy()

            mask = get_legal_action_mask(obs)
            legal_indices = [i for i, m in enumerate(mask) if m]
            if not legal_indices:
                act = {"type": "move", "to": obs["legal_moves"][0]} if obs["legal_moves"] else {"type": "pass"}
            else:
                best_idx = max(legal_indices, key=lambda idx: logits[idx])
                act = index_to_action(best_idx, obs)
            env.step(act)
        else:
            act = web_bot_hard.choose_action(obs)
            env.step(act)

        if not env.done:
            obs = env.get_observation()

    return (env.winner == agent_p)

def run_continuous_rl(total_iterations=20, batch_size=50, lr=1.5e-4):
    print("=" * 76)
    print("  🚀 CONTINUOUS REINFORCEMENT LEARNING PIPELINE LAUNCHED")
    print(f"  • Iterations: {total_iterations} | Batch Size: {batch_size} games/iter")
    print(f"  • Total Planned Episodes: {total_iterations * batch_size}")
    print(f"  • Parallel Workers: {min(12, os.cpu_count() or 4)} CPU cores")
    print(f"  • Reward: Dense Potential BFS Shaping (ΔD_opp - ΔD_me) + Win/Loss (±2.0)")
    print(f"  • Exploration: Annealed Temperature Softmax (0.50 -> 0.20)")
    print("=" * 76, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PolicyMLP(in_features=648, hidden=96, num_actions=140).to(device)

    # Warm start
    from training.pure_web_relative_weights import PW1, PB1, PW2, PB2
    model.net[0].weight.data = torch.tensor(PW1, dtype=torch.float32)
    model.net[0].bias.data = torch.tensor(PB1, dtype=torch.float32)
    model.net[2].weight.data = torch.tensor(PW2, dtype=torch.float32)
    model.net[2].bias.data = torch.tensor(PB2, dtype=torch.float32)
    print("[*] Policy successfully warm-started from 85k Grandmaster consensus weights.")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    workers = min(12, os.cpu_count() or 4)

    temp_weights = "training/temp_continuous_rl.pt"
    best_weights = "training/best_continuous_rl.pt"
    torch.save(model.state_dict(), temp_weights)
    torch.save(model.state_dict(), best_weights)

    cum_web_wins = 0
    cum_web_games = 0
    best_eval_rate = -1.0
    t_pipeline_start = time.perf_counter()

    for it in range(1, total_iterations + 1):
        t0 = time.perf_counter()
        
        # Temperature decays each iteration
        progress = (it - 1) / max(1, total_iterations - 1)
        temp = 0.50 * (1.0 - 0.60 * progress) # 0.50 -> 0.20

        batch_records = []
        iter_web_wins = 0
        iter_web_games = 0

        # 1. Parallel Rollouts
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(play_one_rl_episode, temp_weights, (it - 1) * batch_size + i, temp)
                for i in range(batch_size)
            ]
            for f in concurrent.futures.as_completed(futures):
                res = f.result()
                batch_records.extend(res["records"])
                if not res["is_self_play"]:
                    iter_web_games += 1
                    if res["agent_won"]:
                        iter_web_wins += 1

        cum_web_wins += iter_web_wins
        cum_web_games += iter_web_games

        # 2. Policy Gradient Update
        states = torch.tensor(
            np.array([r[0].reshape(-1) for r in batch_records]), dtype=torch.float32, device=device
        )
        actions = torch.tensor(
            np.array([r[1] for r in batch_records]), dtype=torch.long, device=device
        )
        returns = torch.tensor(
            np.array([r[2] for r in batch_records]), dtype=torch.float32, device=device
        )

        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)

        model.train()
        optimizer.zero_grad()
        logits = model(states)
        log_probs = nn.functional.log_softmax(logits, dim=1)
        probs = nn.functional.softmax(logits, dim=1)
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Policy loss + small entropy regularization to preserve healthy distribution
        entropy = -(probs * log_probs).sum(dim=1).mean()
        policy_loss = -(action_log_probs * advantages).mean()
        loss = policy_loss - 0.005 * entropy

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        torch.save(model.state_dict(), temp_weights)
        elapsed_it = time.perf_counter() - t0

        train_rate = (iter_web_wins * 100.0 / max(1, iter_web_games))
        tot_rate = (cum_web_wins * 100.0 / max(1, cum_web_games))

        print(
            f"Iter [{it:02d}/{total_iterations}] Temp: {temp:.2f} | "
            f"Batch vs Web: {iter_web_wins:2d}/{iter_web_games:2d} ({train_rate:4.1f}%) | "
            f"Total: {cum_web_wins:3d}/{cum_web_games:3d} ({tot_rate:4.1f}%) | "
            f"Loss: {loss.item():+.4f} | Time: {elapsed_it:.1f}s",
            flush=True
        )

        # 3. Periodic Evaluation (every 5 iterations)
        if it % 5 == 0 or it == total_iterations:
            print(f"[*] Running 10-game Greedy Eval vs WebBot Hard...", flush=True)
            eval_wins = 0
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as eval_exec:
                eval_futures = [
                    eval_exec.submit(play_greedy_eval_match, temp_weights, m_id)
                    for m_id in range(10)
                ]
                for ef in concurrent.futures.as_completed(eval_futures):
                    if ef.result():
                        eval_wins += 1
            eval_rate = eval_wins * 10.0
            print(f"    --> Eval Result: {eval_wins}/10 wins ({eval_rate:.1f}%)", flush=True)
            if eval_rate >= best_eval_rate:
                best_eval_rate = eval_rate
                torch.save(model.state_dict(), best_weights)
                print(f"    [🏆] New Best Checkpoint saved! ({best_eval_rate:.1f}%)", flush=True)

    # Export best weights to python
    best_model = PolicyMLP(in_features=648, hidden=96, num_actions=140)
    best_model.load_state_dict(torch.load(best_weights, map_location="cpu"))

    w_code = "# Auto-generated Policy weights after Continuous RL Training\n"
    w_code += f"PW1 = {best_model.net[0].weight.detach().numpy().round(5).tolist()}\n"
    w_code += f"PB1 = {best_model.net[0].bias.detach().numpy().round(5).tolist()}\n"
    w_code += f"PW2 = {best_model.net[2].weight.detach().numpy().round(5).tolist()}\n"
    w_code += f"PB2 = {best_model.net[2].bias.detach().numpy().round(5).tolist()}\n"

    out_file = "training/best_rl_weights.py"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(w_code)

    if os.path.exists(temp_weights):
        os.remove(temp_weights)

    total_time = time.perf_counter() - t_pipeline_start
    print("=" * 76)
    print(f"✅ CONTINUOUS RL COMPLETED IN {total_time:.1f}s ({total_time/60:.2f} mins)!")
    print(f"   Peak Greedy Eval Win Rate: {best_eval_rate:.1f}%")
    print(f"   Saved weights to '{out_file}'")
    print("=" * 76, flush=True)

if __name__ == "__main__":
    total_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 10  # default 10 iters = 500 games
    run_continuous_rl(total_iterations=total_iters, batch_size=50)
