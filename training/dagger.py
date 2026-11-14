"""DAgger (Dataset Aggregation) Loop for QuoridorNet.

Iteration Steps:
1. Load currently trained model: `training/quoridor_net_best.pt`.
2. Model plays 20 games against `web_bot_hard`.
   - At each turn, model chooses action (creating real off-distribution / edge cases).
   - Simultaneously, expert (web_bot_hard) is queried on the EXACT SAME state to label the optimal move.
3. Aggregate new expert-labeled states into dataset: D = D_old U D_new.
4. Save updated dataset to `training/dagger_dataset.npz`.
"""

import os
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import environment
import submissions.web_bot_hard as web_bot_hard
import submissions.wall_builder as wall_builder
import submissions.mcts_improved as mcts_improved
from training.dataset_generator import encode_state_canonical, action_to_index
from training.model import QuoridorNet


def index_to_action(idx: int, flip_v: bool, legal_moves, legal_walls) -> dict:
    """Converts a discrete action index [0..208] back to an arena action dict."""
    if idx < 81:
        r = idx // 9
        c = idx % 9
        if flip_v:
            r = 8 - r
        dest = [r, c]
        if dest in legal_moves:
            return {"type": "move", "to": dest}
    elif idx < 81 + 64:
        w_idx = idx - 81
        r = w_idx // 8
        c = w_idx % 8
        if flip_v:
            r = 7 - r
        w_act = {"type": "wall", "orientation": "H", "row": r, "col": c}
        for lw in legal_walls:
            if lw.get("orientation") == "H" and lw.get("row") == r and lw.get("col") == c:
                return w_act
    else:
        w_idx = idx - 81 - 64
        r = w_idx // 8
        c = w_idx % 8
        if flip_v:
            r = 7 - r
        w_act = {"type": "wall", "orientation": "V", "row": r, "col": c}
        for lw in legal_walls:
            if lw.get("orientation") == "V" and lw.get("row") == r and lw.get("col") == c:
                return w_act

    # Fallback to first legal move
    if legal_moves:
        return {"type": "move", "to": list(legal_moves[0])}
    return {"type": "pass"}


def run_dagger_collection(
    num_games: int = 20,
    model_path: str = "training/quoridor_net_best.pt",
    base_dataset_path: str = "training/expert_dataset.npz",
    output_dataset_path: str = "training/dagger_dataset.npz"
):
    print("=" * 70)
    print(f"[*] Starting DAgger Collection: {num_games} interactive games...")
    print(f"    Agent: QuoridorNet ({model_path})")
    print(f"    Oracle / Expert: web_bot_hard")
    print("=" * 70)

    device = torch.device("cpu")
    model = QuoridorNet(in_channels=8, hidden_dim=64, num_res_blocks=3).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    new_states = []
    new_actions = []
    new_values = []

    model_wins = 0
    expert_wins = 0

    t_start = perf_counter()

    for game_idx in range(num_games):
        # Alternate sides: even games Model is P0, odd games Model is P1
        model_is_p0 = (game_idx % 2 == 0)
        env = environment.Environment(max_turns=500, starting_player=0)
        obs = env.get_observation()

        game_s = []
        game_expert_a = []
        game_p = []

        while not env.done:
            cur_p = env.current_player
            flip_v = (obs["you"]["goal_row"] == 8)
            s_tensor = encode_state_canonical(obs)

            # Query the Expert Oracle for the true optimal move on this exact state
            expert_act = web_bot_hard.choose_action(obs)
            expert_a_idx = action_to_index(expert_act, flip_v)

            # Record state and the expert's correction
            game_s.append(s_tensor)
            game_expert_a.append(expert_a_idx)
            game_p.append(cur_p)

            # Decide who actually executes the action on board:
            if (cur_p == 0 and model_is_p0) or (cur_p == 1 and not model_is_p0):
                # Model plays its own move (exploring its own distribution)
                with torch.no_grad():
                    inp = torch.from_numpy(s_tensor).unsqueeze(0).to(device)
                    p_logits, _ = model(inp)
                    top_idx = torch.argmax(p_logits, dim=1).item()
                act = index_to_action(top_idx, flip_v, obs.get("legal_moves", []), obs.get("legal_walls", []))
            else:
                # Opponent plays: web_bot_hard (Expert Oracle)
                act = expert_act

            # Step environment
            result = env.step(act)
            if not env.done:
                obs = env.get_observation()

        winner = env.winner
        is_model_win = (winner == 0 and model_is_p0) or (winner == 1 and not model_is_p0)
        if is_model_win:
            model_wins += 1
        else:
            expert_wins += 1

        # Add collected samples with mirror augmentation
        for s, ea, p in zip(game_s, game_expert_a, game_p):
            val = 1.0 if p == winner else -1.0
            new_states.append(s)
            new_actions.append(ea)
            new_values.append(val)

            # Mirror symmetry
            s_mirror = np.copy(s)
            s_mirror = np.flip(s_mirror, axis=2)
            if ea < 81:
                r = ea // 9
                c = ea % 9
                ea_mirror = r * 9 + (8 - c)
            elif ea < 81 + 64:
                idx = ea - 81
                r = idx // 8
                c = idx % 8
                ea_mirror = 81 + r * 8 + (7 - c)
            else:
                idx = ea - 81 - 64
                r = idx // 8
                c = idx % 8
                ea_mirror = 81 + 64 + r * 8 + (7 - c)

            new_states.append(s_mirror)
            new_actions.append(ea_mirror)
            new_values.append(val)

        role = "Model(P0) vs Web(P1)" if model_is_p0 else "Web(P0) vs Model(P1)"
        win_str = "Model Won!" if is_model_win else "Expert Won"
        print(f"  Game {game_idx + 1:2d}/{num_games} | {role:22s} | {win_str:10s} in {env.turn_count:2d} turns | Total DAgger samples: {len(new_states)}", flush=True)

    # Merge with base dataset
    print(f"\n[*] Merging new {len(new_states)} DAgger samples with base dataset: {base_dataset_path}...")
    base_data = np.load(base_dataset_path)
    n_base = len(base_data["states"])
    combined_states = np.concatenate([base_data["states"], np.array(new_states, dtype=np.float32)], axis=0)
    combined_actions = np.concatenate([base_data["actions"], np.array(new_actions, dtype=np.int64)], axis=0)
    combined_values = np.concatenate([base_data["values"], np.array(new_values, dtype=np.float32)], axis=0)

    np.savez_compressed(
        output_dataset_path,
        states=combined_states,
        actions=combined_actions,
        values=combined_values
    )

    t_end = perf_counter()
    print(f"[+] DAgger Dataset created in {t_end - t_start:.2f}s!")
    print(f"    Total combined samples: {len(combined_states):,} (Base: {n_base:,}, New: {len(new_states):,})")
    print(f"    Saved to: {output_dataset_path}")


if __name__ == "__main__":
    run_dagger_collection(num_games=20)
