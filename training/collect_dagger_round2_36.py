"""DAgger Round 2: 36 matches vs web_bot_hard, aggregating with Round 1 dataset."""

import os
import sys
import time
from pathlib import Path
import numpy as np
import concurrent.futures

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import environment
import submissions.web_bot_hard as web_bot_hard
import submissions.relative_hybrid_master as hybrid_bot
from training.dataset_generator import encode_state_canonical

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

def augment_horizontal_flip(states, actions_140, values):
    """Applies horizontal symmetry flipping to double the dataset."""
    N = len(states)
    flipped_states = np.zeros_like(states)
    flipped_actions = np.zeros_like(actions_140)

    for c in range(8):
        flipped_states[:, c] = np.flip(states[:, c], axis=2)

    for i in range(N):
        act = actions_140[i]
        if act < 12:
            dr, dc = IDX_TO_DELTA[act]
            flipped_actions[i] = DELTA_TO_IDX.get((dr, -dc), act)
        elif act < 12 + 64:
            w_idx = act - 12
            r, c = w_idx // 8, w_idx % 8
            flipped_actions[i] = 12 + (r * 8 + (7 - c))
        else:
            w_idx = act - 12 - 64
            r, c = w_idx // 8, w_idx % 8
            flipped_actions[i] = 12 + 64 + (r * 8 + (7 - c))

    all_states = np.concatenate([states, flipped_states], axis=0)
    all_actions = np.concatenate([actions_140, flipped_actions], axis=0)
    all_values = np.concatenate([values, values], axis=0)
    return all_states, all_actions, all_values

def run_single_game(game_idx: int):
    t0 = time.perf_counter()
    hybrid_is_p0 = (game_idx % 2 == 0)

    env = environment.Environment(max_turns=300, starting_player=0)
    obs = env.get_observation()

    game_states = []
    game_actions = []
    game_players = []

    turn_count = 0
    while not env.done and turn_count < 160:
        turn_count += 1
        cur_p = env.current_player
        is_hybrid_turn = (cur_p == 0 and hybrid_is_p0) or (cur_p == 1 and not hybrid_is_p0)

        flip_v = (obs["you"]["goal_row"] == 8)
        s_tensor = encode_state_canonical(obs)
        my_pos = tuple(obs["you"]["position"])

        # Query Expert Oracle (web_bot_hard)
        expert_act = web_bot_hard.choose_action(obs)
        rel_act_idx = action_to_relative_index(expert_act, my_pos, flip_v)

        game_states.append(s_tensor)
        game_actions.append(rel_act_idx)
        game_players.append(cur_p)

        # Decide board action
        if is_hybrid_turn:
            act = hybrid_bot.choose_action(obs)
        else:
            act = expert_act

        env.step(act)
        if not env.done:
            obs = env.get_observation()

    winner = env.winner
    hybrid_win = (winner == 0 and hybrid_is_p0) or (winner == 1 and not hybrid_is_p0)
    dur = time.perf_counter() - t0

    game_values = [1.0 if p == winner else -1.0 for p in game_players]

    side_str = "P0" if hybrid_is_p0 else "P1"
    win_str = "HYBRID_WIN" if hybrid_win else "WEB_HARD_WIN"
    log_line = f"Game {game_idx+1:2d}/36 | Hybrid={side_str} vs WebHard => {win_str} in {turn_count:2d} turns ({dur:.1f}s, {len(game_states)} samples)"

    return {
        "log": log_line,
        "states": game_states,
        "actions": game_actions,
        "values": game_values,
        "hybrid_win": hybrid_win,
        "turns": turn_count
    }

def main():
    print("=" * 65)
    print("[*] STARTING DAGGER ROUND 2: 36 MATCHES VS WEB_BOT_HARD")
    print("=" * 65)
    t_start = time.perf_counter()

    new_states = []
    new_actions = []
    new_values = []
    hybrid_wins = 0

    max_workers = min(8, os.cpu_count() or 4)
    print(f"[*] Running 36 games across {max_workers} parallel workers...")

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_single_game, i): i for i in range(36)}
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            print("  " + res["log"], flush=True)
            new_states.extend(res["states"])
            new_actions.extend(res["actions"])
            new_values.extend(res["values"])
            if res["hybrid_win"]:
                hybrid_wins += 1

    new_s_np = np.array(new_states, dtype=np.float32)
    new_a_np = np.array(new_actions, dtype=np.int64)
    new_v_np = np.array(new_values, dtype=np.float32)

    print(f"\n[*] Newly collected: {len(new_s_np)} raw states from 36 games.")

    # Load existing Round 1 dataset (before horizontal flip was applied or load raw)
    # If loading pure_web_dagger_60.npz, note it already has flip. We can concatenate directly:
    round1_path = "training/pure_web_dagger_60.npz"
    if os.path.exists(round1_path):
        print(f"[*] Loading Round 1 dataset: {round1_path}...")
        r1_data = np.load(round1_path)
        r1_s = r1_data["states"]
        r1_a = r1_data["actions"]
        r1_v = r1_data["values"]
        print(f"    Round 1 has {len(r1_s)} samples.")
    else:
        r1_s = np.zeros((0, 8, 9, 9), dtype=np.float32)
        r1_a = np.zeros(0, dtype=np.int64)
        r1_v = np.zeros(0, dtype=np.float32)

    # Apply flip symmetry to new samples
    aug_new_s, aug_new_a, aug_new_v = augment_horizontal_flip(new_s_np, new_a_np, new_v_np)
    print(f"[*] Round 2 augmented samples: {len(aug_new_s)}")

    # Gộp Round 1 + Round 2
    combined_s = np.concatenate([r1_s, aug_new_s], axis=0)
    combined_a = np.concatenate([r1_a, aug_new_a], axis=0)
    combined_v = np.concatenate([r1_v, aug_new_v], axis=0)

    print(f"[*] Combined total before deduplication: {len(combined_s)} samples.")

    # Deduplicate & Enforce consensus
    print("[*] Running Consensus Majority Filter on combined dataset...")
    state_dict = {}
    for i in range(len(combined_s)):
        s_bytes = combined_s[i].tobytes()
        act = int(combined_a[i])
        if s_bytes not in state_dict:
            state_dict[s_bytes] = {}
        state_dict[s_bytes][act] = state_dict[s_bytes].get(act, 0) + 1

    consensus_act = {sb: max(counts.items(), key=lambda x: x[1])[0] for sb, counts in state_dict.items()}
    for i in range(len(combined_s)):
        s_bytes = combined_s[i].tobytes()
        combined_a[i] = consensus_act[s_bytes]

    output_path = "training/pure_web_dagger_combined.npz"
    np.savez_compressed(output_path, states=combined_s, actions=combined_a, values=combined_v)

    elapsed = time.perf_counter() - t_start
    print("=" * 65)
    print(f"[+] ROUND 2 COMPLETED IN {elapsed:.1f}s ({elapsed/60:.2f} mins)!")
    print(f"    • Hybrid Wins: {hybrid_wins}/36 ({hybrid_wins*100/36:.1f}%)")
    print(f"    • Final Combined Dataset: {len(combined_s)} samples (0% conflicts)")
    print(f"    • Output saved: {output_path}")
    print("=" * 65)

if __name__ == "__main__":
    main()
