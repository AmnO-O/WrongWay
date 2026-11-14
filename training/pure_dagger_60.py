"""Pure DAgger Collector: 60 matches against web_bot_hard with Alpha-Beta D6 Oracle.

- 60 games total:
  - 30 games: Expert demonstration (AlphaBeta D6 plays vs Web Bot Hard)
  - 30 games: DAgger exploration (Hybrid plays vs Web Bot Hard, Oracle D6 labels every state)
- Alternating P0 and P1 (30 games P0, 30 games P1)
- Labeled 100% by Alpha-Beta D6 in 140-action Relative Space
- Parallelized across CPU cores using concurrent.futures
"""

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
import submissions.alpha_beta_master as oracle_bot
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
    our_is_p0 = (game_idx % 2 == 0)
    is_expert_demo = (game_idx < 30)

    env = environment.Environment(max_turns=300, starting_player=0)
    obs = env.get_observation()

    game_states = []
    game_actions = []
    game_players = []

    turn_count = 0
    while not env.done and turn_count < 150:
        turn_count += 1
        cur_p = env.current_player
        is_our_turn = (cur_p == 0 and our_is_p0) or (cur_p == 1 and not our_is_p0)

        if is_our_turn:
            flip_v = (obs["you"]["goal_row"] == 8)
            s_tensor = encode_state_canonical(obs)
            my_pos = tuple(obs["you"]["position"])

            # Oracle Depth 6 computes the true gold-standard action
            oracle_act = oracle_bot.choose_action(obs)
            rel_idx = action_to_relative_index(oracle_act, my_pos, flip_v)

            game_states.append(s_tensor)
            game_actions.append(rel_idx)
            game_players.append(cur_p)

            # Move executed on board
            if is_expert_demo:
                act = oracle_act
            else:
                act = hybrid_bot.choose_action(obs)
        else:
            # Opponent: web_bot_hard
            act = web_bot_hard.choose_action(obs)

        env.step(act)
        if not env.done:
            obs = env.get_observation()

    winner = env.winner
    our_win = (winner == 0 and our_is_p0) or (winner == 1 and not our_is_p0)
    dur = time.perf_counter() - t0

    game_values = [1.0 if p == winner else -1.0 for p in game_players]

    mode_str = "Demo" if is_expert_demo else "DAgger"
    side_str = "P0" if our_is_p0 else "P1"
    win_str = "WIN" if our_win else "LOSS"
    log_line = f"Game {game_idx+1:2d}/60 | {mode_str} {side_str} vs WebHard => {win_str} in {turn_count:2d} turns ({dur:.1f}s, {len(game_states)} states)"

    return {
        "log": log_line,
        "states": game_states,
        "actions": game_actions,
        "values": game_values,
        "our_win": our_win,
        "turns": turn_count
    }

def main():
    print("=" * 60)
    print("[*] STARTING PURE DAGGER: 60 GAMES VS WEB_BOT_HARD (8 CPU WORKERS)")
    print("=" * 60)
    t_start = time.perf_counter()

    all_states = []
    all_actions = []
    all_values = []
    total_wins = 0

    max_workers = min(8, os.cpu_count() or 4)
    print(f"[*] Dispatching 60 games across {max_workers} worker processes...")

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_single_game, i): i for i in range(60)}
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            print("  " + res["log"], flush=True)
            all_states.extend(res["states"])
            all_actions.extend(res["actions"])
            all_values.extend(res["values"])
            if res["our_win"]:
                total_wins += 1

    states_np = np.array(all_states, dtype=np.float32)
    actions_np = np.array(all_actions, dtype=np.int64)
    values_np = np.array(all_values, dtype=np.float32)

    print("\n[*] Deduplicating and enforcing single Oracle consensus...")
    state_dict = {}
    for i in range(len(states_np)):
        s_bytes = states_np[i].tobytes()
        act = int(actions_np[i])
        if s_bytes not in state_dict:
            state_dict[s_bytes] = {}
        state_dict[s_bytes][act] = state_dict[s_bytes].get(act, 0) + 1

    consensus_act = {sb: max(counts.items(), key=lambda x: x[1])[0] for sb, counts in state_dict.items()}
    for i in range(len(states_np)):
        s_bytes = states_np[i].tobytes()
        actions_np[i] = consensus_act[s_bytes]

    print(f"[*] Applying Horizontal Flip Symmetry...")
    aug_s, aug_a, aug_v = augment_horizontal_flip(states_np, actions_np, values_np)

    output_path = "training/pure_dagger_60_dataset.npz"
    np.savez_compressed(output_path, states=aug_s, actions=aug_a, values=aug_v)

    elapsed = time.perf_counter() - t_start
    print("=" * 60)
    print(f"[+] COMPLETED 60 GAMES IN {elapsed:.1f}s ({elapsed/60:.2f} mins)!")
    print(f"    • Total Wins vs Web_Bot_Hard: {total_wins}/60 ({total_wins*100/60:.1f}%)")
    print(f"    • Raw states collected: {len(states_np)}")
    print(f"    • Final dataset (with Flip Symmetry): {len(aug_s)} states")
    print(f"    • Dataset saved to: {output_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
