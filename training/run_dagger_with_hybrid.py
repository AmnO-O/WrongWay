import os
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import environment
import submissions.web_bot_hard as web_bot_hard
import submissions.relative_hybrid_master as hybrid_bot
from training.dataset_generator import encode_state_canonical, action_to_index

def run_hybrid_dagger(num_games: int = 15, dataset_path: str = "training/dagger_dataset_consistent.npz"):
    print(f"[*] Starting DAgger: {num_games} games of Relative Hybrid Master vs Web Bot Hard...")
    t_start = perf_counter()

    new_states = []
    new_actions = []
    new_values = []

    hybrid_wins = 0
    hard_wins = 0

    for game_idx in range(num_games):
        hybrid_is_p0 = (game_idx % 2 == 0)
        env = environment.Environment(max_turns=500, starting_player=0)
        obs = env.get_observation()

        game_s = []
        game_expert_a = []
        game_p = []

        turn_count = 0
        while not env.done and turn_count < 200:
            turn_count += 1
            cur_p = env.current_player
            flip_v = (obs["you"]["goal_row"] == 8)
            s_tensor = encode_state_canonical(obs)

            # Query Expert Oracle (web_bot_hard) on this exact state
            expert_act = web_bot_hard.choose_action(obs)
            expert_a_idx = action_to_index(expert_act, flip_v)

            game_s.append(s_tensor)
            game_expert_a.append(expert_a_idx)
            game_p.append(cur_p)

            # Decide who moves on the board
            if (cur_p == 0 and hybrid_is_p0) or (cur_p == 1 and not hybrid_is_p0):
                act = hybrid_bot.choose_action(obs)
            else:
                act = expert_act

            env.step(act)
            if not env.done:
                obs = env.get_observation()

        winner = env.winner
        is_hybrid_win = (winner == 0 and hybrid_is_p0) or (winner == 1 and not hybrid_is_p0)
        if is_hybrid_win:
            hybrid_wins += 1
        else:
            hard_wins += 1

        print(f"  Game {game_idx+1:2d}/{num_games:2d} | Hybrid={'P0' if hybrid_is_p0 else 'P1'} | "
              f"Winner={'Hybrid' if is_hybrid_win else 'Hard'} in {turn_count} turns "
              f"(Score: Hybrid {hybrid_wins} - {hard_wins} Hard)")

        # Record samples
        for s, ea, p in zip(game_s, game_expert_a, game_p):
            val = 1.0 if p == winner else -1.0
            new_states.append(s)
            new_actions.append(ea)
            new_values.append(val)

    # Load existing dataset and append
    if os.path.exists(dataset_path):
        old_data = np.load(dataset_path)
        combined_s = np.concatenate([old_data["states"], np.array(new_states, dtype=np.float32)], axis=0)
        combined_a = np.concatenate([old_data["actions"], np.array(new_actions, dtype=np.int64)], axis=0)
        combined_v = np.concatenate([old_data["values"], np.array(new_values, dtype=np.float32)], axis=0)
    else:
        combined_s = np.array(new_states, dtype=np.float32)
        combined_a = np.array(new_actions, dtype=np.int64)
        combined_v = np.array(new_values, dtype=np.float32)

    # Label consistency pass: enforce majority expert action on all duplicate states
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

    np.savez_compressed(dataset_path, states=combined_s, actions=combined_a, values=combined_v)
    print(f"\n[+] DAgger completed in {perf_counter() - t_start:.1f}s!")
    print(f"[+] Total consistent dataset: {len(combined_s)} states (added {len(new_states)} new states, 0% label conflicts).")

if __name__ == "__main__":
    num = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    run_hybrid_dagger(num)
