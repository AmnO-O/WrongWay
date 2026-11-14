"""200-Game DAgger Collection against WebBot Hard (Oracle: WebBot Hard).
Collects high-quality fresh samples with parallel worker execution.
"""
import sys
import os
import time
import random
import copy
from concurrent.futures import ProcessPoolExecutor
import numpy as np

# Ensure path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.game import QuoridorGame
from submissions.relative_hybrid_master import choose_action as student_action
from training.web_bot_hard import choose_action as oracle_action
from training.pure_dagger_60 import state_to_features_relative

DELTA_MAP = {
    (-1, 0): 0, (-2, 0): 1, (1, 0): 2, (2, 0): 3,
    (0, -1): 4, (0, -2): 5, (0, 1): 6, (0, 2): 7,
    (-1, -1): 8, (-1, 1): 9, (1, -1): 10, (1, 1): 11,
}

def action_to_relative_index(act, current_pos, goal_row):
    flip_v = (goal_row == 8)
    my_r, my_c = current_pos[0], current_pos[1]
    if act["type"] == "move":
        to_r, to_c = act["to"][0], act["to"][1]
        dr = (my_r - to_r) if flip_v else (to_r - my_r)
        dc = to_c - my_c
        return DELTA_MAP.get((dr, dc), None)
    elif act["type"] == "wall":
        wtype = act["wall_type"]
        r, c = act["at"][0], act["at"][1]
        wr = (7 - r) if flip_v else r
        wc = c
        if wtype == "horizontal":
            return 12 + wr * 8 + wc
        else:
            return 12 + 64 + wr * 8 + wc
    return None

def play_one_dagger_game(game_id):
    student_player = game_id % 2
    game = QuoridorGame()
    records = []
    winner = None

    for ply in range(160):
        if game.is_game_over():
            winner = game.get_winner()
            break

        cur_player = game.current_player
        obs = game.get_observation(cur_player)
        
        # Expert Oracle determines the optimal action for this state
        expert_act = oracle_action(obs)
        cur_pos = obs["you"]["position"]
        goal_r = obs["you"]["goal_row"]
        expert_rel_act = action_to_relative_index(expert_act, cur_pos, goal_r)
        
        feat_orig, feat_flip = state_to_features_relative(obs)
        
        if expert_rel_act is not None:
            records.append((feat_orig, feat_flip, expert_rel_act, cur_player))

        # Action execution: student or opponent
        if cur_player == student_player:
            # 80% student policy, 20% oracle exploration
            if random.random() < 0.20:
                act = expert_act
            else:
                try:
                    act = student_action(obs)
                except Exception:
                    act = expert_act
        else:
            act = expert_act

        # Apply action
        if act["type"] == "move":
            ok = game.make_move(tuple(act["to"]))
        else:
            ok = game.place_wall(act["wall_type"], tuple(act["at"]))
        if not ok:
            # Fallback
            moves = game.get_legal_moves()
            if moves:
                game.make_move(moves[0])
            else:
                break

    if winner is None and game.is_game_over():
        winner = game.get_winner()

    # Assign values
    processed_samples = []
    for feat_orig, feat_flip, a_rel, p in records:
        val = 1.0 if winner == p else (-1.0 if winner is not None else 0.0)
        # Flip action horizontally
        if a_rel < 12:
            flip_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 6, 5: 7, 6: 4, 7: 5, 8: 9, 9: 8, 10: 11, 11: 10}
            a_rel_flip = flip_map.get(a_rel, a_rel)
        elif a_rel < 76:
            idx = a_rel - 12
            r, c = idx // 8, idx % 8
            a_rel_flip = 12 + r * 8 + (7 - c)
        else:
            idx = a_rel - 76
            r, c = idx // 8, idx % 8
            a_rel_flip = 76 + r * 8 + (7 - c)

        processed_samples.append((feat_orig, a_rel, val))
        processed_samples.append((feat_flip, a_rel_flip, val))

    return {
        "game_id": game_id,
        "student_won": (winner == student_player),
        "total_plies": ply,
        "samples": processed_samples
    }

if __name__ == '__main__':
    total_games = 200
    print(f"Starting 200-Game DAgger Collection with 12 parallel workers...")
    t0 = time.perf_counter()

    all_samples = []
    student_wins = 0

    with ProcessPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(play_one_dagger_game, i) for i in range(total_games)]
        completed = 0
        for f in futures:
            res = f.result()
            completed += 1
            if res["student_won"]:
                student_wins += 1
            all_samples.extend(res["samples"])
            if completed % 20 == 0 or completed == total_games:
                win_pct = (student_wins / completed) * 100.0
                elapsed = time.perf_counter() - t0
                print(f"[{completed:3d}/{total_games}] Games | Student Wins: {student_wins:2d} ({win_pct:.1f}%) | Samples: {len(all_samples)} | Elapsed: {elapsed:.1f}s")

    states = np.array([s[0] for s in all_samples], dtype=np.float32)
    actions = np.array([s[1] for s in all_samples], dtype=np.int64)
    values = np.array([s[2] for s in all_samples], dtype=np.float32)

    save_path = "training/pure_web_dagger_200.npz"
    np.savez_compressed(save_path, states=states, actions=actions, values=values)
    print(f"\nCollection finished in {time.perf_counter() - t0:.1f}s!")
    print(f"Saved {len(states)} high-quality samples to '{save_path}'.")
