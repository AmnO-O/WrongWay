"""Expert Dataset Generator for Behavior Cloning & Value Network Training.

Runs expert matches using web_bot_hard and alpha_beta_master, records full trajectory
states in canonical orientation, and saves compressed tensors to .npz for PyTorch training.
"""

import os
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import environment
import arena
import submissions.web_bot_hard as web_bot_hard
import submissions.alpha_beta_master as alpha_beta_master

NUM_CELLS = 81
NUM_WALL_SLOTS = 64
ACTION_SPACE_SIZE = 81 + 64 + 64  # 81 moves + 64 H walls + 64 V walls = 209


def _compute_bfs_distance_grid(goal_row: int, horizontal_walls, vertical_walls) -> np.ndarray:
    """Computes full 9x9 grid of BFS distances to the goal row."""
    # Build adjacency blockages
    dn = [0] * NUM_CELLS
    rt = [0] * NUM_CELLS
    for r, c in horizontal_walls:
        dn[r * 9 + c] += 1
        dn[r * 9 + c + 1] += 1
    for r, c in vertical_walls:
        rt[r * 9 + c] += 1
        rt[(r + 1) * 9 + c] += 1

    dist = np.full(NUM_CELLS, 999, dtype=np.int32)
    q = np.zeros(NUM_CELLS, dtype=np.int32)
    head = 0
    tail = 0
    start = goal_row * 9
    for c in range(9):
        u = start + c
        dist[u] = 0
        q[tail] = u
        tail += 1

    while head < tail:
        u = int(q[head])
        head += 1
        d = int(dist[u] + 1)
        c = u % 9

        # Up
        if u >= 9 and dist[u - 9] == 999 and not dn[u - 9]:
            dist[u - 9] = d
            q[tail] = u - 9
            tail += 1
        # Down
        if u < 72 and dist[u + 9] == 999 and not dn[u]:
            dist[u + 9] = d
            q[tail] = u + 9
            tail += 1
        # Left
        if c > 0 and dist[u - 1] == 999 and not rt[u - 1]:
            dist[u - 1] = d
            q[tail] = u - 1
            tail += 1
        # Right
        if c < 8 and dist[u + 1] == 999 and not rt[u]:
            dist[u + 1] = d
            q[tail] = u + 1
            tail += 1

    return dist.reshape((9, 9))


def encode_state_canonical(observation: dict) -> np.ndarray:
    """Encodes observation into an (8, 9, 9) float32 tensor from current player's perspective.
    
    In canonical perspective:
    - Current player is ALWAYS moving towards row 0.
    - If current player's goal is row 8 (Player 1), rows are flipped vertically.
    """
    you = observation["you"]
    opp = observation["opponent"]
    my_goal = you["goal_row"]
    flip_v = (my_goal == 8)

    # 8 Channels:
    # 0: my pawn (one-hot)
    # 1: opp pawn (one-hot)
    # 2: H walls (binary 9x9)
    # 3: V walls (binary 9x9)
    # 4: my BFS distance to goal (normalized)
    # 5: opp BFS distance to goal (normalized)
    # 6: my remaining walls / 10.0
    # 7: opp remaining walls / 10.0
    tensor = np.zeros((8, 9, 9), dtype=np.float32)

    my_r, my_c = you["position"]
    opp_r, opp_c = opp["position"]
    h_walls = observation["walls"]["horizontal"]
    v_walls = observation["walls"]["vertical"]

    # Compute BFS distance maps before flipping
    my_dist = _compute_bfs_distance_grid(my_goal, h_walls, v_walls)
    opp_dist = _compute_bfs_distance_grid(opp["goal_row"], h_walls, v_walls)

    if flip_v:
        # Flip coordinates vertically so my_goal is effectively row 0
        my_r = 8 - my_r
        opp_r = 8 - opp_r
        my_dist = np.flipud(my_dist)
        opp_dist = np.flipud(opp_dist)

    tensor[0, my_r, my_c] = 1.0
    tensor[1, opp_r, opp_c] = 1.0

    for r, c in h_walls:
        hr = (7 - r) if flip_v else r
        tensor[2, hr, c] = 1.0
        tensor[2, hr, c + 1] = 1.0

    for r, c in v_walls:
        vr = (7 - r) if flip_v else r
        tensor[3, vr, c] = 1.0
        tensor[3, vr + 1, c] = 1.0

    tensor[4] = np.clip(my_dist / 16.0, 0.0, 1.0)
    tensor[5] = np.clip(opp_dist / 16.0, 0.0, 1.0)
    tensor[6, :, :] = you["walls_remaining"] / 10.0
    tensor[7, :, :] = opp["walls_remaining"] / 10.0

    return tensor


def action_to_index(action: dict, flip_v: bool) -> int:
    """Converts action dictionary to canonical discrete action index [0 .. 208]."""
    act_type = action.get("type")
    if act_type == "move":
        r, c = action["to"]
        if flip_v:
            r = 8 - r
        return int(r * 9 + c)
    elif act_type == "wall":
        orientation = action["orientation"]
        r = action["row"]
        c = action["col"]
        if flip_v:
            r = 7 - r
        if orientation == "H":
            return int(81 + r * 8 + c)
        else:
            return int(81 + 64 + r * 8 + c)
    return 0


def generate_dataset(num_games: int = 40, output_path: str = "training/expert_dataset.npz"):
    """Plays self-play and benchmark matches to generate expert training samples."""
    print(f"[*] Starting dataset generation: {num_games} expert games...")
    t_start = perf_counter()

    states_list = []
    actions_list = []
    players_list = []
    game_ids = []

    total_samples = 0
    wins_p0 = 0
    wins_p1 = 0

    agents = [web_bot_hard, web_bot_hard]

    for game_idx in range(num_games):
        env = environment.Environment(max_turns=500, starting_player=0)
        obs = env.get_observation()
        game_states = []
        game_actions = []
        game_players = []

        while not env.done:
            cur_p = env.current_player
            act = agents[cur_p].choose_action(obs)

            # Record state in canonical perspective
            s_tensor = encode_state_canonical(obs)
            flip_v = (obs["you"]["goal_row"] == 8)
            a_idx = action_to_index(act, flip_v)

            game_states.append(s_tensor)
            game_actions.append(a_idx)
            game_players.append(cur_p)

            # Step environment
            result = env.step(act)
            if not env.done:
                obs = env.get_observation()

        winner = env.winner
        if winner == 0:
            wins_p0 += 1
        elif winner == 1:
            wins_p1 += 1

        # Assign outcome target: +1 if this player won, -1 if lost
        for s, a, p in zip(game_states, game_actions, game_players):
            outcome = 1.0 if p == winner else -1.0
            states_list.append(s)
            actions_list.append(a)
            players_list.append(outcome)

            # Data Augmentation: Horizontal Mirror Symmetry
            # Flips columns left-right
            s_mirror = np.copy(s)
            s_mirror = np.flip(s_mirror, axis=2)  # flip columns

            # Mirror action
            if a < 81:
                r = a // 9
                c = a % 9
                a_mirror = r * 9 + (8 - c)
            elif a < 81 + 64:
                idx = a - 81
                r = idx // 8
                c = idx % 8
                a_mirror = 81 + r * 8 + (7 - c)
            else:
                idx = a - 81 - 64
                r = idx // 8
                c = idx % 8
                a_mirror = 81 + 64 + r * 8 + (7 - c)

            states_list.append(s_mirror)
            actions_list.append(a_mirror)
            players_list.append(outcome)

        total_samples = len(states_list)
        print(f"  Game {game_idx + 1:2d}/{num_games} | Winner: P{winner} in {env.turn_count:2d} turns | Cumulative samples: {total_samples}")

    states_arr = np.array(states_list, dtype=np.float32)
    actions_arr = np.array(actions_list, dtype=np.int64)
    values_arr = np.array(players_list, dtype=np.float32)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(
        output_path,
        states=states_arr,
        actions=actions_arr,
        values=values_arr
    )

    t_end = perf_counter()
    print(f"\n[+] Dataset generated successfully in {t_end - t_start:.2f}s!")
    print(f"    Total training samples (with mirror augmentation): {len(states_arr)}")
    print(f"    Saved to: {output_path}")
    print(f"    Tensors shape: {states_arr.shape}, Actions: {actions_arr.shape}, Values: {values_arr.shape}")


if __name__ == "__main__":
    generate_dataset(num_games=30)
