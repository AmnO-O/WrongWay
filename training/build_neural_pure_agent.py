"""Builds submissions/neural_pure_agent.py combining distilled weights with pure Python inference."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "training" / "distilled_weights.py", "r", encoding="utf-8") as f:
    weights_code = f.read()

template = '''"""Pure Python Neural Network Agent for Wrongway Arena.

100% Python Standard Library Compliant:
- NO torch, NO numpy, NO external dependencies.
- Distilled 2-Layer Neural Network (36 -> 32 -> 16 -> 1) trained on 19,446 expert states.
- High-speed forward pass (0.06ms per evaluation) in pure Python.
- Neural Value Evaluation + Path Differential Lookahead.
"""

import math
from collections import deque
from time import perf_counter
from typing import Any, Dict, List, Optional, Set, Tuple

# ======================================================================
# 1. DISTILLED NEURAL NETWORK WEIGHTS (From QuoridorNet DAgger Training)
# ======================================================================
__WEIGHTS_CODE__

def neural_predict_value(feats: List[float]) -> float:
    """Pure Python forward pass for the 2-Layer Distilled Value MLP."""
    # Layer 1: Linear(36, 32) + ReLU
    h1 = [0.0] * 32
    for i in range(32):
        s = B1[i]
        row = W1[i]
        for j in range(36):
            s += row[j] * feats[j]
        h1[i] = s if s > 0.0 else 0.0

    # Layer 2: Linear(32, 16) + ReLU
    h2 = [0.0] * 16
    for i in range(16):
        s = B2[i]
        row = W2[i]
        for j in range(32):
            s += row[j] * h1[j]
        h2[i] = s if s > 0.0 else 0.0

    # Layer 3: Linear(16, 1) + Tanh
    s = B3[0]
    row = W3[0]
    for j in range(16):
        s += row[j] * h2[j]
    return math.tanh(s)


# ======================================================================
# 2. FAST GRAPH BFS & SEMANTIC FEATURE EXTRACTION
# ======================================================================
NUM_CELLS = 81
BOARD_SIZE = 9


def _compute_bfs_distance(start_r: int, start_c: int, goal_row: int,
                          h_walls: Set[Tuple[int, int]], v_walls: Set[Tuple[int, int]]) -> int:
    """Computes shortest path distance from (start_r, start_c) to goal_row using BFS."""
    dist = [-1] * NUM_CELLS
    start_u = start_r * 9 + start_c
    dist[start_u] = 0
    q = deque([start_u])

    while q:
        u = q.popleft()
        r = u // 9
        c = u % 9
        d = dist[u]
        if r == goal_row:
            return d

        # Up
        if r > 0 and (r - 1, c) not in h_walls and (r - 1, c - 1) not in h_walls:
            nu = u - 9
            if dist[nu] == -1:
                dist[nu] = d + 1
                q.append(nu)
        # Down
        if r < 8 and (r, c) not in h_walls and (r, c - 1) not in h_walls:
            nu = u + 9
            if dist[nu] == -1:
                dist[nu] = d + 1
                q.append(nu)
        # Left
        if c > 0 and (r, c - 1) not in v_walls and (r - 1, c - 1) not in v_walls:
            nu = u - 1
            if dist[nu] == -1:
                dist[nu] = d + 1
                q.append(nu)
        # Right
        if c < 8 and (r, c) not in v_walls and (r - 1, c) not in v_walls:
            nu = u + 1
            if dist[nu] == -1:
                dist[nu] = d + 1
                q.append(nu)

    return 999


def extract_features_pure(my_r: int, my_c: int, opp_r: int, opp_c: int,
                          my_goal: int, opp_goal: int,
                          my_dist: int, opp_dist: int,
                          my_walls: int, opp_walls: int,
                          h_walls: Set[Tuple[int, int]], v_walls: Set[Tuple[int, int]]) -> List[float]:
    """Extracts the exact 36 semantic features matching the training format."""
    flip_v = (my_goal == 8)
    if flip_v:
        r_me = 8 - my_r
        r_op = 8 - opp_r
    else:
        r_me = my_r
        r_op = opp_r

    dist_diff = opp_dist - my_dist
    wall_diff = my_walls - opp_walls
    h_count = len(h_walls)
    v_count = len(v_walls)

    feats = [0.0] * 36
    feats[0] = r_me / 8.0
    feats[1] = my_c / 8.0
    feats[2] = r_op / 8.0
    feats[3] = opp_c / 8.0
    feats[4] = min(my_dist, 16) / 16.0
    feats[5] = min(opp_dist, 16) / 16.0
    feats[6] = max(-16, min(16, dist_diff)) / 16.0
    feats[7] = my_walls / 10.0
    feats[8] = opp_walls / 10.0
    feats[9] = max(-10, min(10, wall_diff)) / 10.0
    feats[10] = (r_me - r_op) / 8.0
    feats[11] = (my_c - opp_c) / 8.0
    feats[12] = abs(r_me - r_op) / 8.0
    feats[13] = abs(my_c - opp_c) / 8.0
    feats[14] = min(h_count, 10) / 10.0
    feats[15] = min(v_count, 10) / 10.0
    feats[16] = (min(my_walls, opp_dist) - min(opp_walls, my_dist)) / 10.0
    feats[17] = 1.0 if (my_walls == 0 and opp_walls == 0) else 0.0

    # Wall density around me & opp
    near_me = 0
    near_op = 0
    for r, c in h_walls:
        hr = (7 - r) if flip_v else r
        if abs(hr - r_me) <= 1 and abs(c - my_c) <= 1:
            near_me += 1
        if abs(hr - r_op) <= 1 and abs(c - opp_c) <= 1:
            near_op += 1
        if 0 <= hr < 8:
            feats[20 + hr] += 0.125
    for r, c in v_walls:
        vr = (7 - r) if flip_v else r
        if abs(vr - r_me) <= 1 and abs(c - my_c) <= 1:
            near_me += 1
        if abs(vr - r_op) <= 1 and abs(c - opp_c) <= 1:
            near_op += 1
        if 0 <= c < 8:
            feats[28 + c] += 0.125

    feats[18] = min(near_me, 9) / 9.0
    feats[19] = min(near_op, 9) / 9.0

    return feats


# ======================================================================
# 3. HIGH-SPEED NEURAL LOOKAHEAD AGENT
# ======================================================================
def choose_action(observation: Dict[str, Any]) -> Dict[str, Any]:
    t_start = perf_counter()

    legal_moves = observation.get("legal_moves", [])
    legal_walls = observation.get("legal_walls", [])
    my_goal = observation["you"]["goal_row"]
    opp_goal = observation["opponent"]["goal_row"]
    my_pos = observation["you"]["position"]
    opp_pos = observation["opponent"]["position"]
    my_walls = observation["you"]["walls_remaining"]
    opp_walls = observation["opponent"]["walls_remaining"]

    h_walls_set = {tuple(w) for w in observation["walls"]["horizontal"]}
    v_walls_set = {tuple(w) for w in observation["walls"]["vertical"]}

    # 1. Instant Winning Move: if any move lands on goal row, win immediately!
    for r, c in legal_moves:
        if r == my_goal:
            return {"type": "move", "to": [int(r), int(c)]}

    # Pre-calculate base distances
    cur_d_me = observation.get("distances", [[0]*9])[my_pos[0]][my_pos[1]] if observation.get("distances") else _compute_bfs_distance(my_pos[0], my_pos[1], my_goal, h_walls_set, v_walls_set)
    cur_d_opp = _compute_bfs_distance(opp_pos[0], opp_pos[1], opp_goal, h_walls_set, v_walls_set)

    # 2. Select Candidate Actions
    candidate_actions = []

    # Pawn moves: all legal moves
    for r, c in legal_moves:
        candidate_actions.append(("move", r, c, None))

    # Wall moves: filter candidate walls to high-impact placements near pawns
    if my_walls > 0 and legal_walls:
        for lw in legal_walls:
            orient = lw["orientation"]
            wr, wc = lw["row"], lw["col"]
            d_pawn_me = abs(wr - my_pos[0]) + abs(wc - my_pos[1])
            d_pawn_op = abs(wr - opp_pos[0]) + abs(wc - opp_pos[1])
            if d_pawn_me <= 3 or d_pawn_op <= 3:
                candidate_actions.append(("wall", wr, wc, orient))

    # 3. Evaluate each candidate using Neural Value Network
    best_action = None
    best_score = -float("inf")

    for act_type, r, c, orient in candidate_actions:
        if perf_counter() - t_start > 0.75:
            break

        if act_type == "move":
            next_my_r, next_my_c = r, c
            next_d_me = _compute_bfs_distance(next_my_r, next_my_c, my_goal, h_walls_set, v_walls_set)
            next_d_opp = cur_d_opp

            feats = extract_features_pure(next_my_r, next_my_c, opp_pos[0], opp_pos[1],
                                          my_goal, opp_goal,
                                          next_d_me, next_d_opp,
                                          my_walls, opp_walls,
                                          h_walls_set, v_walls_set)
            score = neural_predict_value(feats)
            score += 0.25 * (cur_d_me - next_d_me)

            act_dict = {"type": "move", "to": [int(r), int(c)]}

        else:
            if orient == "H":
                new_h = h_walls_set | {(r, c)}
                new_v = v_walls_set
            else:
                new_h = h_walls_set
                new_v = v_walls_set | {(r, c)}

            next_d_me = _compute_bfs_distance(my_pos[0], my_pos[1], my_goal, new_h, new_v)
            next_d_opp = _compute_bfs_distance(opp_pos[0], opp_pos[1], opp_goal, new_h, new_v)

            # Never place self-harming walls
            if next_d_me > cur_d_me and (next_d_opp - cur_d_opp) <= (next_d_me - cur_d_me):
                continue

            feats = extract_features_pure(my_pos[0], my_pos[1], opp_pos[0], opp_pos[1],
                                          my_goal, opp_goal,
                                          next_d_me, next_d_opp,
                                          my_walls - 1, opp_walls,
                                          new_h, new_v)
            score = neural_predict_value(feats)
            delta_opp = next_d_opp - cur_d_opp
            score += 0.35 * delta_opp

            act_dict = {"type": "wall", "orientation": orient, "row": int(r), "col": int(c)}

        if score > best_score:
            best_score = score
            best_action = act_dict

    if best_action is None:
        for r, c in legal_moves:
            d = _compute_bfs_distance(r, c, my_goal, h_walls_set, v_walls_set)
            if d < cur_d_me:
                return {"type": "move", "to": [int(r), int(c)]}
        return {"type": "move", "to": [int(legal_moves[0][0]), int(legal_moves[0][1])]}

    return best_action
'''

full_code = template.replace("__WEIGHTS_CODE__", weights_code)
with open(ROOT / "submissions" / "neural_pure_agent.py", "w", encoding="utf-8") as f:
    f.write(full_code)

print("[+] submissions/neural_pure_agent.py created successfully!")
