"""Builds submissions/neural_pure_agent.py with 2-Ply Alpha-Beta Neural Minimax Search."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "training" / "distilled_weights.py", "r", encoding="utf-8") as f:
    weights_code = f.read()

template = '''"""Pure Python Neural Network Agent with 2-Ply Alpha-Beta Minimax.

100% Python Standard Library Compliant:
- NO torch, NO numpy, NO external dependencies.
- Distilled 2-Layer Neural Network (36 -> 32 -> 16 -> 1) trained on 19,446 expert states.
- 2-Ply Minimax with Alpha-Beta Pruning: predicts opponent's best response to prevent traps!
- Dynamic time budget (0.65s safety margin under the 1.0s limit).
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
_DIRECTIONS = ((-1, 0), (0, -1), (0, 1), (1, 0))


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
    """Extracts 36 semantic features matching the training format."""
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


def _edge_open(r1: int, c1: int, r2: int, c2: int,
               h_walls: Set[Tuple[int, int]], v_walls: Set[Tuple[int, int]]) -> bool:
    if abs(r1 - r2) + abs(c1 - c2) != 1:
        return False
    if r1 != r2:
        er = min(r1, r2)
        return (er, c1) not in h_walls and (er, c1 - 1) not in h_walls
    ec = min(c1, c2)
    return (r1, ec) not in v_walls and (r1 - 1, ec) not in v_walls


def get_legal_pawn_moves(pos: Tuple[int, int], other_pos: Tuple[int, int],
                         h_walls: Set[Tuple[int, int]], v_walls: Set[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Generates legal pawn moves following standard Quoridor rules."""
    r, c = pos
    destinations = []
    for dr, dc in _DIRECTIONS:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < 9 and 0 <= nc < 9):
            continue
        if not _edge_open(r, c, nr, nc, h_walls, v_walls):
            continue
        if (nr, nc) != other_pos:
            destinations.append((nr, nc))
            continue
        # Jump over opponent
        jr, jc = nr + dr, nc + dc
        if 0 <= jr < 9 and 0 <= jc < 9 and _edge_open(nr, nc, jr, jc, h_walls, v_walls):
            destinations.append((jr, jc))
        else:
            # Diagonal hops
            for sdr, sdc in ((dc, dr), (-dc, -dr)):
                sr, sc = nr + sdr, nc + sdc
                if 0 <= sr < 9 and 0 <= sc < 9 and _edge_open(nr, nc, sr, sc, h_walls, v_walls):
                    destinations.append((sr, sc))
    return destinations


# ======================================================================
# 3. 2-PLY NEURAL MINIMAX SEARCH (WITH ALPHA-BETA PRUNING)
# ======================================================================
def choose_action(observation: Dict[str, Any]) -> Dict[str, Any]:
    t_start = perf_counter()

    legal_moves = observation.get("legal_moves", [])
    legal_walls = observation.get("legal_walls", [])
    my_goal = observation["you"]["goal_row"]
    opp_goal = observation["opponent"]["goal_row"]
    my_pos = tuple(observation["you"]["position"])
    opp_pos = tuple(observation["opponent"]["position"])
    my_walls = observation["you"]["walls_remaining"]
    opp_walls = observation["opponent"]["walls_remaining"]

    h_walls_set = {tuple(w) for w in observation["walls"]["horizontal"]}
    v_walls_set = {tuple(w) for w in observation["walls"]["vertical"]}

    # 1. Instant Winning Move: if any move reaches goal row, win immediately!
    for r, c in legal_moves:
        if r == my_goal:
            return {"type": "move", "to": [int(r), int(c)]}

    cur_d_me = observation.get("distances", [[0]*9])[my_pos[0]][my_pos[1]] if observation.get("distances") else _compute_bfs_distance(my_pos[0], my_pos[1], my_goal, h_walls_set, v_walls_set)
    cur_d_opp = _compute_bfs_distance(opp_pos[0], opp_pos[1], opp_goal, h_walls_set, v_walls_set)

    # 2. Select Candidate My-Actions (Ply 1)
    cand_moves = [("move", r, c, None) for r, c in legal_moves]
    cand_walls = []
    if my_walls > 0 and legal_walls:
        for lw in legal_walls:
            orient = lw["orientation"]
            wr, wc = lw["row"], lw["col"]
            d_pawn_me = abs(wr - my_pos[0]) + abs(wc - my_pos[1])
            d_pawn_op = abs(wr - opp_pos[0]) + abs(wc - opp_pos[1])
            if d_pawn_me <= 3 or d_pawn_op <= 3:
                cand_walls.append(("wall", wr, wc, orient))

    # Priority ordering: forward pawn moves first, then strategic walls
    cand_moves.sort(key=lambda m: abs(m[1] - my_goal))
    my_candidates = cand_moves + cand_walls[:18]

    best_action = None
    alpha = -float("inf")
    time_limit = 0.65  # 0.65s safety budget strictly under 1.0s limit

    for act_type, r, c, orient in my_candidates:
        if perf_counter() - t_start > time_limit:
            break

        # Simulate My Action
        if act_type == "move":
            sim_my_pos = (r, c)
            sim_h = h_walls_set
            sim_v = v_walls_set
            sim_my_walls = my_walls
            sim_d_me = _compute_bfs_distance(r, c, my_goal, sim_h, sim_v)
            sim_d_opp = cur_d_opp
            act_dict = {"type": "move", "to": [int(r), int(c)]}
        else:
            sim_my_pos = my_pos
            sim_h = (h_walls_set | {(r, c)}) if orient == "H" else h_walls_set
            sim_v = (v_walls_set | {(r, c)}) if orient == "V" else v_walls_set
            sim_my_walls = my_walls - 1
            sim_d_me = _compute_bfs_distance(my_pos[0], my_pos[1], my_goal, sim_h, sim_v)
            sim_d_opp = _compute_bfs_distance(opp_pos[0], opp_pos[1], opp_goal, sim_h, sim_v)

            # Prune self-harming walls
            if sim_d_me > cur_d_me and (sim_d_opp - cur_d_opp) <= (sim_d_me - cur_d_me):
                continue
            act_dict = {"type": "wall", "orientation": orient, "row": int(r), "col": int(c)}

        # Ply 2: Opponent's Minimizing Turn
        # Opponent tries to minimize my score (find their best counter)
        opp_responses = get_legal_pawn_moves(opp_pos, sim_my_pos, sim_h, sim_v)
        min_score = float("inf")

        # Check opponent pawn moves
        for orow, ocol in opp_responses:
            if orow == opp_goal:
                # Opponent can win immediately! Severe penalty!
                min_score = -1000.0
                break

            od_opp = _compute_bfs_distance(orow, ocol, opp_goal, sim_h, sim_v)
            feats = extract_features_pure(sim_my_pos[0], sim_my_pos[1], orow, ocol,
                                          my_goal, opp_goal,
                                          sim_d_me, od_opp,
                                          sim_my_walls, opp_walls,
                                          sim_h, sim_v)
            score = neural_predict_value(feats)
            # Add path difference bonus
            score += 0.3 * (od_opp - sim_d_me)

            if score < min_score:
                min_score = score
                if min_score <= alpha:
                    # Alpha-Beta cutoff!
                    break

        # Check if opponent can place a lethal trap wall
        if min_score > alpha and opp_walls > 0:
            # Sample critical wall positions in front of me
            sample_walls = [(sim_my_pos[0], sim_my_pos[1], "H"), (sim_my_pos[0] - 1, sim_my_pos[1], "H"),
                            (sim_my_pos[0], sim_my_pos[1], "V"), (sim_my_pos[0], sim_my_pos[1] - 1, "V")]
            for wr, wc, wo in sample_walls:
                if not (0 <= wr < 8 and 0 <= wc < 8):
                    continue
                if wo == "H" and (wr, wc) not in sim_h and (wr, wc - 1) not in sim_h and (wr, wc + 1) not in sim_h:
                    trap_h = sim_h | {(wr, wc)}
                    trap_d_me = _compute_bfs_distance(sim_my_pos[0], sim_my_pos[1], my_goal, trap_h, sim_v)
                    if trap_d_me > sim_d_me + 2:
                        feats = extract_features_pure(sim_my_pos[0], sim_my_pos[1], opp_pos[0], opp_pos[1],
                                                      my_goal, opp_goal,
                                                      trap_d_me, sim_d_opp,
                                                      sim_my_walls, opp_walls - 1,
                                                      trap_h, sim_v)
                        score = neural_predict_value(feats) + 0.3 * (sim_d_opp - trap_d_me)
                        if score < min_score:
                            min_score = score

        if min_score > alpha:
            alpha = min_score
            best_action = act_dict

    if best_action is None:
        # Fallback to shortest path move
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

print("[+] Upgraded submissions/neural_pure_agent.py with 2-Ply Alpha-Beta Neural Minimax!")
