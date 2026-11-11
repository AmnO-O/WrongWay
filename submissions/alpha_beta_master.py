"""Alpha-Beta Master Agent for Wrongway Arena.

Grandmaster-level Alpha-Beta Negamax engine faithfully ported and optimized
from wrongway.app's tournament-winning architecture with Transposition Table (TT)
and Principal Variation (PV) move ordering.

Key Architectural Pillars:
1. Critical Path Interdiction: BFS-guided shortest path DAG edge interdiction
   (restricts wall consideration from 128 to ~6-14 decisive placements).
2. Deep Negamax Search with Alpha-Beta Pruning:
   - Zobrist-hashed Transposition Table with EXACT/LOWER/UPPER bound pruning.
   - Principal Variation (PV) move ordering: previously found best moves searched first.
   - Root search uses null-window / aspiration pruning for massive speedups.
   - Atomic iterative deepening: aborted depths are discarded cleanly so
     move rankings are never corrupted.
3. Master Evaluation Function (botWert):
   - Tempo (g0)
   - Shortest path distance difference (g1)
   - Remaining wall differential (g2)
   - Effective wall capacity (g3 = min(w_me, d_op) - min(w_op, d_me))
   - Pure footrace endgame (g4)
   - Zero-wall asymmetry penalty (g5)
4. Multi-Wall Trap & Defense Interception (botExtra / botPaare):
   - Proactively detects 2-wall traps and inserts counter-intersecting walls.
5. Strict Time Budgeting:
   - Dynamic 0.65s time allocation ensuring 100% compliant execution under 1.0s.
"""

from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

NUM_CELLS = 81
NUM_WALL_SLOTS = 64
BOT_WIN = 100000.0

# Master parameters from wrongway.app race.hard[0] (Mauerer Grandmaster):
STYLE_G = [53.4, 100.0, 131.4, 59.2, 762.1, -182.9]
PARAM_TOL = 0.0    # Strict optimal choice in tournament play
PARAM_WB = 40.0    # Wall placement bias
PARAM_KR = 200.0   # Oscillation / backtrack penalty
PARAM_VD = 60.0    # Forward drive bonus
PARAM_K = 6        # Max candidate walls at depth >= 2
PARAM_K1 = 4       # Max candidate walls at depth 1
PARAM_TL = 6       # Search horizon along shortest path DAG
PARAM_XP = 2       # Trap search ply threshold
PARAM_TS = 3       # Trap pair candidate horizon
PARAM_NM = 50.0    # Threshold for purposeful non-forward / wall moves

# TT Bound flags
FLAG_EXACT = 0
FLAG_LOWER = 1
FLAG_UPPER = 2

# Deterministic Zobrist hashes (PRNG with fixed seed)
_seed = 0x9E3779B9
def _rand64():
    global _seed
    _seed = (_seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    return _seed

ZOB_POS0 = [_rand64() for _ in range(NUM_CELLS)]
ZOB_POS1 = [_rand64() for _ in range(NUM_CELLS)]
ZOB_HW = [_rand64() for _ in range(NUM_WALL_SLOTS)]
ZOB_VW = [_rand64() for _ in range(NUM_WALL_SLOTS)]
ZOB_TURN = _rand64()

# Persistent memory across turns within a game
_last_player_id = -1
_recent_positions: List[int] = []


def _get_neighbors(u: int, op: int, dn: List[int], rt: List[int]) -> List[int]:
    """Generates legal pawn moves following standard Quoridor jump/diagonal rules."""
    moves = []
    # 4 directions: 0: up (-9), 1: down (+9), 2: left (-1), 3: right (+1)
    for k in range(4):
        x = -1
        if k == 0:
            if u >= 9 and not dn[u - 9]:
                x = u - 9
        elif k == 1:
            if u < 72 and not dn[u]:
                x = u + 9
        elif k == 2:
            if u % 9 > 0 and not rt[u - 1]:
                x = u - 1
        elif k == 3:
            if u % 9 < 8 and not rt[u]:
                x = u + 1

        if x < 0:
            continue
        if x != op:
            moves.append(x)
            continue

        # Straight jump over adjacent opponent
        y = -1
        if k == 0:
            if op >= 9 and not dn[op - 9]:
                y = op - 9
        elif k == 1:
            if op < 72 and not dn[op]:
                y = op + 9
        elif k == 2:
            if op % 9 > 0 and not rt[op - 1]:
                y = op - 1
        elif k == 3:
            if op % 9 < 8 and not rt[op]:
                y = op + 1

        if y >= 0:
            moves.append(y)
            continue

        # Diagonal hops if straight jump blocked
        if k < 2:  # vertical movement: hop left or right
            if op % 9 > 0 and not rt[op - 1]:
                moves.append(op - 1)
            if op % 9 < 8 and not rt[op]:
                moves.append(op + 1)
        else:  # horizontal movement: hop up or down
            if op >= 9 and not dn[op - 9]:
                moves.append(op - 9)
            if op < 72 and not dn[op]:
                moves.append(op + 9)

    return moves


def _compute_dist_field(goal_row: int, dn: List[int], rt: List[int]) -> List[int]:
    """Runs reverse BFS from the entire goal row to compute distance for all 81 cells."""
    dist = [999] * NUM_CELLS
    q = [0] * NUM_CELLS
    head = 0
    tail = 0
    start = goal_row * 9
    for c in range(9):
        u = start + c
        dist[u] = 0
        q[tail] = u
        tail += 1

    while head < tail:
        u = q[head]
        head += 1
        d = dist[u] + 1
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

    return dist


def _is_wall_free(v: int, r: int, c: int, hw: List[int], vw: List[int]) -> bool:
    """Checks physical wall overlap or crossing without running BFS."""
    idx = r * 8 + c
    if v == 0:  # Horizontal
        if hw[idx]:
            return False
        if c > 0 and hw[idx - 1]:
            return False
        if c < 7 and hw[idx + 1]:
            return False
        if vw[idx]:
            return False
        return True
    else:  # Vertical
        if vw[idx]:
            return False
        if r > 0 and vw[idx - 8]:
            return False
        if r < 7 and vw[idx + 8]:
            return False
        if hw[idx]:
            return False
        return True


def _toggle_wall(v: int, r: int, c: int, delta: int, dn: List[int], rt: List[int], hw: List[int], vw: List[int]):
    """Adds (delta=1) or removes (delta=-1) a wall on the board."""
    idx = r * 8 + c
    if v == 0:
        hw[idx] += delta
        dn[r * 9 + c] += delta
        dn[r * 9 + c + 1] += delta
    else:
        vw[idx] += delta
        rt[r * 9 + c] += delta
        rt[(r + 1) * 9 + c] += delta


def _toggle_wall_idx(idx: int, delta: int, dn: List[int], rt: List[int], hw: List[int], vw: List[int]):
    v = 1 if idx >= 64 else 0
    rc = idx - 64 if v == 1 else idx
    _toggle_wall(v, rc // 8, rc % 8, delta, dn, rt, hw, vw)


def _get_critical_candidates(op: int, Fop: List[int], tl: int, dn: List[int], rt: List[int]) -> List[int]:
    """Finds all wall slots that cut an edge along the opponent's shortest-path DAG."""
    candidates: List[int] = []
    visited_cells = set()
    visited_walls = set()
    grenze = Fop[op] - tl
    q = [op]
    visited_cells.add(op)
    head = 0

    while head < len(q):
        u = q[head]
        head += 1
        d = Fop[u]
        if d == 0 or d <= grenze:
            continue
        r = u // 9
        c = u % 9

        # Up
        if r > 0 and not dn[u - 9] and Fop[u - 9] == d - 1:
            for wc in (c, c - 1):
                if 0 <= r - 1 <= 7 and 0 <= wc <= 7:
                    w_idx = (r - 1) * 8 + wc
                    if w_idx not in visited_walls:
                        visited_walls.add(w_idx)
                        candidates.append(w_idx)
            if (u - 9) not in visited_cells:
                visited_cells.add(u - 9)
                q.append(u - 9)

        # Down
        if r < 8 and not dn[u] and Fop[u + 9] == d - 1:
            for wc in (c, c - 1):
                if 0 <= r <= 7 and 0 <= wc <= 7:
                    w_idx = r * 8 + wc
                    if w_idx not in visited_walls:
                        visited_walls.add(w_idx)
                        candidates.append(w_idx)
            if (u + 9) not in visited_cells:
                visited_cells.add(u + 9)
                q.append(u + 9)

        # Left
        if c > 0 and not rt[u - 1] and Fop[u - 1] == d - 1:
            for wr in (r, r - 1):
                if 0 <= wr <= 7 and 0 <= c - 1 <= 7:
                    w_idx = 64 + wr * 8 + (c - 1)
                    if w_idx not in visited_walls:
                        visited_walls.add(w_idx)
                        candidates.append(w_idx)
            if (u - 1) not in visited_cells:
                visited_cells.add(u - 1)
                q.append(u - 1)

        # Right
        if c < 8 and not rt[u] and Fop[u + 1] == d - 1:
            for wr in (r, r - 1):
                if 0 <= wr <= 7 and 0 <= c <= 7:
                    w_idx = 64 + wr * 8 + c
                    if w_idx not in visited_walls:
                        visited_walls.add(w_idx)
                        candidates.append(w_idx)
            if (u + 1) not in visited_cells:
                visited_cells.add(u + 1)
                q.append(u + 1)

    return candidates


def _evaluate_state(s: int, dMe: int, dOp: int, wMe: int, wOp: int) -> float:
    """Master Quoridor heuristic evaluation (botWert)."""
    g = STYLE_G
    race_score = 0.0
    if wMe == 0 and wOp == 0:
        race_score = 1.0 if dMe <= dOp else -1.0
    wall_exhaustion = (1.0 if wOp == 0 else 0.0) - (1.0 if wMe == 0 else 0.0)

    return (
        g[0]
        + g[1] * (dOp - dMe)
        + g[2] * (wMe - wOp)
        + g[3] * (min(wMe, dOp) - min(wOp, dMe))
        + g[4] * race_score
        + g[5] * wall_exhaustion
    )


def _get_scored_wall_moves(
    s: int,
    F0: List[int],
    F1: List[int],
    pos: List[int],
    goals: List[int],
    dn: List[int],
    rt: List[int],
    hw: List[int],
    vw: List[int],
    tl: int,
    max_k: int,
) -> List[Dict[str, Any]]:
    """Evaluates candidate interdiction walls and sorts by net gain."""
    o = 1 - s
    me = pos[s]
    op = pos[o]
    Fme = F1 if s == 1 else F0
    Fop = F0 if s == 1 else F1
    dMe = Fme[me]
    dOp = Fop[op]

    candidates = _get_critical_candidates(op, Fop, tl, dn, rt)
    scored: List[Dict[str, Any]] = []

    for w_idx in candidates:
        v = 1 if w_idx >= 64 else 0
        rc = w_idx - 64 if v == 1 else w_idx
        r = rc // 8
        c = rc % 8

        if not _is_wall_free(v, r, c, hw, vw):
            continue

        _toggle_wall(v, r, c, 1, dn, rt, hw, vw)
        nOp = _compute_dist_field(goals[o], dn, rt)
        if nOp[op] >= 999 or nOp[op] - dOp < 1:
            _toggle_wall(v, r, c, -1, dn, rt, hw, vw)
            continue

        nMe = _compute_dist_field(goals[s], dn, rt)
        _toggle_wall(v, r, c, -1, dn, rt, hw, vw)

        if nMe[me] >= 999:
            continue

        gain = (nOp[op] - dOp) - (nMe[me] - dMe)
        scored.append({
            "idx": w_idx,
            "f0": nOp if s == 1 else nMe,
            "f1": nMe if s == 1 else nOp,
            "gain": gain,
        })

    scored.sort(key=lambda item: item["gain"], reverse=True)
    return scored[:max_k]


def _test_silent_wall(
    s: int,
    w_idx: int,
    F0: List[int],
    F1: List[int],
    pos: List[int],
    goals: List[int],
    dn: List[int],
    rt: List[int],
    hw: List[int],
    vw: List[int],
) -> Optional[Dict[str, Any]]:
    """Validates a silent or protective trap wall."""
    o = 1 - s
    me = pos[s]
    op = pos[o]
    Fme = F1 if s == 1 else F0
    dMe = Fme[me]

    v = 1 if w_idx >= 64 else 0
    rc = w_idx - 64 if v == 1 else w_idx
    r = rc // 8
    c = rc % 8

    if not _is_wall_free(v, r, c, hw, vw):
        return None

    _toggle_wall(v, r, c, 1, dn, rt, hw, vw)
    nOp = _compute_dist_field(goals[o], dn, rt)
    nMe = _compute_dist_field(goals[s], dn, rt)
    _toggle_wall(v, r, c, -1, dn, rt, hw, vw)

    if nOp[op] >= 999 or nMe[me] >= 999 or nMe[me] > dMe:
        return None

    return {
        "idx": w_idx,
        "f0": nOp if s == 1 else nMe,
        "f1": nMe if s == 1 else nOp,
    }


def _find_trap_pairs(
    a: int,
    F0: List[int],
    F1: List[int],
    ts: int,
    max_n: int,
    pos: List[int],
    goals: List[int],
    dn: List[int],
    rt: List[int],
    hw: List[int],
    vw: List[int],
) -> List[Dict[str, Any]]:
    """Identifies 2-wall traps that create a detour of >= 3 steps."""
    v_player = 1 - a
    pv = pos[v_player]
    Fv = F1 if v_player == 1 else F0
    dv = Fv[pv]

    k1 = _get_critical_candidates(pv, Fv, ts, dn, rt)
    pairs = []

    for x in k1:
        v1 = 1 if x >= 64 else 0
        rc1 = x - 64 if v1 == 1 else x
        r1 = rc1 // 8
        c1 = rc1 % 8
        if not _is_wall_free(v1, r1, c1, hw, vw):
            continue

        _toggle_wall(v1, r1, c1, 1, dn, rt, hw, vw)
        Fa = _compute_dist_field(goals[v_player], dn, rt)
        if Fa[pv] < 999:
            k2 = _get_critical_candidates(pv, Fa, ts, dn, rt)
            for y in k2:
                v2 = 1 if y >= 64 else 0
                rc2 = y - 64 if v2 == 1 else y
                r2 = rc2 // 8
                c2 = rc2 % 8
                if not _is_wall_free(v2, r2, c2, hw, vw):
                    continue

                _toggle_wall(v2, r2, c2, 1, dn, rt, hw, vw)
                Fb = _compute_dist_field(goals[v_player], dn, rt)
                detour = Fb[pv] - dv
                if Fb[pv] < 999 and detour >= 3:
                    pairs.append({"a": x, "b": y, "g": detour, "g1": Fa[pv] - dv})
                _toggle_wall(v2, r2, c2, -1, dn, rt, hw, vw)
        _toggle_wall(v1, r1, c1, -1, dn, rt, hw, vw)

    pairs.sort(key=lambda p: p["g"], reverse=True)
    return pairs[:max_n]


def _get_conflicting_slots(idx: int) -> List[int]:
    """Returns wall indices that overlap or cross slot idx."""
    v = 1 if idx >= 64 else 0
    rc = idx - 64 if v == 1 else idx
    r = rc // 8
    c = rc % 8
    conflicts = []
    if v == 0:  # Horizontal
        if c > 0:
            conflicts.append(rc - 1)
        if c < 7:
            conflicts.append(rc + 1)
        conflicts.append(64 + rc)  # Crossing vertical
    else:  # Vertical
        if r > 0:
            conflicts.append(64 + rc - 8)
        if r < 7:
            conflicts.append(64 + rc + 8)
        conflicts.append(rc)  # Crossing horizontal
    return conflicts


def _get_extra_trap_walls(
    s: int,
    F0: List[int],
    F1: List[int],
    pos: List[int],
    goals: List[int],
    dn: List[int],
    rt: List[int],
    hw: List[int],
    vw: List[int],
) -> List[Dict[str, Any]]:
    """Finds protective counter-trap walls and own trap setup walls."""
    opp_pairs = _find_trap_pairs(1 - s, F0, F1, PARAM_TS, 4, pos, goals, dn, rt, hw, vw)
    defense_table: Dict[int, float] = {}

    for pair in opp_pairs:
        for conf in _get_conflicting_slots(pair["a"]):
            if conf not in defense_table or defense_table[conf] < pair["g"]:
                defense_table[conf] = pair["g"]
        for conf in _get_conflicting_slots(pair["b"]):
            gain_b = pair["g"] - pair["g1"]
            if conf not in defense_table or defense_table[conf] < gain_b:
                defense_table[conf] = gain_b

    extra_walls = []
    sorted_defenses = sorted(defense_table.items(), key=lambda kv: kv[1], reverse=True)
    for slot, _ in sorted_defenses[:4]:
        silent = _test_silent_wall(s, slot, F0, F1, pos, goals, dn, rt, hw, vw)
        if silent:
            extra_walls.append(silent)

    return extra_walls


class AlphaBetaSearcher:
    """Negamax Alpha-Beta engine with Transposition Table and dynamic time cutoff."""

    def __init__(self, time_limit: float = 0.65):
        self.time_limit = time_limit
        self.start_time = 0.0
        self.nodes = 0
        self.aborted = False
        self.tt: Dict[int, Tuple[int, int, float, Any]] = {}

    def search(
        self,
        s: int,
        zob: int,
        F0: List[int],
        F1: List[int],
        pos: List[int],
        goals: List[int],
        barr: List[int],
        dn: List[int],
        rt: List[int],
        hw: List[int],
        vw: List[int],
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
    ) -> float:
        self.nodes += 1
        if (self.nodes & 63) == 0:
            if perf_counter() - self.start_time > self.time_limit:
                self.aborted = True
                return 0.0

        o = 1 - s
        me = pos[s]
        op = pos[o]
        Fme = F1 if s == 1 else F0
        Fop = F0 if s == 1 else F1

        # Check immediate win
        goal_r = goals[s]
        moves = _get_neighbors(me, op, dn, rt)
        for dest in moves:
            if dest // 9 == goal_r:
                return float(BOT_WIN - ply)

        if depth <= 0:
            return _evaluate_state(s, Fme[me], Fop[op], barr[s], barr[o])

        # Transposition Table lookup
        orig_alpha = alpha
        pv_move = None
        tt_entry = self.tt.get(zob)
        if tt_entry is not None:
            tt_depth, tt_flag, tt_val, pv_move = tt_entry
            if tt_depth >= depth:
                if tt_flag == FLAG_EXACT:
                    return tt_val
                elif tt_flag == FLAG_LOWER and tt_val > alpha:
                    alpha = tt_val
                elif tt_flag == FLAG_UPPER and tt_val < beta:
                    beta = tt_val
                if alpha >= beta:
                    return tt_val

        best = -float("inf")
        best_move_key = None

        # Sort moves: PV move first, then by distance to goal
        if pv_move is not None and isinstance(pv_move, int) and pv_move in moves:
            moves.remove(pv_move)
            moves.insert(0, pv_move)
        else:
            moves.sort(key=lambda cell: Fme[cell])

        # 1. Search pawn moves
        for dest in moves:
            pos[s] = dest
            # Zobrist update for pawn move
            next_zob = zob ^ (ZOB_POS0[me] ^ ZOB_POS0[dest] if s == 0 else ZOB_POS1[me] ^ ZOB_POS1[dest]) ^ ZOB_TURN
            val = -self.search(
                o, next_zob, F0, F1, pos, goals, barr, dn, rt, hw, vw, depth - 1, -beta, -alpha, ply + 1
            )
            pos[s] = me

            if self.aborted:
                return 0.0
            if val > best:
                best = val
                best_move_key = dest
                if val > alpha:
                    alpha = val
                    if alpha >= beta:
                        break

        # 2. Search tactical wall moves
        if barr[s] > 0 and alpha < beta:
            max_k = PARAM_K if depth >= 2 else PARAM_K1
            scored_walls = _get_scored_wall_moves(
                s, F0, F1, pos, goals, dn, rt, hw, vw, PARAM_TL, max_k
            )

            seen_wall_indices = set()
            for w in scored_walls:
                w_idx = w["idx"]
                seen_wall_indices.add(w_idx)
                _toggle_wall_idx(w_idx, 1, dn, rt, hw, vw)
                barr[s] -= 1
                
                wall_zob = ZOB_HW[w_idx] if w_idx < 64 else ZOB_VW[w_idx - 64]
                next_zob = zob ^ wall_zob ^ ZOB_TURN
                
                val = -self.search(
                    o, next_zob, w["f0"], w["f1"], pos, goals, barr, dn, rt, hw, vw, depth - 1, -beta, -alpha, ply + 1
                )
                barr[s] += 1
                _toggle_wall_idx(w_idx, -1, dn, rt, hw, vw)

                if self.aborted:
                    return 0.0
                if val > best:
                    best = val
                    best_move_key = ("W", w_idx)
                    if val > alpha:
                        alpha = val
                        if alpha >= beta:
                            break

            # Trap defense search (only at early plies)
            if ply <= PARAM_XP and depth >= 2 and alpha < beta:
                extras = _get_extra_trap_walls(s, F0, F1, pos, goals, dn, rt, hw, vw)
                for ex in extras:
                    ex_idx = ex["idx"]
                    if ex_idx in seen_wall_indices:
                        continue
                    _toggle_wall_idx(ex_idx, 1, dn, rt, hw, vw)
                    barr[s] -= 1
                    wall_zob = ZOB_HW[ex_idx] if ex_idx < 64 else ZOB_VW[ex_idx - 64]
                    next_zob = zob ^ wall_zob ^ ZOB_TURN
                    
                    val = -self.search(
                        o, next_zob, ex["f0"], ex["f1"], pos, goals, barr, dn, rt, hw, vw, depth - 1, -beta, -alpha, ply + 1
                    )
                    barr[s] += 1
                    _toggle_wall_idx(ex_idx, -1, dn, rt, hw, vw)

                    if self.aborted:
                        return 0.0
                    if val > best:
                        best = val
                        best_move_key = ("W", ex_idx)
                        if val > alpha:
                            alpha = val
                            if alpha >= beta:
                                break

        result_val = _evaluate_state(s, Fme[me], Fop[op], barr[s], barr[o]) if best == -float("inf") else best

        # Store in TT
        if not self.aborted:
            if result_val <= orig_alpha:
                flag = FLAG_UPPER
            elif result_val >= beta:
                flag = FLAG_LOWER
            else:
                flag = FLAG_EXACT
            self.tt[zob] = (depth, flag, result_val, best_move_key)

        return result_val


def choose_action(observation: Dict[str, Any]) -> Dict[str, Any]:
    """Tournament-grade action selection adhering to the arena protocol."""
    global _last_player_id, _recent_positions

    start_time = perf_counter()
    player_id = observation.get("player_id", 0)
    turn = observation.get("turn", 0)

    if turn <= 1 or player_id != _last_player_id:
        _recent_positions = []
        _last_player_id = player_id

    you = observation["you"]
    opp = observation["opponent"]

    my_pos = you["position"][0] * 9 + you["position"][1]
    opp_pos = opp["position"][0] * 9 + opp["position"][1]
    my_goal = you["goal_row"]
    opp_goal = opp["goal_row"]

    # Build board representation
    dn = [0] * NUM_CELLS
    rt = [0] * NUM_CELLS
    hw = [0] * NUM_WALL_SLOTS
    vw = [0] * NUM_WALL_SLOTS

    zob = ZOB_POS0[my_pos] ^ ZOB_POS1[opp_pos]

    for r, c in observation["walls"]["horizontal"]:
        _toggle_wall(0, r, c, 1, dn, rt, hw, vw)
        zob ^= ZOB_HW[r * 8 + c]
    for r, c in observation["walls"]["vertical"]:
        _toggle_wall(1, r, c, 1, dn, rt, hw, vw)
        zob ^= ZOB_VW[r * 8 + c]

    pos = [my_pos, opp_pos]
    goals = [my_goal, opp_goal]
    barr = [you["walls_remaining"], opp["walls_remaining"]]

    F0 = _compute_dist_field(my_goal, dn, rt)
    F1 = _compute_dist_field(opp_goal, dn, rt)

    legal_pawn_moves = _get_neighbors(my_pos, opp_pos, dn, rt)

    # 1. Direct Goal Conversion
    for cell in legal_pawn_moves:
        if cell // 9 == my_goal:
            _recent_positions.append(my_pos)
            return {"type": "move", "to": [cell // 9, cell % 9]}

    # Oscillation penalty history
    visited_history = []
    for prev in reversed(_recent_positions[-4:]):
        if prev != my_pos and prev not in visited_history:
            visited_history.append(prev)

    # Build Root Candidate Actions
    root_moves: List[Dict[str, Any]] = []

    # Pawn moves
    for cell in legal_pawn_moves:
        bonus = 0.0
        if cell in visited_history:
            idx = visited_history.index(cell)
            bonus = -PARAM_KR * (4 - idx) / 4.0
        is_fwd = F0[cell] < F0[my_pos]
        if is_fwd:
            bonus += PARAM_VD

        root_moves.append({
            "type": "move",
            "dest": cell,
            "wall_idx": -1,
            "f0": F0,
            "f1": F1,
            "bonus": bonus,
            "s": 0.0,
            "ok": -float("inf"),
            "genau": is_fwd and (PARAM_NM > 0),
            "is_forward": is_fwd,
        })

    # Wall moves
    if barr[0] > 0:
        scored_walls = _get_scored_wall_moves(
            0, F0, F1, pos, goals, dn, rt, hw, vw, tl=99, max_k=15
        )
        seen_indices = set()
        for w in scored_walls:
            seen_indices.add(w["idx"])
            root_moves.append({
                "type": "wall",
                "dest": -1,
                "wall_idx": w["idx"],
                "f0": w["f0"],
                "f1": w["f1"],
                "bonus": PARAM_WB,
                "s": 0.0,
                "ok": -float("inf"),
                "genau": False,
                "is_forward": False,
            })

        extras = _get_extra_trap_walls(0, F0, F1, pos, goals, dn, rt, hw, vw)
        for ex in extras:
            if ex["idx"] not in seen_indices:
                seen_indices.add(ex["idx"])
                root_moves.append({
                    "type": "wall",
                    "dest": -1,
                    "wall_idx": ex["idx"],
                    "f0": ex["f0"],
                    "f1": ex["f1"],
                    "bonus": PARAM_WB,
                    "s": 0.0,
                    "ok": -float("inf"),
                    "genau": False,
                    "is_forward": False,
                })

    if not root_moves:
        legal_pawn_moves.sort(key=lambda cell: F0[cell])
        best_c = legal_pawn_moves[0]
        return {"type": "move", "to": [best_c // 9, best_c % 9]}

    # Iterative Deepening with Strict Atomic Depth Commits and TT
    searcher = AlphaBetaSearcher(time_limit=0.65)
    searcher.start_time = start_time
    completed_depth = 0

    for depth in range(1, 14):
        elapsed = perf_counter() - start_time
        if elapsed > 0.35:
            break

        depth_best = -float("inf")
        depth_aborted = False

        for m in root_moves:
            # Null-window pruning as in botWurzel
            a = -float("inf") if (depth_best == -float("inf") or m["genau"]) else (depth_best - PARAM_TOL - m["bonus"] - 1.0)

            if m["type"] == "move":
                pos[0] = m["dest"]
                next_zob = zob ^ (ZOB_POS0[my_pos] ^ ZOB_POS0[m["dest"]]) ^ ZOB_TURN
                sc = -searcher.search(
                    1, next_zob, m["f0"], m["f1"], pos, goals, barr, dn, rt, hw, vw, depth - 1, -float("inf"), -a, 1
                )
                pos[0] = my_pos
            else:
                w_idx = m["wall_idx"]
                _toggle_wall_idx(w_idx, 1, dn, rt, hw, vw)
                barr[0] -= 1
                wall_zob = ZOB_HW[w_idx] if w_idx < 64 else ZOB_VW[w_idx - 64]
                next_zob = zob ^ wall_zob ^ ZOB_TURN
                sc = -searcher.search(
                    1, next_zob, m["f0"], m["f1"], pos, goals, barr, dn, rt, hw, vw, depth - 1, -float("inf"), -a, 1
                )
                barr[0] += 1
                _toggle_wall_idx(w_idx, -1, dn, rt, hw, vw)

            if searcher.aborted:
                depth_aborted = True
                break

            m["s"] = sc + m["bonus"]
            if m["s"] > depth_best:
                depth_best = m["s"]

        if depth_aborted:
            break

        # Atomic commit: update ok values only after full depth completion
        completed_depth = depth
        for m in root_moves:
            m["ok"] = m["s"]
        root_moves.sort(key=lambda item: item["ok"], reverse=True)

        if abs(root_moves[0]["ok"]) > (BOT_WIN / 2.0):
            break

    # If even depth 1 did not complete, fall back to shortest move
    if completed_depth == 0:
        legal_pawn_moves.sort(key=lambda cell: F0[cell])
        best_c = legal_pawn_moves[0]
        return {"type": "move", "to": [best_c // 9, best_c % 9]}

    # Candidates within tolerance of best
    best_score = root_moves[0]["ok"]
    candidates = [m for m in root_moves if m["ok"] >= best_score - PARAM_TOL]

    # Under equal scores, strictly avoid stepping without forward progress
    has_forward = any(m["type"] == "move" and m["is_forward"] for m in candidates)
    if has_forward:
        candidates = [m for m in candidates if m["type"] == "wall" or m["is_forward"]]

    chosen = candidates[0]

    # Purposeful action check (PARAM_NM):
    # Non-forward moves must be at least PARAM_NM better than the best forward move
    vorn = -float("inf")
    for m in root_moves:
        if m["type"] == "move" and m["is_forward"]:
            raw_score = m["ok"] - m["bonus"]
            if raw_score > vorn:
                vorn = raw_score

    if not chosen["is_forward"]:
        raw_chosen = chosen["ok"] - chosen["bonus"]
        if vorn > -float("inf") and raw_chosen < vorn + PARAM_NM:
            for m in root_moves:
                if m["type"] == "move" and m["is_forward"]:
                    chosen = m
                    break

    _recent_positions.append(my_pos)

    if chosen["type"] == "move":
        dest = chosen["dest"]
        return {"type": "move", "to": [dest // 9, dest % 9]}
    else:
        w_idx = chosen["wall_idx"]
        v = 1 if w_idx >= 64 else 0
        rc = w_idx - 64 if v == 1 else w_idx
        return {
            "type": "wall",
            "orientation": "V" if v == 1 else "H",
            "row": rc // 8,
            "col": rc % 8,
        }
