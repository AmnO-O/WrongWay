"""Monte Carlo Tree Search (MCTS) agent for Wrongway / Quoridor.

Reuses the exact same Bitboard engine, masks, dist(), pawn_moves(),
critical_walls(), extra_walls(), and 16-feature leaf evaluation from 24125015.py / quoridor_agent.py,
but replaces Negamax Alpha-Beta with UCT Monte Carlo Tree Search.
"""

from math import log, sqrt
from time import perf_counter

PARAMS = {"WB": 40.0, "KR": 200.0, "VD": 60.0, "NM": 50.0,
          "K": 6, "K1": 4, "KD": 3, "TL": 6, "XP": 2, "TS": 3, "TF": 2.2}

EVAL_W = [53.4, 100.0, 131.4, 59.2, 762.1, -182.9,
          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

N_FEATS = 16
TIME_HARD = 0.75
NODE_LIMIT = 0
BOT_WIN = 100000.0
MATE_T = BOT_WIN - 1000.0
INF = float("inf")
WC_MAX = 60000
EX_MAX = 20000

LAST_INFO = {}

ALL = (1 << 81) - 1
ROW = [((1 << 9) - 1) << (9 * r) for r in range(9)]
R0_7 = sum(ROW[:8])
R1_8 = sum(ROW[1:])
_COLM = [sum(1 << (9 * r + c) for r in range(9)) for c in range(9)]
C0_7 = sum(_COLM[:8])
C1_8 = sum(_COLM[1:])

WALL_D = [0] * 128
WALL_R = [0] * 128
CONF = [0] * 128
for _r in range(8):
    for _c in range(8):
        _i = _r * 8 + _c
        WALL_D[_i] = 3 << (_r * 9 + _c)
        WALL_R[64 + _i] = (1 << (_r * 9 + _c)) | (1 << ((_r + 1) * 9 + _c))
        _m = (1 << _i) | (1 << (64 + _i))
        if _c > 0:
            _m |= 1 << (_i - 1)
        if _c < 7:
            _m |= 1 << (_i + 1)
        CONF[_i] = _m
        _m = (1 << (64 + _i)) | (1 << _i)
        if _r > 0:
            _m |= 1 << (64 + _i - 8)
        if _r < 7:
            _m |= 1 << (64 + _i + 8)
        CONF[64 + _i] = _m

_seed = 0x9E3779B97F4A7C15


def _rand64():
    global _seed
    _seed = (_seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    return _seed ^ (_seed >> 29)


ZP = [[_rand64() for _ in range(81)] for _ in range(2)]
ZW = [_rand64() for _ in range(128)]
ZB = [[_rand64() for _ in range(11)] for _ in range(2)]
ZT = _rand64()


def make_masks(bD, bR):
    return (R0_7 & ~bD, R1_8 & ~((bD << 9) & ALL), C0_7 & ~bR, C1_8 & ~((bR << 1) & ALL))


def dist(pos, goal_row, m):
    mD, mU, mR, mL = m
    goal = ROW[goal_row]
    frontier = 1 << pos
    if frontier & goal:
        return 0
    visited = frontier
    d = 0
    while frontier:
        d += 1
        nbrs = (((frontier & mD) << 9) |
                ((frontier & mU) >> 9) |
                ((frontier & mR) << 1) |
                ((frontier & mL) >> 1)) & ~visited
        if nbrs & goal:
            return d
        visited |= nbrs
        frontier = nbrs
    return 999


def shortest_path_step(pos, goal_row, m):
    cur_d = dist(pos, goal_row, m)
    if cur_d >= 999:
        return None
    mD, mU, mR, mL = m
    p = 1 << pos
    best_cand = None
    best_d = cur_d
    cands = []
    if p & mD:
        cands.append(pos + 9)
    if p & mU:
        cands.append(pos - 9)
    if p & mR:
        cands.append(pos + 1)
    if p & mL:
        cands.append(pos - 1)
    for nxt in cands:
        d = dist(nxt, goal_row, m)
        if d < best_d:
            best_d = d
            best_cand = nxt
    return best_cand


def pawn_moves(pos, opp, m):
    mD, mU, mR, mL = m
    out = []
    p = 1 << pos
    opp_b = 1 << opp
    steps = [
        (9, p & mD, (mD, mU, mR, mL)),
        (-9, p & mU, (mD, mU, mR, mL)),
        (1, p & mR, (mD, mU, mR, mL)),
        (-1, p & mL, (mD, mU, mR, mL)),
    ]
    for delta, allowed, (omD, omU, omR, omL) in steps:
        if not allowed:
            continue
        nxt = pos + delta
        if nxt != opp:
            out.append(nxt)
            continue
        op_allowed = (
            (delta == 9 and (opp_b & omD)) or
            (delta == -9 and (opp_b & omU)) or
            (delta == 1 and (opp_b & omR)) or
            (delta == -1 and (opp_b & omL))
        )
        if op_allowed:
            out.append(opp + delta)
            continue
        if delta in (9, -9):
            if opp_b & omR:
                out.append(opp + 1)
            if opp_b & omL:
                out.append(opp - 1)
        else:
            if opp_b & omD:
                out.append(opp + 9)
            if opp_b & omU:
                out.append(opp - 9)
    return out


def critical_walls(pos, goal_row, m, max_walls=12):
    cur_d = dist(pos, goal_row, m)
    if cur_d >= 999:
        return []
    mD, mU, mR, mL = m
    goal = ROW[goal_row]
    cand = set()
    frontier = 1 << pos
    visited = frontier
    for _ in range(cur_d):
        nbrs = (((frontier & mD) << 9) |
                ((frontier & mU) >> 9) |
                ((frontier & mR) << 1) |
                ((frontier & mL) >> 1)) & ~visited
        f = frontier
        while f:
            lsb = f & -f
            u = (lsb.bit_length() - 1)
            f ^= lsb
            u_b = 1 << u
            r, c = divmod(u, 9)
            if (u_b & mD) and ((1 << (u + 9)) & nbrs):
                if c < 8 and r < 8:
                    cand.add(r * 8 + c)
                if c > 0 and r < 8:
                    cand.add(r * 8 + c - 1)
            if (u_b & mR) and ((1 << (u + 1)) & nbrs):
                if r < 8 and c < 8:
                    cand.add(64 + r * 8 + c)
                if r > 0 and c < 8:
                    cand.add(64 + (r - 1) * 8 + c)
            if len(cand) >= max_walls * 2:
                break
        if nbrs & goal:
            break
        visited |= nbrs
        frontier = nbrs
    return list(cand)[:max_walls]


def conflicting_slots(slot):
    out = [slot]
    if slot < 64:
        r, c = divmod(slot, 8)
        out.append(64 + slot)
        if c > 0:
            out.append(slot - 1)
        if c < 7:
            out.append(slot + 1)
    else:
        s = slot - 64
        r, c = divmod(s, 8)
        out.append(s)
        if r > 0:
            out.append(slot - 8)
        if r < 7:
            out.append(slot + 8)
    return out


def extract_features(dS, dO, bS, bO, me, op):
    rS, cS = divmod(me, 9)
    rO, cO = divmod(op, 9)
    lead = dO - dS
    f = [0.0] * N_FEATS
    f[0] = float(lead)
    f[1] = 1.0 if lead > 0 else (0.0 if lead == 0 else -1.0)
    f[2] = float(bS - bO)
    f[3] = float(dS)
    f[4] = 1.0 if dS <= 1 else 0.0
    f[5] = 1.0 if dO <= 1 else 0.0
    f[6] = float(lead * (bS + bO))
    f[7] = float(bS) if dS < dO else 0.0
    f[8] = float(bO) if dO < dS else 0.0
    f[9] = float(abs(cS - 4))
    f[10] = float(abs(cO - 4))
    f[11] = float(abs(cS - cO) + abs(rS - rO))
    f[12] = 1.0 if (dS <= 2 and bO == 0) else 0.0
    f[13] = 1.0 if (dO <= 2 and bS == 0) else 0.0
    f[14] = float(dS * bS)
    f[15] = float(dO * bO)
    return f


def evaluate(dS, dO, bS, bO, me, op):
    if dS == 0:
        return BOT_WIN
    if dO == 0:
        return -BOT_WIN
    feats = extract_features(dS, dO, bS, bO, me, op)
    val = sum(w * f for w, f in zip(EVAL_W, feats))
    return max(-MATE_T, min(MATE_T, val))


def eval_to_prob(score):
    """Sigmoid mapping from eval score (-1000..+1000) to win probability (0.0 .. 1.0)."""
    if score >= MATE_T:
        return 1.0
    if score <= -MATE_T:
        return 0.0
    # Scaling factor roughly calibrated for typical score ranges (around 400 is ~90% win)
    x = score / 400.0
    if x > 20:
        return 1.0
    if x < -20:
        return 0.0
    return 1.0 / (1.0 + (2.718281828459045 ** (-x)))


class MCTSNode:
    __slots__ = ("parent", "move", "s", "n", "w", "children", "untried_moves")

    def __init__(self, parent, move, s, moves):
        self.parent = parent
        self.move = move
        self.s = s           # Player whose turn just moved (0 or 1)
        self.n = 0           # Visit count
        self.w = 0.0         # Total value accrued from perspective of player `s`
        self.children = []
        self.untried_moves = moves


class QuoridorMCTS:
    def __init__(self):
        self.tt = {}
        self.wcache = {}
        self.xcache = {}
        self.p = dict(PARAMS)
        self.pos = [0, 0]
        self.goals = [0, 0]
        self.barr = [10, 10]
        self.bD = 0
        self.bR = 0
        self.W = 0
        self.zob = 0
        self.deadline = 0.0
        self.iterations = 0

    def toggle(self, slot):
        self.W ^= 1 << slot
        self.bD ^= WALL_D[slot]
        self.bR ^= WALL_R[slot]
        self.zob ^= ZW[slot]

    def masks(self):
        bD = self.bD
        bR = self.bR
        return (R0_7 & ~bD, R1_8 & ~((bD << 9) & ALL), C0_7 & ~bR, C1_8 & ~((bR << 1) & ALL))

    def scored_walls(self, s, m, dS, dO, top_lead, max_n):
        o = 1 - s
        me = self.pos[s]
        op = self.pos[o]
        gS = self.goals[s]
        gO = self.goals[o]
        W = self.W
        ts = self.p["TS"]
        cands = critical_walls(op, gO, m, ts)
        for w in critical_walls(me, gS, m, ts):
            if w not in cands:
                cands.append(w)
        scored = []
        for slot in cands:
            if W & CONF[slot]:
                continue
            self.toggle(slot)
            nm = self.masks()
            nO = dist(op, gO, nm)
            if nO >= 999:
                self.toggle(slot)
                continue
            nS = dist(me, gS, nm)
            self.toggle(slot)
            if nS >= 999:
                continue
            sc = (nO - dO) * 100 - (nS - dS) * 90
            scored.append((sc, slot, nO, nS))
        scored.sort(reverse=True)
        return scored[:max_n]

    def get_legal_actions(self, s):
        """Returns list of actions formatted as (is_wall, target, new_d_s, new_d_o)."""
        o = 1 - s
        me = self.pos[s]
        op = self.pos[o]
        gS = self.goals[s]
        gO = self.goals[o]
        m = self.masks()
        dS = dist(me, gS, m)
        dO = dist(op, gO, m)

        actions = []
        # 1. Pawn moves
        for dest in pawn_moves(me, op, m):
            nd = dist(dest, gS, m)
            actions.append((0, dest, nd, dO))

        # 2. Wall placements
        if self.barr[s] > 0:
            sw = self.scored_walls(s, m, dS, dO, self.p["TL"], self.p["K"])
            for _, slot, nO, nS in sw:
                actions.append((1, slot, nS, nO))

        return actions

    def decide(self, obs, t0):
        global LAST_INFO
        self.p = dict(PARAMS)
        you = obs["you"]
        opp = obs["opponent"]
        me = you["position"][0] * 9 + you["position"][1]
        op = opp["position"][0] * 9 + opp["position"][1]
        self.pos = [me, op]
        self.goals = [you["goal_row"], opp["goal_row"]]
        self.barr = [you["walls_remaining"], opp["walls_remaining"]]
        self.bD = self.bR = self.W = self.zob = 0
        for r, c in obs["walls"]["horizontal"]:
            self.toggle(r * 8 + c)
        for r, c in obs["walls"]["vertical"]:
            self.toggle(64 + r * 8 + c)
        self.zob ^= ZP[0][me] ^ ZP[1][op]

        self.deadline = t0 + TIME_HARD
        self.iterations = 0

        m = self.masks()
        gM = self.goals[0]
        dMe = dist(me, gM, m)
        dOp = dist(op, self.goals[1], m)

        # Immediate winning move
        if dMe <= 2:
            for d in pawn_moves(me, op, m):
                if d // 9 == gM:
                    r, c = divmod(d, 9)
                    return {"type": "move_pawn", "to": [r, c]}

        # MCTS Root initialization
        root_actions = self.get_legal_actions(0)
        root = MCTSNode(None, None, 1, root_actions)

        # UCT Exploration constant
        c_puct = 1.414

        while perf_counter() < self.deadline:
            self.iterations += 1
            node = root
            # Track state changes along the path so we can roll back cleanly
            path = []

            # 1. Selection
            while not node.untried_moves and node.children:
                # UCT selection: pick child maximizing Q + c * sqrt(ln(N) / n)
                log_N = log(node.n)
                best_uct = -1e9
                best_child = None
                for child in node.children:
                    # w is from child.s perspective. Since turns alternate, child.s moved to get here.
                    # Q from current node's perspective = 1.0 - (child.w / child.n)
                    q = 1.0 - (child.w / child.n)
                    uct = q + c_puct * sqrt(log_N / child.n)
                    if uct > best_uct:
                        best_uct = uct
                        best_child = child

                node = best_child
                # Apply move
                is_wall, target = node.move
                cur_player = 1 - node.s  # Who played this move to reach this child
                if is_wall:
                    self.toggle(target)
                    self.barr[cur_player] -= 1
                    path.append((cur_player, True, target))
                else:
                    old_pos = self.pos[cur_player]
                    self.pos[cur_player] = target
                    path.append((cur_player, False, old_pos))

            # 2. Expansion
            s_next = 1 - node.s  # Player whose turn it is to move from node
            if node.untried_moves:
                action = node.untried_moves.pop()
                is_wall, target, ndS, ndO = action
                if is_wall:
                    self.toggle(target)
                    self.barr[s_next] -= 1
                    path.append((s_next, True, target))
                else:
                    old_pos = self.pos[s_next]
                    self.pos[s_next] = target
                    path.append((s_next, False, old_pos))

                # Check if this child has legal moves
                child_actions = self.get_legal_actions(1 - s_next)
                child = MCTSNode(node, (is_wall, target), s_next, child_actions)
                node.children.append(child)
                node = child

            # 3. Simulation / Evaluation at leaf
            # Instead of slow full random rollout to terminal, evaluate with 16-feature leaf model
            cur_m = self.masks()
            dS = dist(self.pos[0], self.goals[0], cur_m)
            dO = dist(self.pos[1], self.goals[1], cur_m)
            score_p0 = evaluate(dS, dO, self.barr[0], self.barr[1], self.pos[0], self.pos[1])
            prob_p0 = eval_to_prob(score_p0)

            # 4. Rollback board state
            for player, is_w, val in reversed(path):
                if is_w:
                    self.toggle(val)
                    self.barr[player] += 1
                else:
                    self.pos[player] = val

            # 5. Backpropagation
            curr = node
            while curr is not None:
                curr.n += 1
                # curr.w is from curr.s perspective
                # If curr.s == 0 (P0 moved to reach this node), value is prob_p0
                # If curr.s == 1 (P1 moved to reach this node), value is 1 - prob_p0
                curr.w += prob_p0 if curr.s == 0 else (1.0 - prob_p0)
                curr = curr.parent

        if not root.children:
            # Fallback to shortest path step
            step = shortest_path_step(me, gM, m)
            if step is not None:
                r, c = divmod(step, 9)
                return {"type": "move_pawn", "to": [r, c]}
            return {"type": "move_pawn", "to": [me // 9, me % 9]}

        # Pick most visited child at root (standard MCTS decision rule)
        best_child = max(root.children, key=lambda c: c.n)
        is_wall, target = best_child.move

        LAST_INFO = {
            "mcts_iterations": self.iterations,
            "root_visits": root.n,
            "best_visits": best_child.n,
            "win_rate": round(best_child.w / max(1, best_child.n), 3),
        }

        if is_wall:
            if target < 64:
                r, c = divmod(target, 8)
                return {"type": "place_wall", "orientation": "horizontal", "top_left": [r, c]}
            else:
                r, c = divmod(target - 64, 8)
                return {"type": "place_wall", "orientation": "vertical", "top_left": [r, c]}
        else:
            r, c = divmod(target, 9)
            return {"type": "move_pawn", "to": [r, c]}


_agent = None


def choose_action(observation):
    global _agent
    t0 = perf_counter()
    if _agent is None:
        _agent = QuoridorMCTS()
    try:
        return _agent.decide(observation, t0)
    except Exception:
        # Emergency fail-safe
        you = observation["you"]
        me = you["position"][0] * 9 + you["position"][1]
        step = shortest_path_step(me, you["goal_row"], (R0_7, R1_8, C0_7, C1_8))
        if step is not None:
            return {"type": "move_pawn", "to": [step // 9, step % 9]}
        return {"type": "move_pawn", "to": you["position"]}
