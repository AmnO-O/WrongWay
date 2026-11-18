# WrongWay 24125015 Final Competition — exact endgame and safe search — one-file standalone Arena agent.
# Source-derived strategy: https://playblocade.com/blog/quoridor-strategy
#                          https://quoridors.com/blog/quoridor-strategy
# Implementation and tuning are original, not taken from those websites.
# Avoid hard-coded edge opening; preserve trained alpha-beta as the backbone.

# Competition fork of counter agent (2026-11-18).
# Based on the supplied alpha-beta engine, retaining its trained evaluator and
# tactical candidate generation. Changes vs original:
#   1) Correctly recognize an already reached goal at all interior search nodes.
#   2) Use 0.87s of the arena's 1.00s action budget (original: 0.75s).
#   3) Set iterative-deepening continuation TF=0.35 (original: 0.591).
# 4) Exact pawn-only endgame with legal pass, plus bounded loop tie-break.
# Standalone, standard-library-only; entry point: choose_action(observation).

"""Wrongway / Quoridor agent - single file, Python standard library only.

Submission entry point:  choose_action(observation) -> action dict   (see TEMPLATE.py)

Design
  * Board = two 81-bit ints (blocked down-edges / blocked right-edges) -> bitboard BFS distances.
  * Negamax alpha-beta with iterative deepening, persistent transposition table
    (key includes walls-left and side to move), cached wall-candidate lists,
    critical-path wall interdiction, 2-wall trap defence at shallow plies.
  * Leaf evaluation = linear model over 16 O(1) features (EVAL_W), fitted offline (fit_eval.py).
  * Root = port of the proven 'botWurzel' logic (forward-drive bonus, oscillation penalty,
    null-window root pruning, atomic depth commit).
  * v2/v3 changes vs the first kit: wider wall-candidate sets (K=8/K1=5/KD=4), a partly searched
    iteration is accepted once all forward pawn moves were searched (PA=1) and the next iteration
    is started whenever ~TF x the last iteration still fits, optional leaf threat extension (XT, off).
  * Everything is wrapped in try/except: on any internal error it falls back to a
    shortest-path step, so it can never crash the arena.

Training hooks (not used by the arena): set_params, set_eval, features_from_obs, LAST_INFO.
The two blocks between the BEGIN/END markers are rewritten by pack_submission.py.
"""

from time import perf_counter
from collections import deque

# <<PARAMS_BEGIN>>
PARAMS = {"WB": 34.48, "KR": 210.717, "VD": 54.255, "NM": 17.085, "K": 8, "K1": 5, "KD": 4, "TL": 6, "XP": 2, "TS": 3, "TF": 0.591, "XT": 0, "PA": 1, "WL": 1.281, "AW": 0.579, "PW": 0.12, "WT": 0.197}
# <<PARAMS_END>>
PARAMS.update({'TF': 0.35, 'PA': 1})
# <<EVAL_BEGIN>>
EVAL_W = [-27.528, 94.729, 85.834, 47.713, 280.907, 73.887, -49.586, -6.522, -6.893, 76.755, -11.768, 35.182, -4.986, 4.237, -44.217, 71.311]
# <<EVAL_END>>

_DEFAULTS = {"WB": 40.0, "KR": 200.0, "VD": 60.0, "NM": 50.0, "K": 8, "K1": 5, "KD": 4, "TL": 6,
             "XP": 2, "TS": 3, "TF": 0.5, "XT": 0, "PA": 1, "WL": 1.3, "AW": 0.5, "PW": 0.1, "WT": 0.0, "CD": 1, "CG": 2, "CN": 3}     # used for any key missing in PARAMS

N_FEATS = 16
TIME_HARD = 0.87      # seconds from entry of choose_action; the arena limit is 1.0 s
NODE_LIMIT = 0        # >0: deterministic node budget (tuning only)
BOT_WIN = 100000.0
MATE_T = BOT_WIN - 1000.0
INF = float("inf")
TT_MAX = 250000
WC_MAX = 60000
EX_MAX = 20000

LAST_INFO = {}
# Optional ablation switches; all enhancements are bounded, root-local where possible.
STRATEGY = {
    "EXACT_RACE": True, "ECONOMY": False, "WALL_TIMING": False,
    "FENCE": False, "PROPHYLAXIS": False, "ANTI_LOOP": False,
    "ENDGAME": False, "JUMP_TEMPO": False, "LOOP_TIEBREAK": True,
}
RACE_CACHE = {}


# ----------------------------------------------------------------------------
# Bitboard primitives.  Cell u = r*9 + c  ->  bit u.
#   blkD bit u : edge u <-> u+9 blocked      blkR bit u : edge u <-> u+1 blocked
# Wall slots: 0..63 = horizontal (r*8+c), 64..127 = vertical (64 + r*8+c)
# ----------------------------------------------------------------------------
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
    """Cells from which a step Down / Up / Right / Left is allowed."""
    return (R0_7 & ~bD, R1_8 & ~((bD << 9) & ALL), C0_7 & ~bR, C1_8 & ~((bR << 1) & ALL))


def dist(pos, goal_row, m):
    """Steps from `pos` to goal row (pawns ignored). 999 if unreachable."""
    mD, mU, mR, mL = m
    goal = ROW[goal_row]
    f = seen = 1 << pos
    d = 0
    while True:
        if f & goal:
            return d
        n = (((f & mD) << 9) | ((f & mU) >> 9) | ((f & mR) << 1) | ((f & mL) >> 1)) & ~seen
        if not n:
            return 999
        seen |= n
        f = n
        d += 1


def pawn_moves(u, op, m):
    """Legal pawn destinations incl. straight jumps and diagonal hops."""
    mD, mU, mR, mL = m
    out = []
    if (mU >> u) & 1:
        x = u - 9
        if x != op:
            out.append(x)
        elif (mU >> op) & 1:
            out.append(op - 9)
        else:
            if (mL >> op) & 1:
                out.append(op - 1)
            if (mR >> op) & 1:
                out.append(op + 1)
    if (mD >> u) & 1:
        x = u + 9
        if x != op:
            out.append(x)
        elif (mD >> op) & 1:
            out.append(op + 9)
        else:
            if (mL >> op) & 1:
                out.append(op - 1)
            if (mR >> op) & 1:
                out.append(op + 1)
    if (mL >> u) & 1:
        x = u - 1
        if x != op:
            out.append(x)
        elif (mL >> op) & 1:
            out.append(op - 1)
        else:
            if (mU >> op) & 1:
                out.append(op - 9)
            if (mD >> op) & 1:
                out.append(op + 9)
    if (mR >> u) & 1:
        x = u + 1
        if x != op:
            out.append(x)
        elif (mR >> op) & 1:
            out.append(op + 1)
        else:
            if (mU >> op) & 1:
                out.append(op - 9)
            if (mD >> op) & 1:
                out.append(op + 9)
    return out


# -----------------------------------------------------------------------------
# Pawn-only endgame: exact finite-game Win/Loss/Draw retrograde analysis.
# Once opponent has 0 walls, winning with pawn moves alone is a CERTIFICATE:
# choose that action rather than wasting a wall or oscillating. This respects
# straight/diagonal jumps and both players' optimal pawn-only replies.
# -----------------------------------------------------------------------------
def _pawn_only_table(W, m, goal0, goal1):
    key = (W, goal0, goal1)
    saved = RACE_CACHE.get(key)
    if saved is not None:
        return saved
    N = 81 * 81 * 2
    status = bytearray(N)  # 0 unknown/draw; 1 win for side-to-move; 2 loss
    degree = bytearray(N)
    ply = [0] * N
    max_ply = [0] * N
    preds = [[] for _ in range(N)]
    q = deque()
    for a in range(81):
        for b in range(81):
            if a == b:
                continue
            base = (a * 81 + b) * 2
            for s in (0, 1):
                idx = base + s
                current = a if s == 0 else b
                other = b if s == 0 else a
                target = goal0 if s == 0 else goal1
                other_target = goal1 if s == 0 else goal0
                if current // 9 == target:
                    status[idx] = 1
                    q.append(idx)
                    continue
                if other // 9 == other_target:
                    status[idx] = 2
                    q.append(idx)
                    continue
                options = pawn_moves(current, other, m)
                degree[idx] = len(options) + 1
                # Arena allows a legal pass. It changes who must move next,
                # affecting jump parity; include it in the exact game model.
                preds[base + (1 - s)].append(idx)
                for dest in options:
                    child = ((dest * 81 + b) if s == 0 else (a * 81 + dest)) * 2 + (1 - s)
                    preds[child].append(idx)
    while q:
        child = q.popleft()
        state = status[child]
        nd = ply[child] + 1
        for parent in preds[child]:
            if status[parent]:
                continue
            if state == 2:
                status[parent] = 1
                ply[parent] = nd
                q.append(parent)
            else:
                degree[parent] -= 1
                if nd > max_ply[parent]:
                    max_ply[parent] = nd
                if degree[parent] == 0:
                    status[parent] = 2
                    ply[parent] = max_ply[parent]
                    q.append(parent)
    if len(RACE_CACHE) >= 3:
        RACE_CACHE.clear()
    RACE_CACHE[key] = (status, ply)
    return status, ply


def _winning_race_move(engine, legal_cells, max_plies):
    # Side 0 = this bot's perspective throughout each search/root call.
    me, op = engine.pos
    if not legal_cells:
        return None
    status, ply = _pawn_only_table(engine.W, engine.masks(), *engine.goals)
    curr = (me * 81 + op) * 2
    if status[curr] != 1 or ply[curr] > max_plies:
        return None
    winning = []
    for dest in legal_cells:
        child = (dest * 81 + op) * 2 + 1
        if status[child] == 2:
            winning.append((ply[child], dist(dest, engine.goals[0], engine.masks()), dest))
    if winning:
        return min(winning)[2]
    return None

def critical_walls(pos, goal_row, m, tl):
    """Wall slots that cut an edge of pos's shortest-path DAG, within `tl` steps of pos."""
    mD, mU, mR, mL = m
    goal = ROW[goal_row]
    fl = [1 << pos]
    seen = f = fl[0]
    while not (f & goal):
        n = (((f & mD) << 9) | ((f & mU) >> 9) | ((f & mR) << 1) | ((f & mL) >> 1)) & ~seen
        if not n:
            return []
        seen |= n
        f = n
        fl.append(n)
    D = len(fl) - 1
    bl = [goal]
    seen = f = goal
    for _ in range(D):
        n = (((f & mD) << 9) | ((f & mU) >> 9) | ((f & mR) << 1) | ((f & mL) >> 1)) & ~seen
        seen |= n
        f = n
        bl.append(n)
    dm = rm = 0
    for k in range(min(tl, D)):
        a = fl[k] & bl[D - k]
        b = fl[k + 1] & bl[D - k - 1]
        dm |= (a & mD & (b >> 9)) | (((a & mU & (b << 9))) >> 9)
        rm |= (a & mR & (b >> 1)) | (((a & mL & (b << 1))) >> 1)
    out = []
    seen_w = set()
    while dm:
        low = dm & -dm
        dm ^= low
        u = low.bit_length() - 1
        r, c = divmod(u, 9)
        for wc in (c, c - 1):
            if 0 <= wc <= 7 and r <= 7:
                w = r * 8 + wc
                if w not in seen_w:
                    seen_w.add(w)
                    out.append(w)
    while rm:
        low = rm & -rm
        rm ^= low
        u = low.bit_length() - 1
        r, c = divmod(u, 9)
        for wr in (r, r - 1):
            if 0 <= wr <= 7 and c <= 7:
                w = 64 + wr * 8 + c
                if w not in seen_w:
                    seen_w.add(w)
                    out.append(w)
    return out


def conflicting_slots(idx):
    out = []
    if idx < 64:
        c = idx % 8
        if c > 0:
            out.append(idx - 1)
        if c < 7:
            out.append(idx + 1)
        out.append(64 + idx)
    else:
        j = idx - 64
        r = j // 8
        if r > 0:
            out.append(idx - 8)
        if r < 7:
            out.append(idx + 8)
        out.append(j)
    return out


# ----------------------------------------------------------------------------
# Evaluation: score from the point of view of the side to move.
# Features 0-5 reproduce the original six-term evaluation exactly.
# ----------------------------------------------------------------------------
def features(dMe, dOp, wMe, wOp, me, op):
    diff = dOp - dMe
    wd = wMe - wOp
    race = 0.0
    if wMe == 0 and wOp == 0:
        race = 1.0 if dMe <= dOp else -1.0
    exh = (1.0 if wOp == 0 else 0.0) - (1.0 if wMe == 0 else 0.0)
    mc = me % 9
    oc = op % 9
    return [
        1.0,
        float(diff),
        float(wd),
        float(min(wMe, dOp) - min(wOp, dMe)),
        race,
        exh,
        diff * (wMe + wOp) / 20.0,
        float(diff) if wMe == 0 else 0.0,
        float(diff) if wOp == 0 else 0.0,
        (dMe + dOp) / 32.0,
        wd * min(dMe, dOp) / 8.0,
        1.0 if (mc == 0 or mc == 8) else 0.0,
        1.0 if (oc == 0 or oc == 8) else 0.0,
        1.0 if abs(me // 9 - op // 9) + abs(mc - oc) == 1 else 0.0,
        1.0 if dMe <= 3 else 0.0,
        1.0 if dOp <= 3 else 0.0,
    ]


def evaluate(dMe, dOp, wMe, wOp, me, op):
    """Same as dot(EVAL_W, features(...)) but without building the list (hot path)."""
    W = EVAL_W
    diff = dOp - dMe
    wd = wMe - wOp
    s = W[0] + W[1] * diff + W[2] * wd
    s += W[3] * (min(wMe, dOp) - min(wOp, dMe))
    if wMe == 0:
        s += W[7] * diff
        if wOp == 0:
            s += W[4] * (1.0 if dMe <= dOp else -1.0)
        else:
            s -= W[5]
    elif wOp == 0:
        s += W[5]
    if wOp == 0:
        s += W[8] * diff
    s += W[6] * diff * (wMe + wOp) / 20.0
    s += W[9] * (dMe + dOp) / 32.0
    s += W[10] * wd * min(dMe, dOp) / 8.0
    mc = me % 9
    oc = op % 9
    if mc == 0 or mc == 8:
        s += W[11]
    if oc == 0 or oc == 8:
        s += W[12]
    if abs(me // 9 - op // 9) + abs(mc - oc) == 1:
        s += W[13]
    if dMe <= 3:
        s += W[14]
    if dOp <= 3:
        s += W[15]
    return s


# ----------------------------------------------------------------------------
# Search engine
# ----------------------------------------------------------------------------
_ADJ = []
_WR = []
_WC = []
for _i in range(128):
    _j = _i % 64
    _WR.append(_j // 8 + 0.5)
    _WC.append(_j % 8 + 0.5)
    _a = []
    if _i < 64:
        _c = _i % 8
        for _d in (-2, -1, 1, 2):
            if 0 <= _c + _d <= 7:
                _a.append(_i + _d)
    else:
        _r = (_i - 64) // 8
        for _d in (-2, -1, 1, 2):
            if 0 <= _r + _d <= 7:
                _a.append(_i + 8 * _d)
    _a.append((_i + 64) % 128)
    _ADJ.append(_a)


class Engine:
    def __init__(self):
        self.tt = {}
        self.wcache = {}
        self.xcache = {}
        self.killer = [-1] * 64
        self.pos = [0, 0]
        self.barr = [10, 10]
        self.goals = [0, 8]
        self.bD = self.bR = self.W = 0
        self.zob = 0
        self.nodes = 0
        self.aborted = False
        self.deadline = 0.0
        self.node_limit = 0
        self.ext_ply = 0
        self.p = dict(_DEFAULTS, **PARAMS)

    def clear(self):
        self.tt.clear()
        self.wcache.clear()
        self.xcache.clear()

    # --- board helpers ---------------------------------------------------
    def toggle(self, idx):
        self.bD ^= WALL_D[idx]
        self.bR ^= WALL_R[idx]
        self.W ^= 1 << idx
        self.zob ^= ZW[idx]

    def masks(self):
        bD = self.bD
        bR = self.bR
        return (R0_7 & ~bD, R1_8 & ~((bD << 9) & ALL), C0_7 & ~bR, C1_8 & ~((bR << 1) & ALL))

    # --- wall candidates ---------------------------------------------------
    def scored_walls(self, s, m, dS, dO, tl, kmax):
        """Critical-path walls for the opponent of s, sorted by net distance gain."""
        o = 1 - s
        op = self.pos[o]
        me = self.pos[s]
        gO = self.goals[o]
        gS = self.goals[s]
        W = self.W
        bD = self.bD
        bR = self.bR
        out = []
        p = self.p
        AW = p["AW"]
        PW = p["PW"]
        WT = p["WT"]
        orow, ocol = divmod(op, 9)
        for idx in critical_walls(op, gO, m, tl):
            if W & CONF[idx]:
                continue
            nm = make_masks(bD ^ WALL_D[idx], bR ^ WALL_R[idx])
            nO = dist(op, gO, nm)
            if nO >= 999 or nO - dO < 1:
                continue
            nS = dist(me, gS, nm)
            if nS >= 999:
                continue
            sc = (nO - dO) - p["WL"] * (nS - dS)
            if AW or PW or WT:
                if AW:
                    adj = 0
                    for cf in _ADJ[idx]:
                        if W >> cf & 1:
                            adj += 1
                    sc += AW * adj
                if PW:
                    sc -= PW * (abs(_WR[idx] - orow) + abs(_WC[idx] - ocol))
                if WT:
                    sc += WT * (nO - dO) * (nO - dO)
            out.append((sc, idx, nO, nS))
        out.sort(reverse=True)
        return out[:kmax]

    def find_trap_pairs(self, a, ts, max_n):
        v = 1 - a
        pv = self.pos[v]
        gv = self.goals[v]
        dv = dist(pv, gv, self.masks())
        pairs = []
        for x in critical_walls(pv, gv, self.masks(), ts):
            if self.W & CONF[x]:
                continue
            self.toggle(x)
            ma = self.masks()
            da = dist(pv, gv, ma)
            if da < 999:
                for y in critical_walls(pv, gv, ma, ts):
                    if self.W & CONF[y]:
                        continue
                    self.toggle(y)
                    db = dist(pv, gv, self.masks())
                    if db < 999 and db - dv >= 3:
                        pairs.append((db - dv, da - dv, x, y))
                    self.toggle(y)
            self.toggle(x)
        pairs.sort(key=lambda t: t[0], reverse=True)
        return pairs[:max_n]

    def chain_defense(self, s, dS):
        """Opponent's likely next chain wall (touches a wall already on the board, hurts s by >= CG):
        offer s the walls that occupy or cross that slot, if they do not slow s down."""
        o = 1 - s
        me = self.pos[s]
        op = self.pos[o]
        gS = self.goals[s]
        gO = self.goals[o]
        W = self.W
        m0 = self.masks()
        threats = []
        for y in critical_walls(me, gS, m0, self.p["TL"]):
            if W & CONF[y]:
                continue
            near = False
            for cf in _ADJ[y]:
                if W >> cf & 1:
                    near = True
                    break
            if not near:
                continue
            nm = make_masks(self.bD ^ WALL_D[y], self.bR ^ WALL_R[y])
            d = dist(me, gS, nm)
            if 999 > d - dS >= self.p["CG"] and dist(op, gO, nm) < 999:
                threats.append((d - dS, y))
        threats.sort(reverse=True)
        out = []
        seen = set()
        for g, y in threats[:self.p["CN"]]:
            for slot in [y] + conflicting_slots(y):
                if slot in seen or W & CONF[slot]:
                    continue
                seen.add(slot)
                self.toggle(slot)
                m = self.masks()
                nO = dist(op, gO, m)
                nS = dist(me, gS, m)
                self.toggle(slot)
                if nO >= 999 or nS >= 999 or nS > dS:
                    continue
                out.append((slot, nO, nS))
        return out

    def extra_walls(self, s, dS):
        """Prophylactic walls that break the opponent's 2-wall traps against s."""
        o = 1 - s
        me = self.pos[s]
        op = self.pos[o]
        gS = self.goals[s]
        gO = self.goals[o]
        defense = {}
        for g, g1, a, b in self.find_trap_pairs(o, self.p["TS"], 4):
            for cf in conflicting_slots(a):
                if cf not in defense or defense[cf] < g:
                    defense[cf] = g
            for cf in conflicting_slots(b):
                gb = g - g1
                if cf not in defense or defense[cf] < gb:
                    defense[cf] = gb
        out = []
        for slot, _ in sorted(defense.items(), key=lambda kv: kv[1], reverse=True)[:4]:
            if self.W & CONF[slot]:
                continue
            self.toggle(slot)
            m = self.masks()
            nO = dist(op, gO, m)
            nS = dist(me, gS, m)
            self.toggle(slot)
            if nO >= 999 or nS >= 999 or nS > dS:
                continue
            out.append((slot, nO, nS))
        return out


    # --- root-only strategic wall analysis ---------------------------------
    def _strategic_defense(self, m, dMe, dOp, allowed, budget_end):
        """Occupy slots of opponent's highest-damage walls before they attack.
        Uses exact one-wall BFS threat measurement and collision geometry.
        No assumed opponent pass: these are *candidates*, not proven plans.
        """
        if self.barr[0] == 0 or self.barr[1] == 0 or dMe <= 2:
            return []
        me, op = self.pos
        gm, go = self.goals
        threats = []
        for w in critical_walls(me, gm, m, 99):
            if perf_counter() >= budget_end:
                break
            if self.W & CONF[w]:
                continue
            nm = make_masks(self.bD ^ WALL_D[w], self.bR ^ WALL_R[w])
            da = dist(me, gm, nm)
            if da >= 999:
                continue
            db = dist(op, go, nm)
            if db >= 999:
                continue
            harm = (da - dMe) - 0.70 * (db - dOp)
            if harm >= 2:
                threats.append((harm, w))
        threats.sort(reverse=True)
        proposed = {}
        for harm, threat in threats[:4]:
            for w in [threat] + conflicting_slots(threat):
                if perf_counter() >= budget_end:
                    break
                if (self.W & CONF[w]) or (allowed is not None and w not in allowed):
                    continue
                nm = make_masks(self.bD ^ WALL_D[w], self.bR ^ WALL_R[w])
                da = dist(me, gm, nm)
                db = dist(op, go, nm)
                if da > dMe or da >= 999 or db >= 999:
                    continue
                score = harm + 0.3 * (db-dOp)
                if w not in proposed or proposed[w][0] < score:
                    proposed[w] = (score, w, db, da)
        return sorted(proposed.values(), reverse=True)[:3]

    def _root_wall_score(self, idx, nO, nS, dMe, dOp, m, wall_kind):
        """Small root bonuses instead of forcing strategical wall play."""
        b = self.p['WB']
        gain = nO - dOp
        harm = nS - dMe
        if STRATEGY['ECONOMY']:
            # Spending a turn on a +0 or +1 wall is usually worse than moving.
            # The only exception is a protective move explicitly discovered.
            if gain == 0 and wall_kind != 'defense':
                b -= 55.0
            elif gain == 1 and dOp > 4 and wall_kind != 'defense':
                b -= 25.0
            if gain > 1 and harm == 0:
                b += min(14.0, 3.5 * (gain-1))
            if harm > 0:
                b -= 14.0 * harm
        if STRATEGY['ENDGAME']:
            # No unnecessary wall if ahead and the opponent cannot place any.
            if self.barr[1] == 0 and dMe <= dOp and gain < 2:
                b -= 140.0
            if dMe <= 3 and dMe <= dOp and gain <= 1:
                b -= 75.0
            if dOp <= 3 and gain >= 2:
                b += 12.0
        if wall_kind == 'defense' and STRATEGY['PROPHYLAXIS']:
            b += 16.0
        if STRATEGY['FENCE'] and gain >= 1:
            # Same-orientation end-to-end fence (two wall slots apart).
            r, c = divmod(idx % 64, 8)
            linked = 0
            if idx < 64:
                for dc in (-2, 2):
                    if 0 <= c + dc <= 7 and (self.W >> (idx + dc)) & 1:
                        linked += 1
                edge = (c == 0 or c == 7)
            else:
                for dr in (-2, 2):
                    if 0 <= r + dr <= 7 and (self.W >> (idx + 8 * dr)) & 1:
                        linked += 1
                edge = (r == 0 or r == 7)
            b += min(12.0, linked*5.0 + (3.0 if edge and gain >= 2 else 0.0))
        if STRATEGY['WALL_TIMING'] and gain >= 2 and self.barr[1] > 0:
            # Is the useful wall about to become less useful once their pawn
            # progresses? Estimate with their two best pawn moves, no fiction
            # about a guaranteed two-wall combination.
            op, me = self.pos[1], self.pos[0]
            m2 = make_masks(self.bD ^ WALL_D[idx], self.bR ^ WALL_R[idx])
            moves = sorted(pawn_moves(op, me, m), key=lambda c: dist(c, self.goals[1], m))[:2]
            for dest in moves:
                base = dist(dest, self.goals[1], m)
                future = dist(dest, self.goals[1], m2) - base
                if future < gain:
                    b += min(10.0, 4.0*(gain-future))
                    break
        return b

    # --- negamax ----------------------------------------------------------
    def search(self, s, dS, dO, depth, alpha, beta, ply):
        self.nodes += 1
        if not (self.nodes & 63):
            if perf_counter() > self.deadline or (self.node_limit and self.nodes >= self.node_limit):
                self.aborted = True
        if self.aborted:
            return 0.0
        o = 1 - s
        pos = self.pos
        me = pos[s]
        op = pos[o]
        if op // 9 == self.goals[o]:
            return -BOT_WIN + ply
        if me // 9 == self.goals[s]:
            return BOT_WIN - ply
        barr = self.barr
        m = self.masks()
        gS = self.goals[s]
        moves = None
        if dS <= 2:
            moves = pawn_moves(me, op, m)
            for d in moves:
                if d // 9 == gS:
                    return BOT_WIN - ply
        if depth <= 0:
            if dO > 1 or ply >= self.ext_ply:
                return evaluate(dS, dO, barr[s], barr[o], me, op)
            depth = 1          # opponent is one step from winning: resolve the threat first
        if moves is None:
            moves = pawn_moves(me, op, m)

        key = self.zob ^ ZB[0][barr[0]] ^ ZB[1][barr[1]] ^ (ZT if s else 0)
        ttmove = None
        orig_alpha = alpha
        ent = self.tt.get(key)
        if ent is not None:
            edepth, eflag, ev, ttmove = ent
            if edepth >= depth:
                if ev > MATE_T:
                    ev -= ply
                elif ev < -MATE_T:
                    ev += ply
                if eflag == 0:
                    return ev
                if eflag == 1:
                    if ev > alpha:
                        alpha = ev
                elif ev < beta:
                    beta = ev
                if alpha >= beta:
                    return ev
        best = -INF
        bestmove = None

        pm = [(dist(d, gS, m), d) for d in moves]
        pm.sort()
        if ttmove is not None and ttmove < 100:
            for i in range(len(pm)):
                if pm[i][1] == ttmove:
                    pm.insert(0, pm.pop(i))
                    break
        zp = ZP[s]
        for nd, dest in pm:
            pos[s] = dest
            self.zob ^= zp[me] ^ zp[dest]
            v = -self.search(o, dO, nd, depth - 1, -beta, -alpha, ply + 1)
            self.zob ^= zp[me] ^ zp[dest]
            pos[s] = me
            if self.aborted:
                return 0.0
            if v > best:
                best = v
                bestmove = dest
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break

        if barr[s] > 0 and alpha < beta:
            p = self.p
            kmax = p["KD"] if depth >= 4 else (p["K"] if depth >= 2 else p["K1"])
            lst = self.wcache.get(key)
            if lst is None:
                lst = self.scored_walls(s, m, dS, dO, p["TL"], max(p["K"], p["K1"], p["KD"]))
                self.wcache[key] = lst
            lst = lst[:kmax]
            front = ttmove - 100 if (ttmove is not None and ttmove >= 100) else self.killer[ply]
            if front >= 0:
                for i in range(len(lst)):
                    if lst[i][1] == front:
                        if i:
                            lst = [lst[i]] + lst[:i] + lst[i + 1:]
                        break
            seen = set()
            for _, idx, nO, nS in lst:
                seen.add(idx)
                self.toggle(idx)
                barr[s] -= 1
                v = -self.search(o, nO, nS, depth - 1, -beta, -alpha, ply + 1)
                barr[s] += 1
                self.toggle(idx)
                if self.aborted:
                    return 0.0
                if v > best:
                    best = v
                    bestmove = 100 + idx
                    if v > alpha:
                        alpha = v
                        if alpha >= beta:
                            self.killer[ply] = idx
                            break
            if ply <= p["XP"] and depth >= 2 and alpha < beta:
                ex = self.xcache.get(key)
                if ex is None:
                    ex = self.extra_walls(s, dS)
                    self.xcache[key] = ex
                if p["CD"]:
                    ck = (key, 2)
                    cd = self.xcache.get(ck)
                    if cd is None:
                        cd = self.chain_defense(s, dS)
                        self.xcache[ck] = cd
                    ex = ex + cd
                for idx, nO, nS in ex:
                    if idx in seen:
                        continue
                    seen.add(idx)
                    self.toggle(idx)
                    barr[s] -= 1
                    v = -self.search(o, nO, nS, depth - 1, -beta, -alpha, ply + 1)
                    barr[s] += 1
                    self.toggle(idx)
                    if self.aborted:
                        return 0.0
                    if v > best:
                        best = v
                        bestmove = 100 + idx
                        if v > alpha:
                            alpha = v
                            if alpha >= beta:
                                break

        if best == -INF:
            return evaluate(dS, dO, barr[s], barr[o], me, op)
        flag = 2 if best <= orig_alpha else (1 if best >= beta else 0)
        sv = best
        if sv > MATE_T:
            sv += ply
        elif sv < -MATE_T:
            sv -= ply
        self.tt[key] = (depth, flag, sv, bestmove)
        return best

    # --- root ---------------------------------------------------------------
    def decide(self, obs, t0):
        global LAST_INFO
        p = self.p = dict(_DEFAULTS, **PARAMS)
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
        zob_base = self.zob
        self.nodes = 0
        self.aborted = False
        self.deadline = t0 + TIME_HARD
        self.node_limit = NODE_LIMIT
        self.killer = [-1] * 64
        if len(self.tt) > TT_MAX:
            self.tt.clear()
        if len(self.wcache) > WC_MAX:
            self.wcache.clear()
        if len(self.xcache) > EX_MAX:
            self.xcache.clear()

        m = self.masks()
        gM = self.goals[0]
        dMe = dist(me, gM, m)
        dOp = dist(op, self.goals[1], m)

        # official legal moves are authoritative at the root
        legal = obs.get("legal_moves")
        if legal:
            cells = [mv[0] * 9 + mv[1] for mv in legal]
        else:
            cells = pawn_moves(me, op, m)
        for c in cells:
            if c // 9 == gM:
                _note_pos(obs, me)
                LAST_INFO = {"score": BOT_WIN, "depth": 0, "nodes": 0, "root": []}
                return {"type": "move", "to": [c // 9, c % 9]}

        # Exact pawn-only endgame: if opponent has no walls and we can win
        # without spending ours, this is a proven winning pawn action.
        # Prevents useless defensive walls and endless moves in that phase.
        if STRATEGY['EXACT_RACE'] and self.barr[1] == 0 and perf_counter() < t0 + 0.10:
            d = _winning_race_move(self, cells, obs.get("max_turns", 500) - obs.get("turn", 0))
            if d is not None:
                _note_pos(obs, me)
                LAST_INFO = {"mode": "exact_pawn_only_win", "depth": 0, "nodes": 0}
                return {"type": "move", "to": [d // 9, d % 9]}

        hist = _history(obs, me)
        root = []
        for c in cells:
            nd = dist(c, gM, m)
            if nd >= 999:
                continue
            bonus = 0.0
            if c in hist:
                bonus = -p["KR"] * (4 - hist.index(c)) / 4.0
            fwd = nd < dMe
            if fwd:
                bonus += p["VD"]
            if STRATEGY['ANTI_LOOP']:
                # Dist-to-goal strictly decreases on an ordinary improving move;
                # avoid positional cycles in endgames even if search horizon is noisy.
                if not fwd and dMe <= 6:
                    bonus -= 38.0
                if c in hist and (self.barr[1] <= 2 or dMe <= 5):
                    bonus -= 70.0
            if STRATEGY['JUMP_TEMPO']:
                # Penalize handing the opponent an immediate beneficial jump.
                nxt = pawn_moves(op, c, m)
                if nxt and any(dist(v, self.goals[1], m) < dOp-1 for v in nxt):
                    bonus -= 38.0
                if abs((c // 9)-(me // 9)) + abs((c % 9)-(me % 9)) >= 2:
                    bonus += 32.0
            root.append({"t": "m", "dest": c, "idx": -1, "dS": dOp, "dO": nd, "bonus": bonus,
                         "s": 0.0, "ok": -INF, "exact": fwd and p["NM"] > 0, "fwd": fwd, "pri": -nd})

        if self.barr[0] > 0:
            allowed = None
            lw = obs.get("legal_walls")
            if lw is not None:
                allowed = set()
                for w in lw:
                    allowed.add((0 if w["orientation"] == "H" else 64) + w["row"] * 8 + w["col"])
            seen = set()
            for gain, idx, nO, nS in self.scored_walls(0, m, dMe, dOp, 99, 15):
                if allowed is not None and idx not in allowed:
                    continue
                seen.add(idx)
                root.append({"t": "w", "dest": -1, "idx": idx, "dS": nO, "dO": nS, "bonus": self._root_wall_score(idx,nO,nS,dMe,dOp,m,'attack'),
                             "s": 0.0, "ok": -INF, "exact": False, "fwd": False, "pri": gain - 100})
            rx = self.extra_walls(0, dMe)
            if p["CD"]:
                rx = rx + self.chain_defense(0, dMe)
            for idx, nO, nS in rx:
                if idx in seen or (allowed is not None and idx not in allowed):
                    continue
                seen.add(idx)
                root.append({"t": "w", "dest": -1, "idx": idx, "dS": nO, "dO": nS, "bonus": self._root_wall_score(idx,nO,nS,dMe,dOp,m,'tactical'),
                             "s": 0.0, "ok": -INF, "exact": False, "fwd": False, "pri": -200})
            if STRATEGY['PROPHYLAXIS'] and self.barr[1] > 0 and perf_counter() < t0 + 0.08:
                for _, idx, nO, nS in self._strategic_defense(m, dMe, dOp, allowed, t0 + 0.10):
                    if idx in seen or (allowed is not None and idx not in allowed):
                        continue
                    seen.add(idx)
                    root.append({"t": "w", "dest": -1, "idx": idx,
                                 "dS": nO, "dO": nS,
                                 "bonus": self._root_wall_score(idx,nO,nS,dMe,dOp,m,'defense'),
                                 "s": 0.0, "ok": -INF, "exact": False, "fwd": False,
                                 "pri": -145.0})
        if not root:
            return _fallback(obs)
        root.sort(key=lambda r: r["pri"], reverse=True)
        if len(root) == 1:
            LAST_INFO = {"score": 0.0, "depth": 0, "nodes": 0, "root": []}
            return self._action(root[0], me, obs)

        def pick(pool):
            """Final choice among searched moves (pool sorted by score, best first)."""
            best = pool[0]["ok"]
            cand = [r for r in pool if r["ok"] >= best]
            if any(r["t"] == "m" and r["fwd"] for r in cand):
                cand = [r for r in cand if r["t"] == "w" or r["fwd"]]
            chosen = cand[0]
            vorn = -INF
            for r in pool:
                if r["t"] == "m" and r["fwd"]:
                    raw = r["ok"] - r["bonus"]
                    if raw > vorn:
                        vorn = raw
            if not chosen["fwd"] and vorn > -INF and (chosen["ok"] - chosen["bonus"]) < vorn + p["NM"]:
                for r in pool:
                    if r["t"] == "m" and r["fwd"]:
                        chosen = r
                        break
            if STRATEGY['LOOP_TIEBREAK'] and dMe <= 6 and chosen['t'] == 'm' and not chosen['fwd'] and chosen['dest'] in hist:
                forward = [r for r in pool if r['t'] == 'm' and r['fwd']]
                if forward:
                    candidate = max(forward, key=lambda r:r['ok'])
                    if candidate['ok'] >= chosen['ok'] - 12.0:
                        chosen = candidate
            return chosen

        completed = 0
        last_iter = 0.0
        choice = None
        choice_score = 0.0
        snap = []
        partial = False
        for depth in range(1, 40):
            now = perf_counter()
            if depth > 1 and (now - t0) + p["TF"] * last_iter > TIME_HARD:
                break
            it0 = now
            self.ext_ply = depth + p["XT"]
            best_s = -INF
            done = []
            for r in root:
                if perf_counter() > self.deadline:
                    self.aborted = True
                    break
                a = -INF if (best_s == -INF or r["exact"]) else (best_s - r["bonus"] - 1.0)
                if r["t"] == "m":
                    self.pos[0] = r["dest"]
                    self.zob = zob_base ^ ZP[0][me] ^ ZP[0][r["dest"]]
                    sc = -self.search(1, r["dS"], r["dO"], depth - 1, -INF, -a, 1)
                    self.pos[0] = me
                    self.zob = zob_base
                else:
                    self.toggle(r["idx"])
                    self.barr[0] -= 1
                    sc = -self.search(1, r["dS"], r["dO"], depth - 1, -INF, -a, 1)
                    self.barr[0] += 1
                    self.toggle(r["idx"])
                if self.aborted:
                    break
                r["s"] = sc + r["bonus"]
                done.append(r)
                if r["s"] > best_s:
                    best_s = r["s"]
            if self.aborted:
                # accept a partly searched iteration if every forward pawn move was searched
                if p["PA"] and completed >= 1 and done:
                    ids = set(id(r) for r in done)
                    if all(id(r) in ids for r in root if r["t"] == "m" and r["fwd"]):
                        for r in done:
                            r["ok"] = r["s"]
                        done.sort(key=lambda r: r["ok"], reverse=True)
                        choice = pick(done)
                        choice_score = choice["ok"] - choice["bonus"]
                        partial = True
                break
            completed = depth
            last_iter = perf_counter() - it0
            for r in root:
                r["ok"] = r["s"]
            root.sort(key=lambda r: r["ok"], reverse=True)
            choice = pick(root)
            choice_score = choice["ok"] - choice["bonus"]
            snap = [(r["ok"], r["t"], r["dest"] if r["t"] == "m" else r["idx"]) for r in root]
            if abs(root[0]["ok"]) > BOT_WIN / 2.0:
                break

        if completed == 0 or choice is None:
            return _fallback(obs)
        LAST_INFO = {"score": choice_score, "depth": completed, "nodes": self.nodes, "partial": partial,
                     "root": snap}
        return self._action(choice, me, obs)

    def _action(self, r, me, obs):
        _note_pos(obs, me)
        if r["t"] == "m":
            d = r["dest"]
            return {"type": "move", "to": [d // 9, d % 9]}
        idx = r["idx"]
        v = idx >= 64
        rc = idx - 64 if v else idx
        return {"type": "wall", "orientation": "V" if v else "H", "row": rc // 8, "col": rc % 8}


# ----------------------------------------------------------------------------
# Per-game memory (oscillation penalty) and module-level API
# ----------------------------------------------------------------------------
_recent = []
_last_turn = [-1]


def _history(obs, me):
    turn = obs.get("turn", 0)
    if turn <= 1 or turn < _last_turn[0]:
        del _recent[:]
    _last_turn[0] = turn
    out = []
    for prev in reversed(_recent[-4:]):
        if prev != me and prev not in out:
            out.append(prev)
    return out


def _note_pos(obs, me):
    _recent.append(me)
    if len(_recent) > 12:
        del _recent[:4]


def _fallback(obs):
    legal = obs.get("legal_moves") or []
    if not legal:
        return {"type": "pass"}
    dist_grid = obs.get("distances")
    best = legal[0]
    bd = float("inf")
    for mv in legal:
        d = dist_grid[mv[0]][mv[1]] if dist_grid else 0
        if 0 <= d < bd:
            bd = d
            best = mv
    return {"type": "move", "to": list(best)}


_ENGINE = Engine()


def choose_action(observation):
    global LAST_INFO
    t0 = perf_counter()
    try:
        return _ENGINE.decide(observation, t0)
    except Exception as e:  # never crash the arena
        LAST_INFO = {"error": repr(e)}
        return _fallback(observation)


# ----------------------------------------------------------------------------
# Training hooks
# ----------------------------------------------------------------------------
def set_params(d):
    for k, v in d.items():
        if k in _DEFAULTS:
            t = type(_DEFAULTS[k])
            PARAMS[k] = int(round(v)) if t is int else float(v)
    _ENGINE.clear()


def set_eval(w):
    EVAL_W[:] = [float(x) for x in w]
    _ENGINE.clear()


def set_strategy(d):
    for k, v in d.items():
        if k in STRATEGY:
            STRATEGY[k] = bool(v)
    _ENGINE.clear()


def reset():
    _ENGINE.clear()
    del _recent[:]
    _last_turn[0] = -1
    RACE_CACHE.clear()


def features_from_obs(obs):
    """Feature vector of the position from the side-to-move's point of view."""
    you = obs["you"]
    opp = obs["opponent"]
    me = you["position"][0] * 9 + you["position"][1]
    op = opp["position"][0] * 9 + opp["position"][1]
    bD = bR = 0
    for r, c in obs["walls"]["horizontal"]:
        bD ^= WALL_D[r * 8 + c]
    for r, c in obs["walls"]["vertical"]:
        bR ^= WALL_R[64 + r * 8 + c]
    m = make_masks(bD, bR)
    return features(dist(me, you["goal_row"], m), dist(op, opp["goal_row"], m),
                    you["walls_remaining"], opp["walls_remaining"], me, op)