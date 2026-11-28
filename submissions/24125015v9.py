"""Wrongway / Quoridor agent - single file, pure Python (stdlib only, Python 3.9+).

Submission entry point:  choose_action(observation) -> action dict

v10 Engine Architecture:
  * Incremental O(1) bitboard masks (mD, mU, mR, mL) + full cached (L, F) fields
    with O(1) bitboard `changed()` bypass and ring-stop bidirectional flood `wdist`
    (3-4x faster wall evaluation with exact results).
  * Horizontal-Mirror Canonical Zobrist Hash across TT, wcache, xcache, and pcache.
  * 1000x integer-scaled PVS negamax with TT-move-first, 2-stage inline depth-1
    frontier (skips wall gen on pawn beta-cutoffs), aspiration windows, safe LMR,
    2 killers + history, active dO==1 threat extensions, and adaptive time budget
    (0.60s soft -> 0.78s unstable root, 0.82s hard cap).
  * Exact asymmetric lazy leaf vulnerability (KS=2 two-wall trap potential with
    single-side alpha/beta cutoffs) + jump-aware effective distance.
  * 6561-bit bitboard retrograde endgame solver for exact 0-wall & 1-wall play
    (incl. jumps, diagonal hops, pass, and max_turns horizon) + in-tree race bounds.
  * Wrongway-specific tactical guards: anti-camping gate-tiling breaker, plug-pass
    draw rescue, plug-threat detection, stand-off zugzwang pass, flow-based
    route-pressure setup walls, and 2-ply root threat-reduction defense.
"""

from time import perf_counter
import gc

gc.disable()

# <<PARAMS_BEGIN>>
PARAMS = {"WB": 0.0, "KR": 140.0, "VD": 16.0, "NM": 0.0,
          "K": 12, "K1": 8, "KD": 10, "TL": 10, "XP": 2, "TS": 3, "TF": 0.15,
          "XT": 2, "PA": 1, "WL": 1.281, "AW": 0.579, "PW": 0.12, "WT": 0.197,
          "WS": 35.0, "KS": 1, "LZ": 11.0, "CD": 1, "CG": 2, "CN": 3,
          "OT": 1, "ON": 4, "OD": 3, "DK": 4, "DT": 6}
# <<PARAMS_END>>
# <<EVAL_BEGIN>>
EVAL_W = [-27.528, 94.729, 85.834, 47.713, 280.907, 73.887, -49.586, -6.522, -6.893,
          76.755, -11.768, 35.182, -4.986, 4.237, -44.217, 71.311]
# <<EVAL_END>>

_DEFAULTS = {"WB": 8.0, "KR": 180.0, "VD": 14.0, "NM": 6.0, "K": 9, "K1": 5, "KD": 6, "TL": 6,
             "XP": 2, "TS": 3, "TF": 0.15, "XT": 2, "PA": 1, "WL": 1.3, "AW": 0.5, "PW": 0.1,
             "WT": 0.0, "WS": 40.0, "KS": 2, "LZ": 12.0, "CD": 1, "CG": 2, "CN": 3,
             "OT": 1, "ON": 4, "OD": 3, "DK": 4, "DT": 6}

N_FEATS = 16
SCALE = 1000
TIME_SOFT = 0.60      # normal budget; extends to TIME_MAX on unstable roots
TIME_HARD = 0.78      # extended budget on root fail-low / PV flip
HARD_CAP = 0.82       # absolute safety cap (official arena limit is 1.0s)
NODE_LIMIT = 0        # >0: deterministic node budget (for tuning only)
BOT_WIN = 100_000_000
MATE_T = BOT_WIN - 1_000_000
RACE_WIN = 40_000_000
RACE_T = RACE_WIN - 1_000_000
INF = 1_000_000_000

TT_MAX = 350000
WC_MAX = 80000
EX_MAX = 30000
DC_MAX = 24000
PC_MAX = 200000
RC_MAX = 96

LAST_INFO = {}

if hasattr(int, "bit_count"):
    _popcount = int.bit_count
else:
    def _popcount(x):
        return bin(x).count("1")

# ----------------------------------------------------------------------------
# Bitboard primitives, wall geometry, & horizontal-mirror tables
#   Cell u = r*9 + c -> bit u (0..80).
#   Wall slot: 0..63 = H (r*8+c), 64..127 = V (64 + r*8+c).
# ----------------------------------------------------------------------------
ALL = (1 << 81) - 1
ROW = [((1 << 9) - 1) << (9 * r) for r in range(9)]
R0_7 = sum(ROW[:8])
R1_8 = sum(ROW[1:])
_COLM = [sum(1 << (9 * r + c) for r in range(9)) for c in range(9)]
C0_7 = sum(_COLM[:8])
C1_8 = sum(_COLM[1:])

WM_D = [0] * 128
WM_U = [0] * 128
WM_R = [0] * 128
WM_L = [0] * 128
WALL_D = WM_D
WALL_R = WM_R
WALL_EDGES = [None] * 128
WALL_CELLS = [None] * 128
CONF = [0] * 128
CONF_SLOTS = [() for _ in range(128)]
_WR = [0.0] * 128
_WC = [0.0] * 128
_VERTS = [None] * 128

for _r in range(8):
    for _c in range(8):
        _i = _r * 8 + _c
        _v = 64 + _i
        _a = _r * 9 + _c
        WM_D[_i] = 3 << _a
        WM_U[_i] = 3 << (_a + 9)
        _vr = (1 << _a) | (1 << (_a + 9))
        WM_R[_v] = _vr
        WM_L[_v] = _vr << 1

        WALL_EDGES[_i] = ((_a, _a + 9), (_a + 1, _a + 10))
        WALL_EDGES[_v] = ((_a, _a + 1), (_a + 9, _a + 10))
        WALL_CELLS[_i] = WALL_CELLS[_v] = (_a, _a + 1, _a + 9, _a + 10)

        _mh = (1 << _i) | (1 << _v)
        _ch = [_v]
        if _c > 0:
            _mh |= 1 << (_i - 1)
            _ch.append(_i - 1)
        if _c < 7:
            _mh |= 1 << (_i + 1)
            _ch.append(_i + 1)
        CONF[_i] = _mh
        CONF_SLOTS[_i] = tuple(_ch)

        _mv = (1 << _v) | (1 << _i)
        _cv = [_i]
        if _r > 0:
            _mv |= 1 << (_v - 8)
            _cv.append(_v - 8)
        if _r < 7:
            _mv |= 1 << (_v + 8)
            _cv.append(_v + 8)
        CONF[_v] = _mv
        CONF_SLOTS[_v] = tuple(_cv)

        _WR[_i] = _WR[_v] = _r + 0.5
        _WC[_i] = _WC[_v] = _c + 0.5
        _VERTS[_i] = ((_c, _r + 1), (_c + 1, _r + 1), (_c + 2, _r + 1))
        _VERTS[_v] = ((_c + 1, _r), (_c + 1, _r + 1), (_c + 1, _r + 2))

MIR_CELL = [(u // 9) * 9 + (8 - (u % 9)) for u in range(81)]
MIR_WALL = [0] * 128
for _r in range(8):
    for _c in range(8):
        _i = _r * 8 + _c
        _mi = _r * 8 + (7 - _c)
        MIR_WALL[_i] = _mi
        MIR_WALL[64 + _i] = 64 + _mi

MIR_MOVE = [0] * 228
for _u in range(81):
    MIR_MOVE[_u] = MIR_CELL[_u]
for _i in range(128):
    MIR_MOVE[100 + _i] = 100 + MIR_WALL[_i]

TOUCH_V0 = [0] * 128
TOUCH_V1 = [0] * 128
TOUCH_V2 = [0] * 128
TOUCH_ALL = [0] * 128
BORDER_V0 = [False] * 128
BORDER_V2 = [False] * 128
HAS_BORDER = [False] * 128

for _i in range(128):
    _v0, _v1, _v2 = _VERTS[_i]
    BORDER_V0[_i] = (_v0[0] == 0 or _v0[0] == 9 or _v0[1] == 0 or _v0[1] == 9)
    BORDER_V2[_i] = (_v2[0] == 0 or _v2[0] == 9 or _v2[1] == 0 or _v2[1] == 9)
    HAS_BORDER[_i] = BORDER_V0[_i] or BORDER_V2[_i]
    _ci = CONF[_i]
    _t0 = _t1 = _t2 = 0
    for _j in range(128):
        if _ci & (1 << _j):
            continue
        _vj = _VERTS[_j]
        if _v0 in _vj:
            _t0 |= 1 << _j
        if _v1 in _vj:
            _t1 |= 1 << _j
        if _v2 in _vj:
            _t2 |= 1 << _j
    TOUCH_V0[_i] = _t0
    TOUCH_V1[_i] = _t1
    TOUCH_V2[_i] = _t2
    TOUCH_ALL[_i] = _t0 | _t1 | _t2

EDGE_D_WMASK = [0] * 81
EDGE_R_WMASK = [0] * 81
for _u in range(81):
    _r, _c = divmod(_u, 9)
    if _r <= 7:
        _m = 0
        if _c <= 7:
            _m |= 1 << (_r * 8 + _c)
        if _c >= 1:
            _m |= 1 << (_r * 8 + _c - 1)
        EDGE_D_WMASK[_u] = _m
    if _c <= 7:
        _m = 0
        if _r <= 7:
            _m |= 1 << (64 + _r * 8 + _c)
        if _r >= 1:
            _m |= 1 << (64 + (_r - 1) * 8 + _c)
        EDGE_R_WMASK[_u] = _m

# Zobrist keys (normal + mirrored)
_seed = 0x9E3779B97F4A7C15


def _rand64():
    global _seed
    _seed = (_seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    return _seed ^ (_seed >> 29)


ZP = [[_rand64() for _ in range(81)] for _ in range(2)]
ZPM = [[ZP[s][MIR_CELL[u]] for u in range(81)] for s in range(2)]
ZW = [_rand64() for _ in range(128)]
ZWM = [ZW[MIR_WALL[i]] for i in range(128)]
ZB = [[_rand64() for _ in range(11)] for _ in range(2)]
ZT = _rand64()

_EW = [0] * N_FEATS


def _sync_eval():
    for i in range(N_FEATS):
        _EW[i] = int(round(EVAL_W[i] * SCALE))


_sync_eval()

# ----------------------------------------------------------------------------
# 6561-bit Bitboard Retrograde Endgame Solver (exact 0-wall & 1-wall play)
#   Canonical players: side 0 heads to row 0, side 1 heads to row 8.
#   Pair index = 81 * p0 + p1.
# ----------------------------------------------------------------------------
_STRIPES = sum(1 << (81 * _i) for _i in range(81))
_DIAG = sum(1 << (82 * _i) for _i in range(81))


def _lift(cells, side):
    if side:
        return cells * _STRIPES
    out = 0
    b = cells
    while b:
        low = b & -b
        b ^= low
        out |= ALL << (81 * (low.bit_length() - 1))
    return out


_G0_LIFT = _lift(ROW[0], 0)
_G1_LIFT = _lift(ROW[8], 1)
_ACTIVE = _lift(ALL ^ ROW[0], 0) & _lift(ALL ^ ROW[8], 1) & ~_DIAG


def _preds(dest, arcs):
    res = dest & _ACTIVE   # legal pass keeps both pawns stationary
    for off, mask in arcs:
        res |= (dest >> off if off > 0 else dest << -off) & mask
    return res


def _race_arcs(mD, mU, mR, mL):
    sides = [{}, {}]
    for edge, delta in ((mD, 9), (mU, -9), (mR, 1), (mL, -1)):
        blocked = [0, 0]
        b = edge
        while b:
            low = b & -b
            b ^= low
            me = low.bit_length() - 1
            other = me + delta
            idx0 = 81 * me + other
            idx1 = 81 * other + me
            bit0 = 1 << idx0
            bit1 = 1 << idx1
            blocked[0] |= bit0
            blocked[1] |= bit1
            for dest in pawn_moves_m(me, other, mD, mU, mR, mL):
                step = dest - me
                if step in (9, -9, 1, -1):
                    continue
                o0 = 81 * step
                o1 = step
                sides[0][o0] = sides[0].get(o0, 0) | bit0
                sides[1][o1] = sides[1].get(o1, 0) | bit1
        sides[0][81 * delta] = _lift(edge, 0) & ~blocked[0]
        sides[1][delta] = _lift(edge, 1) & ~blocked[1]
    return (tuple((k, m & _ACTIVE) for k, m in sides[0].items()),
            tuple((k, m & _ACTIVE) for k, m in sides[1].items()))


class RaceTable:
    __slots__ = ("wins", "losses")

    def __init__(self, wins, losses):
        self.wins = wins
        self.losses = losses

    def lookup(self, p0, p1, side):
        """Return >0 (plies to win), <0 (-(plies to lose)), or 0 (exact draw)."""
        bit = 1 << (81 * p0 + p1)
        if self.wins[-1][side] & bit:
            levels, base, stride = self.wins, 1, 2
        elif self.losses[-1][side] & bit:
            levels, base, stride = self.losses, -2, -2
        else:
            return 0
        lo = 0
        hi = len(levels) - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if levels[mid][side] & bit:
                hi = mid
            else:
                lo = mid + 1
        return base + stride * lo


def _solve_layout(mD, mU, mR, mL, owner=-1, options=()):
    arcs = _race_arcs(mD, mU, mR, mL)
    direct = (_preds(_G0_LIFT, arcs[0]), _preds(_G1_LIFT, arcs[1]))
    wins = []
    losses = []
    last_child = max((len(tb.wins) - 1 for _, tb in options), default=0)
    while True:
        i = len(wins)
        w_win = 0
        w_esc = 0
        if owner >= 0 and options:
            enemy = 1 - owner
            for legal, tb in options:
                if i:
                    li = i - 1 if i - 1 < len(tb.losses) else len(tb.losses) - 1
                    w_win |= legal & tb.losses[li][enemy]
                wi = i if i < len(tb.wins) else len(tb.wins) - 1
                w_esc |= legal & ~tb.wins[wi][enemy]
        old_l = losses[-1] if losses else (0, 0)
        w0 = direct[0] | _preds(old_l[1], arcs[0]) | (w_win if owner == 0 else 0)
        w1 = direct[1] | _preds(old_l[0], arcs[1]) | (w_win if owner == 1 else 0)
        win = (w0, w1)
        l0 = _ACTIVE & ~direct[0] & ~_preds(_ACTIVE ^ w1, arcs[0]) & ~(w_esc if owner == 0 else 0)
        l1 = _ACTIVE & ~direct[1] & ~_preds(_ACTIVE ^ w0, arcs[1]) & ~(w_esc if owner == 1 else 0)
        loss = (l0, l1)
        if wins and win == wins[-1] and loss == old_l and i > last_child:
            return RaceTable(wins, losses)
        wins.append(win)
        losses.append(loss)


# ----------------------------------------------------------------------------
# Fast bitboard BFS, movement, & wall-impact helpers
# ----------------------------------------------------------------------------
def make_masks(bD, bR):
    return (R0_7 & ~bD, R1_8 & ~((bD << 9) & ALL), C0_7 & ~bR, C1_8 & ~((bR << 1) & ALL))


def dist_fast(pos, goal_row, mD, mU, mR, mL):
    goal = ROW[goal_row]
    s = 1 << pos
    if s & goal:
        return 0
    d = 0
    while True:
        n = s | ((s & mD) << 9) | ((s & mU) >> 9) | ((s & mR) << 1) | ((s & mL) >> 1)
        if n & goal:
            return d + 1
        if n == s:
            return 999
        s = n
        d += 1


def dist(pos, goal_row, m):
    return dist_fast(pos, goal_row, m[0], m[1], m[2], m[3])


def pawn_moves_m(u, op, mD, mU, mR, mL):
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


def two_contacts(idx, W):
    c = 1 if (BORDER_V0[idx] or (W & TOUCH_V0[idx])) else 0
    if W & TOUCH_V1[idx]:
        c += 1
        if c >= 2:
            return True
    if BORDER_V2[idx] or (W & TOUCH_V2[idx]):
        c += 1
    return c >= 2


def wall_changes_field(F, L, idx, nmD, nmU, nmR, nmL):
    """Exact O(1) bitboard test: can wall `idx` change ANY cell's distance in F?"""
    (u1, t1), (u2, t2) = WALL_EDGES[idx]
    du = F[u1]
    dt = F[t1]
    if du != dt:
        if du > dt:
            bit = 1 << u1
            lt = L[dt]
        else:
            bit = 1 << t1
            lt = L[du]
        if not ((((bit & nmD) << 9) | ((bit & nmU) >> 9) | ((bit & nmR) << 1) | ((bit & nmL) >> 1)) & lt):
            return True
    du = F[u2]
    dt = F[t2]
    if du != dt:
        if du > dt:
            bit = 1 << u2
            lt = L[dt]
        else:
            bit = 1 << t2
            lt = L[du]
        if not ((((bit & nmD) << 9) | ((bit & nmU) >> 9) | ((bit & nmR) << 1) | ((bit & nmL) >> 1)) & lt):
            return True
    return False


def wdist_ring(pos, idx, F, L, nmD, nmU, nmR, nmL, B=None, mD=0, mU=0, mR=0, mL=0):
    """Exact distance from `pos` to goal after placing wall `idx`, using ring-stop
    bidirectional flood (only expands between untouched start-ball and goal-ring)."""
    dx = F[pos]
    if dx >= 999:
        return 999
    c0, c1, c2, c3 = WALL_CELLS[idx]
    f0, f1, f2, f3 = F[c0], F[c1], F[c2], F[c3]
    m = f0
    if f1 < m:
        m = f1
    if f2 < m:
        m = f2
    if f3 < m:
        m = f3
    if dx <= m:
        return dx
    (u1, t1), (u2, t2) = WALL_EDGES[idx]
    hm = 0
    du, dt = F[u1], F[t1]
    if du > dt:
        hm = 1 << u1
    elif dt > du:
        hm = 1 << t1
    du, dt = F[u2], F[t2]
    if du > dt:
        hm |= 1 << u2
    elif dt > du:
        hm |= 1 << t2
    stop = L[m + 1] & ~hm
    lm = L[m]

    if B is not None and f0 < 999 and f1 < 999 and f2 < 999 and f3 < 999:
        hi_L = f0
        if f1 > hi_L:
            hi_L = f1
        if f2 > hi_L:
            hi_L = f2
        if f3 > hi_L:
            hi_L = f3
        j = dx - hi_L
        if j > 0:
            v = B[-1]
            while len(B) <= j:
                v = v | ((v & mD) << 9) | ((v & mU) >> 9) | ((v & mR) << 1) | ((v & mL) >> 1)
                B.append(v)
            v = B[j]
            d = m + j
        else:
            v = 1 << pos
            d = m
    else:
        v = 1 << pos
        d = m

    while not (v & stop):
        nv = v | ((v & nmD) << 9) | ((v & nmU) >> 9) | ((v & nmR) << 1) | ((v & nmL) >> 1)
        if nv == v:
            return 999
        v = nv
        d += 1
    return d if (v & lm) else (d + 1)


def is_plugged(x, y, g_row, mD, mU, mR, mL):
    """True iff pawn at x cannot reach g_row while opponent pawn stays on y (jumps allowed)."""
    keep = ALL ^ (1 << y)
    gm = ROW[g_row] & keep
    v = 1 << x
    while True:
        while True:
            nv = (v | ((v & mD) << 9) | ((v & mU) >> 9) | ((v & mR) << 1) | ((v & mL) >> 1)) & keep
            if nv == v:
                break
            v = nv
        if v & gm:
            return False
        add = 0
        # Check jumps over y from any reached neighbor of y
        if ((mU >> y) & 1) and ((v >> (y - 9)) & 1):
            if (mD >> y) & 1:
                add |= 1 << (y + 9)
            else:
                if (mL >> y) & 1:
                    add |= 1 << (y - 1)
                if (mR >> y) & 1:
                    add |= 1 << (y + 1)
        if ((mD >> y) & 1) and ((v >> (y + 9)) & 1):
            if (mU >> y) & 1:
                add |= 1 << (y - 9)
            else:
                if (mL >> y) & 1:
                    add |= 1 << (y - 1)
                if (mR >> y) & 1:
                    add |= 1 << (y + 1)
        if ((mL >> y) & 1) and ((v >> (y - 1)) & 1):
            if (mR >> y) & 1:
                add |= 1 << (y + 1)
            else:
                if (mU >> y) & 1:
                    add |= 1 << (y - 9)
                if (mD >> y) & 1:
                    add |= 1 << (y + 9)
        if ((mR >> y) & 1) and ((v >> (y + 1)) & 1):
            if (mL >> y) & 1:
                add |= 1 << (y - 1)
            else:
                if (mU >> y) & 1:
                    add |= 1 << (y - 9)
                if (mD >> y) & 1:
                    add |= 1 << (y + 9)
        nv = v | (add & keep)
        if nv == v:
            return True
        v = nv


# ----------------------------------------------------------------------------
# Anti-camping gate-tiling breaker (prevents goal-row fortress draws)
# ----------------------------------------------------------------------------
_GATE_TILINGS = ((1, 3, 5, 7), (0, 3, 5, 7), (0, 2, 5, 7), (0, 2, 4, 7), (0, 2, 4, 6))
_CAMP = {"seen": None, "prev": None, "streak": 0, "passed": False,
         "opp_h": set(), "active": False, "stop": False, "placed": 0}


def _camp_reset():
    _CAMP.update(seen=None, prev=None, streak=0, passed=False,
                 opp_h=set(), active=False, stop=False, placed=0)


def _camp_note(action):
    seen = _CAMP["seen"]
    if seen is not None and action.get("type") == "wall":
        _CAMP["seen"] = seen | {(action["orientation"], action["row"], action["col"])}


def _camp_poison(obs):
    gM = obs["you"]["goal_row"]
    B = 0 if gM == 0 else 7
    hs = {(r, c) for r, c in obs["walls"]["horizontal"]}
    vs = {(r, c) for r, c in obs["walls"]["vertical"]}
    orow, ocol = obs["opponent"]["position"]
    owalls = obs["opponent"]["walls_remaining"]
    cur = frozenset([("H", r, c) for r, c in hs] + [("V", r, c) for r, c in vs])
    seen = _CAMP["seen"]
    new = cur if seen is None else cur - seen
    _CAMP["seen"] = cur
    prev = _CAMP["prev"]
    if prev is not None and (orow, ocol, owalls) == prev:
        _CAMP["passed"] = True
    _CAMP["prev"] = (orow, ocol, owalls)
    if orow != gM:
        _CAMP["streak"] = 0
        if _CAMP["active"] and abs(orow - gM) >= 2:
            _CAMP["active"] = False
            _CAMP["stop"] = True
        if not _CAMP["active"]:
            return None
    else:
        _CAMP["streak"] += 1
    if _CAMP["stop"]:
        return None
    for kind, r, c in new:
        if kind == "H" and r == B:
            _CAMP["opp_h"].add(c)
    opp_h = len(_CAMP["opp_h"])
    if not _CAMP["active"]:
        if obs.get("turn", 0) < 2 or not (
            opp_h >= 2 or (opp_h >= 1 and (_CAMP["passed"] or _CAMP["streak"] >= 3))
            or (_CAMP["passed"] and _CAMP["streak"] >= 3)
        ):
            return None
        _CAMP["active"] = True
    if _CAMP["placed"] >= 4 or obs["you"]["walls_remaining"] <= 0 or owalls <= 0:
        _CAMP["active"] = False
        _CAMP["stop"] = True
        return None
    placed = {c for r, c in hs if r == B}
    walls_v = {c for r, c in vs if r == B}
    lw = obs.get("legal_walls") or []
    legal_h = {w["col"] for w in lw if w["orientation"] == "H" and w["row"] == B}
    legal_v = {w["col"] for w in lw if w["orientation"] == "V" and w["row"] == B}
    live = []
    for t in _GATE_TILINGS:
        ts = set(t)
        if not placed <= ts:
            continue
        need = ts - placed
        if need & walls_v or not need <= legal_h:
            continue
        live.append(ts)
    if not live:
        _CAMP["active"] = False
        return None
    best = None
    for a in range(8):
        if a in placed or a not in legal_v:
            continue
        kill = sum(1 for ts in live if a in ts)
        if not kill:
            continue
        key = (-kill, min(a, 7 - a), a)
        if best is None or key < best[0]:
            best = (key, a)
    if best is None:
        return None
    _CAMP["placed"] += 1
    return 64 + B * 8 + best[1]


# ----------------------------------------------------------------------------
# Evaluation: 1000x integer-scaled linear model + mirror-invariant tie-breakers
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


# Texel-calibrated marginal value of a wall in hand (1 step = 100_000)
_WALL_VAL = [
    0, 0, 0, 0, 0, 0, 0, 0,
    40000, 60000, 90000, 110000, 125000, 140000, 160000, 170000,
    180000, 180000, 180000, 180000, 180000, 180000, 180000, 180000,
]

def evaluate_int(dMe, dOp, wMe, wOp, me, op, gMe, gOp):
    """Hot-path Texel-calibrated integer evaluation (1 step = 100,000), 100% mirror-invariant."""
    diff = dOp - dMe
    # 1. Path difference + side-to-move tempo (0.38 steps)
    s = 100000 * diff + 40000

    # 2. Distance-dependent wall value (Texel curve)
    tot_d = dMe + dOp
    wv = _WALL_VAL[tot_d] if tot_d < 24 else 180000
    s += wv * (wMe - wOp)

    # 3. Wall-exhaustion & race bonuses
    if wMe == 0 and wOp == 0:
        s += 280000 if dMe <= dOp else -280000
        if diff >= 2:
            s += 150000
        elif diff <= -2:
            s -= 150000
    elif wMe == 0:
        s -= 55000
        if diff <= -2:
            s -= 100000
    elif wOp == 0:
        s += 55000
        if diff >= 2:
            s += 100000

    # 4. Positional tie-breakers (edge avoidance, progress, center control)
    mr, mc = divmod(me, 9)
    or_, oc = divmod(op, 9)
    if mc == 0 or mc == 8:
        s -= 8000
    if oc == 0 or oc == 8:
        s += 8000
    prog_me = (8 - mr) if gMe == 0 else mr
    prog_op = (8 - or_) if gOp == 0 else or_
    s += 2500 * (prog_me - prog_op)
    s -= 1500 * (abs(mc - 4) - abs(oc - 4))
    return s


# ----------------------------------------------------------------------------
# Search engine
# ----------------------------------------------------------------------------
class Engine:
    def __init__(self):
        self.tt = {}
        self.wcache = {}
        self.xcache = {}
        self.pcache = {}
        self.dcache = {}
        self.rcache = {}
        self.last_wall = None
        self.killer1 = [-1] * 64
        self.killer2 = [-1] * 64
        self.hist = [[0] * 128, [0] * 128]
        self.path_keys = [0] * 64
        self.pos = [0, 0]
        self.barr = [10, 10]
        self.goals = [0, 8]
        self.mD = R0_7
        self.mU = R1_8
        self.mR = C0_7
        self.mL = C1_8
        self.W = 0
        self.Wm = 0
        self.zob = 0
        self.zob_m = 0
        self.nodes = 0
        self.aborted = False
        self.deadline = 0.0
        self.node_limit = 0
        self.ext_ply = 0
        self.horizon = 500
        self.root_W = -1
        self.root_race = None
        self.final_phase = False
        self.ptc = {}
        self.p = dict(_DEFAULTS, **PARAMS)
        self._ws_i = 40000
        self._ws2_i = 75000

    def clear(self):
        self.tt.clear()
        self.wcache.clear()
        self.xcache.clear()
        self.pcache.clear()
        self.dcache.clear()
        self.rcache.clear()
        self.last_wall = None
        self.hist = [[0] * 128, [0] * 128]

    def _sync_params(self):
        p = self.p = dict(_DEFAULTS, **PARAMS)
        self._ws_i = int(round(p["WS"] * SCALE))
        self._ws2_i = int(round(max(p["WS"] * 1.85, 75.0) * SCALE))

    # --- O(1) incremental board & cached (L, F) field helpers ---------------
    def toggle(self, idx):
        if idx < 64:
            self.mD ^= WM_D[idx]
            self.mU ^= WM_U[idx]
        else:
            self.mR ^= WM_R[idx]
            self.mL ^= WM_L[idx]
        self.W ^= 1 << idx
        self.Wm ^= 1 << MIR_WALL[idx]
        self.zob ^= ZW[idx]
        self.zob_m ^= ZWM[idx]

    def get_field(self, g, W, mD, mU, mR, mL):
        """Return cached (L, F) for (W, g):
        L[k] = bitmask of cells at distance <= k; F[u] = distance of cell u (999 if cut)."""
        dk = (W << 1) | (1 if g else 0)
        ent = self.dcache.get(dk)
        if ent is not None:
            return ent
        seen = front = ROW[g]
        L = [seen]
        F = [999] * 81
        base = g * 9
        F[base] = F[base + 1] = F[base + 2] = F[base + 3] = F[base + 4] = 0
        F[base + 5] = F[base + 6] = F[base + 7] = F[base + 8] = 0
        d = 0
        while True:
            nxt = (((front & mD) << 9) | ((front & mU) >> 9)
                   | ((front & mR) << 1) | ((front & mL) >> 1)) & ~seen
            if not nxt:
                break
            d += 1
            seen |= nxt
            L.append(seen)
            b = nxt
            while b:
                low = b & -b
                b ^= low
                F[low.bit_length() - 1] = d
            front = nxt
        ent = (L, F)
        if len(self.dcache) > DC_MAX:
            self.dcache.clear()
        self.dcache[dk] = ent
        return ent

    def get_race_table(self, W, mD, mU, mR, mL):
        tb = self.rcache.get(W)
        if tb is None:
            if len(self.rcache) >= RC_MAX:
                self.rcache.clear()
            tb = _solve_layout(mD, mU, mR, mL)
            self.rcache[W] = tb
        return tb

    def race_lookup(self, tb, s):
        """Lookup canonical RaceTable for internal side s to move."""
        if self.goals[0] == 0:
            return tb.lookup(self.pos[0], self.pos[1], s)
        return tb.lookup(self.pos[1], self.pos[0], 1 - s)

    def one_path_masks(self, pos, F, mD, mU, mR, mL):
        D = F[pos]
        if D <= 0 or D >= 999:
            return 0, 0
        pD = pR = 0
        u = pos
        for k in range(D - 1, -1, -1):
            if ((mD >> u) & 1) and F[u + 9] == k:
                pD |= 1 << u
                u += 9
            elif ((mU >> u) & 1) and F[u - 9] == k:
                u -= 9
                pD |= 1 << u
            elif ((mR >> u) & 1) and F[u + 1] == k:
                pR |= 1 << u
                u += 1
            else:
                u -= 1
                pR |= 1 << u
        return pD, pR

    def critical_wall_mask(self, pos, g, W, mD, mU, mR, mL, tl, LF=None):
        L, F = self.get_field(g, W, mD, mU, mR, mL) if LF is None else LF
        D = F[pos]
        if D <= 0 or D >= 999:
            return 0
        steps = tl if tl < D else D
        cur = 1 << pos
        dm = rm = 0
        for k in range(steps):
            target = L[D - k - 1]
            eD = cur & mD & (target >> 9)
            eU = (cur & mU & (target << 9)) >> 9
            eR = cur & mR & (target >> 1)
            eL = (cur & mL & (target << 1)) >> 1
            dm |= eD | eU
            rm |= eR | eL
            cur = (eD << 9) | eU | (eR << 1) | eL
        wm = 0
        edw = EDGE_D_WMASK
        erw = EDGE_R_WMASK
        while dm:
            low = dm & -dm
            dm ^= low
            wm |= edw[low.bit_length() - 1]
        while rm:
            low = rm & -rm
            rm ^= low
            wm |= erw[low.bit_length() - 1]
        return wm & ~W

    def route_pressure(self, pos, F, mD, mU, mR, mL):
        """Discounted shortest-path flow pressure on every wall slot (root setup ranking)."""
        D = F[pos]
        pres = [0.0] * 128
        if D <= 0 or D >= 999:
            return pres
        frontier = {pos: 1.0}
        for ply in range(D):
            nxt = {}
            disc = 1.0 / (1.0 + 0.18 * ply)
            for u, wt in frontier.items():
                du = F[u] - 1
                exits = []
                if ((mD >> u) & 1) and F[u + 9] == du:
                    exits.append(u + 9)
                if ((mU >> u) & 1) and F[u - 9] == du:
                    exits.append(u - 9)
                if ((mR >> u) & 1) and F[u + 1] == du:
                    exits.append(u + 1)
                if ((mL >> u) & 1) and F[u - 1] == du:
                    exits.append(u - 1)
                if not exits:
                    continue
                part = wt / len(exits)
                hit = part * disc
                for v in exits:
                    nxt[v] = nxt.get(v, 0.0) + part
                    a = u if u < v else v
                    r, c = divmod(a, 9)
                    if v - u == 9 or u - v == 9:
                        if c < 8:
                            pres[r * 8 + c] += hit
                        if c > 0:
                            pres[r * 8 + c - 1] += hit
                    else:
                        if r < 8:
                            pres[64 + r * 8 + c] += hit
                        if r > 0:
                            pres[64 + (r - 1) * 8 + c] += hit
            frontier = nxt
        return pres

    def plug_threat(self, x, y, Fx, g_row, mD, mU, mR, mL):
        """True if pawn at y can reach a cut cell of x's route no later than x."""
        d = Fx[x]
        if d <= 1 or d >= 999:
            return False
        path = []
        c = x
        k = 0
        while Fx[c] > 1:
            fc = Fx[c] - 1
            if ((mD >> c) & 1) and Fx[c + 9] == fc:
                c += 9
            elif ((mU >> c) & 1) and Fx[c - 9] == fc:
                c -= 9
            elif ((mR >> c) & 1) and Fx[c + 1] == fc:
                c += 1
            elif ((mL >> c) & 1) and Fx[c - 1] == fc:
                c -= 1
            else:
                return False
            k += 1
            path.append((c, k))
        if not path:
            return False
        v = 1 << y
        dy = 0
        todo = path
        while todo:
            rest = []
            for cell, dist_x in todo:
                if (v >> cell) & 1:
                    if is_plugged(x, cell, g_row, mD, mU, mR, mL):
                        return True
                elif dy < dist_x:
                    rest.append((cell, dist_x))
            if not rest:
                return False
            nv = v | ((v & mD) << 9) | ((v & mU) >> 9) | ((v & mR) << 1) | ((v & mL) >> 1)
            if nv == v:
                return False
            v = nv
            dy += 1
            todo = rest
        return False

    # --- 1-wall & 2-wall trap potential (mirror-canonical + ring-stop BFS) --
    def potential(self, a, allow_k2=True):
        n = self.barr[a]
        ks = self.p["KS"] if allow_k2 else 1
        if n > ks:
            n = ks
        if n <= 0 or self.W == 0:
            return 0
        v = 1 - a
        pv = self.pos[v]
        gv = self.goals[v]
        W = self.W
        Wm = self.Wm
        k2 = 1 if n >= 2 else 0
        mpv = MIR_CELL[pv]
        if W < Wm or (W == Wm and pv <= mpv):
            ck = (W << 9) | (pv << 2) | (a << 1) | k2
        else:
            ck = (Wm << 9) | (mpv << 2) | (a << 1) | k2
        r = self.pcache.get(ck)
        if r is not None:
            return r

        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        LV, FV = self.get_field(gv, W, mD, mU, mR, mL)
        d0 = FV[pv]
        if d0 <= 1 or d0 >= 999:
            self.pcache[ck] = 0
            return 0

        pa = self.pos[a]
        ga = self.goals[a]
        LA = FA = None
        paD = paR = 0
        B = [1 << pv]

        wm = self.critical_wall_mask(pv, gv, W, mD, mU, mR, mL, 8, (LV, FV))
        bd1 = d0
        bi1 = -1
        best_fork_w = -1
        best_fork_sc = 0
        skipped_illegal = False

        while wm:
            low = wm & -wm
            wm ^= low
            idx = low.bit_length() - 1
            if W & CONF[idx]:
                continue
            if idx < 64:
                wd = WM_D[idx]
                nmD, nmU, nmR, nmL = mD ^ wd, mU ^ WM_U[idx], mR, mL
            else:
                wr = WM_R[idx]
                nmD, nmU, nmR, nmL = mD, mU, mR ^ wr, mL ^ WM_L[idx]

            if wall_changes_field(FV, LV, idx, nmD, nmU, nmR, nmL):
                d = wdist_ring(pv, idx, FV, LV, nmD, nmU, nmR, nmL, B, mD, mU, mR, mL)
                if d >= 999:
                    continue
            else:
                d = d0

            if d > bd1:
                if two_contacts(idx, W):
                    if FA is None:
                        LA, FA = self.get_field(ga, W, mD, mU, mR, mL)
                        paD, paR = self.one_path_masks(pa, FA, mD, mU, mR, mL)
                    hits_a = bool(WM_D[idx] & paD) if idx < 64 else bool(WM_R[idx] & paR)
                    if hits_a and wall_changes_field(FA, LA, idx, nmD, nmU, nmR, nmL):
                        if wdist_ring(pa, idx, FA, LA, nmD, nmU, nmR, nmL) >= 999:
                            skipped_illegal = True
                            continue
                bd1 = d
                bi1 = idx
            elif k2 and bi1 < 0 and d == d0:
                tc = _popcount(W & TOUCH_ALL[idx]) + (1 if HAS_BORDER[idx] else 0)
                if tc > best_fork_sc:
                    if two_contacts(idx, W):
                        if FA is None:
                            LA, FA = self.get_field(ga, W, mD, mU, mR, mL)
                            paD, paR = self.one_path_masks(pa, FA, mD, mU, mR, mL)
                        hits_a = bool(WM_D[idx] & paD) if idx < 64 else bool(WM_R[idx] & paR)
                        if hits_a and wall_changes_field(FA, LA, idx, nmD, nmU, nmR, nmL):
                            if wdist_ring(pa, idx, FA, LA, nmD, nmU, nmR, nmL) >= 999:
                                skipped_illegal = True
                                continue
                    best_fork_sc = tc
                    best_fork_w = idx

        best = bd1 - d0 - 1
        if best < 0:
            best = 0

        if k2:
            first = bi1 if bi1 >= 0 else best_fork_w
            if first >= 0:
                self.toggle(first)
                cD, cU, cR, cL, cW = self.mD, self.mU, self.mR, self.mL, self.W
                LV2, FV2 = self.get_field(gv, cW, cD, cU, cR, cL)
                wm2 = self.critical_wall_mask(pv, gv, cW, cD, cU, cR, cL, 7, (LV2, FV2))
                B2 = [1 << pv]
                bd2 = d0 + best + 2
                LA2 = FA2 = None
                while wm2:
                    low2 = wm2 & -wm2
                    wm2 ^= low2
                    idx2 = low2.bit_length() - 1
                    if cW & CONF[idx2]:
                        continue
                    if idx2 < 64:
                        nmD, nmU, nmR, nmL = cD ^ WM_D[idx2], cU ^ WM_U[idx2], cR, cL
                    else:
                        nmD, nmU, nmR, nmL = cD, cU, cR ^ WM_R[idx2], cL ^ WM_L[idx2]
                    if not wall_changes_field(FV2, LV2, idx2, nmD, nmU, nmR, nmL):
                        continue
                    d2 = wdist_ring(pv, idx2, FV2, LV2, nmD, nmU, nmR, nmL, B2, cD, cU, cR, cL)
                    if d2 >= 999 or d2 <= bd2:
                        continue
                    if two_contacts(idx2, cW):
                        if FA2 is None:
                            LA2, FA2 = self.get_field(ga, cW, cD, cU, cR, cL)
                        if wall_changes_field(FA2, LA2, idx2, nmD, nmU, nmR, nmL):
                            if wdist_ring(pa, idx2, FA2, LA2, nmD, nmU, nmR, nmL) >= 999:
                                skipped_illegal = True
                                continue
                    bd2 = d2
                    best = d2 - d0 - 2
                self.toggle(first)

        if not skipped_illegal:
            if len(self.pcache) > PC_MAX:
                self.pcache.clear()
            self.pcache[ck] = best
        return best

    # --- Exact asymmetric lazy leaf evaluation ------------------------------
    def leaf_eval(self, s, dS, dO, wS, wO, me, op, gS, gO, alpha, beta, FS=None, allow_k2=True):
        """Evaluate leaf for side s with jump-awareness and exact 1-side lazy potential."""
        # Jump-aware bonus when pawns are adjacent and s can leap closer
        eff_dS = dS
        if abs(me // 9 - op // 9) + abs((me % 9) - (op % 9)) == 1 and dS >= 2:
            if FS is None:
                _, FS = self.get_field(gS, self.W, self.mD, self.mU, self.mR, self.mL)
            for dest in pawn_moves_m(me, op, self.mD, self.mU, self.mR, self.mL):
                if FS[dest] <= dS - 2:
                    eff_dS = dS - 1
                    break

        ev = evaluate_int(eff_dS, dO, wS, wO, me, op, gS, gO)
        ws = self._ws_i
        if not allow_k2 or not ws or self.W == 0 or (wS == 0 and wO == 0):
            return ev
        ws2 = self._ws2_i

        # Exact asymmetric lazy pruning: only compute the side that can cross the bound!
        if ev <= alpha:
            if wS == 0:
                return ev
            ps = self.potential(s, allow_k2)
            if ps:
                ev += (ws * ps) if ps <= 3 else (ws * 3 + ws2 * (ps - 3))
            if ev <= alpha or wO == 0:
                return ev
            po = self.potential(1 - s, allow_k2)
            if po:
                ev -= (ws * po) if po <= 3 else (ws * 3 + ws2 * (po - 3))
            return ev

        if ev >= beta:
            if wO == 0:
                return ev
            po = self.potential(1 - s, allow_k2)
            if po:
                ev -= (ws * po) if po <= 3 else (ws * 3 + ws2 * (po - 3))
            if ev >= beta or wS == 0:
                return ev
            ps = self.potential(s, allow_k2)
            if ps:
                ev += (ws * ps) if ps <= 3 else (ws * 3 + ws2 * (ps - 3))
            return ev

        if wS:
            ps = self.potential(s, allow_k2)
            if ps:
                ev += (ws * ps) if ps <= 3 else (ws * 3 + ws2 * (ps - 3))
        if wO:
            po = self.potential(1 - s, allow_k2)
            if po:
                ev -= (ws * po) if po <= 3 else (ws * 3 + ws2 * (po - 3))
        return ev

    # --- Wall candidate generators (O(1) changed() + ring-stop wdist) -------
    def scored_walls_and_funnels(self, s, dS, dO, tl, kmax, n_funnels=3, use_flow=False):
        o = 1 - s
        op = self.pos[o]
        me = self.pos[s]
        gO = self.goals[o]
        gS = self.goals[s]
        W = self.W
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        p = self.p
        WL = p["WL"]
        AW = p["AW"]
        PW = p["PW"]
        WT = p["WT"]
        orow, ocol = divmod(op, 9)

        LS, FS = self.get_field(gS, W, mD, mU, mR, mL)
        LO, FO = self.get_field(gO, W, mD, mU, mR, mL)
        pD, pR = self.one_path_masks(me, FS, mD, mU, mR, mL)
        BO = [1 << op]
        BS = [1 << me]
        flow_o = self.route_pressure(op, FO, mD, mU, mR, mL) if use_flow else None
        flow_s = self.route_pressure(me, FS, mD, mU, mR, mL) if use_flow else None

        wm = self.critical_wall_mask(op, gO, W, mD, mU, mR, mL, tl, (LO, FO))
        gains = []
        funnels = []

        while wm:
            low = wm & -wm
            wm ^= low
            idx = low.bit_length() - 1
            if W & CONF[idx]:
                continue
            if idx < 64:
                wd = WM_D[idx]
                nmD, nmU, nmR, nmL = mD ^ wd, mU ^ WM_U[idx], mR, mL
                hits_self = bool(wd & pD)
            else:
                wr = WM_R[idx]
                nmD, nmU, nmR, nmL = mD, mU, mR ^ wr, mL ^ WM_L[idx]
                hits_self = bool(wr & pR)

            if wall_changes_field(FO, LO, idx, nmD, nmU, nmR, nmL):
                nO = wdist_ring(op, idx, FO, LO, nmD, nmU, nmR, nmL, BO, mD, mU, mR, mL)
                if nO >= 999:
                    continue
            else:
                nO = dO
            do_gain = nO - dO

            if do_gain >= 1:
                if hits_self and wall_changes_field(FS, LS, idx, nmD, nmU, nmR, nmL):
                    nS = wdist_ring(me, idx, FS, LS, nmD, nmU, nmR, nmL, BS, mD, mU, mR, mL)
                    if nS >= 999:
                        continue
                else:
                    nS = dS
                sc = do_gain - WL * (nS - dS)
                if AW:
                    adj = _popcount(W & TOUCH_ALL[idx]) + (1 if HAS_BORDER[idx] else 0)
                    sc += AW * adj
                if PW:
                    sc -= PW * (abs(_WR[idx] - orow) + abs(_WC[idx] - ocol))
                if WT:
                    sc += WT * do_gain * do_gain
                if flow_o is not None:
                    sc += 0.35 * (flow_o[idx] - flow_s[idx])
                gains.append((sc, idx, nO, nS))
            elif n_funnels > 0 and dO > 1:
                t_cnt = _popcount(W & TOUCH_ALL[idx])
                b_cnt = 1 if HAS_BORDER[idx] else 0
                mdist = abs(_WR[idx] - orow) + abs(_WC[idx] - ocol)
                if flow_o is None and t_cnt == 0 and b_cnt == 0 and mdist > 2.5:
                    continue
                if hits_self and wall_changes_field(FS, LS, idx, nmD, nmU, nmR, nmL):
                    nS = wdist_ring(me, idx, FS, LS, nmD, nmU, nmR, nmL, BS, mD, mU, mR, mL)
                    if nS > dS:
                        continue
                else:
                    nS = dS
                fsc = 2.0 * t_cnt + 1.5 * b_cnt - 0.5 * mdist
                if flow_o is not None:
                    fsc += 4.5 * (flow_o[idx] - flow_s[idx])
                funnels.append((fsc, idx, nO, nS))

        gains.sort(reverse=True)
        if funnels:
            funnels.sort(reverse=True)
            fun_out = [(idx, nO, nS) for _, idx, nO, nS in funnels[:n_funnels]]
        else:
            fun_out = []
        return gains[:kmax], fun_out

    def find_trap_pairs(self, a, ts, max_n):
        v = 1 - a
        pv = self.pos[v]
        gv = self.goals[v]
        L0, F0 = self.get_field(gv, self.W, self.mD, self.mU, self.mR, self.mL)
        dv = F0[pv]
        if dv <= 1 or dv >= 999:
            return []
        pairs = []
        wm1 = self.critical_wall_mask(pv, gv, self.W, self.mD, self.mU, self.mR, self.mL, ts, (L0, F0))
        while wm1:
            low1 = wm1 & -wm1
            wm1 ^= low1
            x = low1.bit_length() - 1
            if self.W & CONF[x]:
                continue
            self.toggle(x)
            mD, mU, mR, mL, curW = self.mD, self.mU, self.mR, self.mL, self.W
            LA, FA = self.get_field(gv, curW, mD, mU, mR, mL)
            da = FA[pv]
            if da < 999:
                wm2 = self.critical_wall_mask(pv, gv, curW, mD, mU, mR, mL, ts, (LA, FA))
                B2 = [1 << pv]
                best_db = dv + 2
                best_y = -1
                while wm2:
                    low2 = wm2 & -wm2
                    wm2 ^= low2
                    y = low2.bit_length() - 1
                    if curW & CONF[y]:
                        continue
                    if y < 64:
                        nmD, nmU, nmR, nmL = mD ^ WM_D[y], mU ^ WM_U[y], mR, mL
                    else:
                        nmD, nmU, nmR, nmL = mD, mU, mR ^ WM_R[y], mL ^ WM_L[y]
                    if not wall_changes_field(FA, LA, y, nmD, nmU, nmR, nmL):
                        continue
                    db = wdist_ring(pv, y, FA, LA, nmD, nmU, nmR, nmL, B2, mD, mU, mR, mL)
                    if db < 999 and db > best_db:
                        best_db = db
                        best_y = y
                if best_y >= 0:
                    pairs.append((best_db - dv, da - dv, x, best_y))
            self.toggle(x)
        pairs.sort(key=lambda t: t[0], reverse=True)
        return pairs[:max_n]

    def chain_defense(self, s, dS, dO):
        o = 1 - s
        me = self.pos[s]
        op = self.pos[o]
        gS = self.goals[s]
        gO = self.goals[o]
        W = self.W
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        LO, FO = self.get_field(gO, W, mD, mU, mR, mL)
        poD, poR = self.one_path_masks(op, FO, mD, mU, mR, mL)
        LS, FS = self.get_field(gS, W, mD, mU, mR, mL)
        psD, psR = self.one_path_masks(me, FS, mD, mU, mR, mL)
        BS = [1 << me]

        cg = self.p["CG"]
        wm = self.critical_wall_mask(me, gS, W, mD, mU, mR, mL, self.p["TL"] + 2, (LS, FS))
        threats = []
        while wm:
            low = wm & -wm
            wm ^= low
            y = low.bit_length() - 1
            if W & CONF[y]:
                continue
            if not (HAS_BORDER[y] or (W & TOUCH_ALL[y])):
                continue
            if y < 64:
                nmD, nmU, nmR, nmL = mD ^ WM_D[y], mU ^ WM_U[y], mR, mL
                hits_op = bool(WM_D[y] & poD)
            else:
                nmD, nmU, nmR, nmL = mD, mU, mR ^ WM_R[y], mL ^ WM_L[y]
                hits_op = bool(WM_R[y] & poR)
            if not wall_changes_field(FS, LS, y, nmD, nmU, nmR, nmL):
                continue
            d = wdist_ring(me, y, FS, LS, nmD, nmU, nmR, nmL, BS, mD, mU, mR, mL)
            if 999 > d - dS >= cg:
                if (not two_contacts(y, W) or not hits_op
                        or not wall_changes_field(FO, LO, y, nmD, nmU, nmR, nmL)
                        or wdist_ring(op, y, FO, LO, nmD, nmU, nmR, nmL) < 999):
                    threats.append((d - dS, y))
        threats.sort(reverse=True)
        out = []
        seen = set()
        for _, y in threats[:self.p["CN"]]:
            for slot in (y,) + CONF_SLOTS[y]:
                if slot in seen or (W & CONF[slot]):
                    continue
                seen.add(slot)
                if slot < 64:
                    wd = WM_D[slot]
                    nmD, nmU, nmR, nmL = mD ^ wd, mU ^ WM_U[slot], mR, mL
                    hs = bool(wd & psD)
                    ho = bool(wd & poD)
                else:
                    wr = WM_R[slot]
                    nmD, nmU, nmR, nmL = mD, mU, mR ^ wr, mL ^ WM_L[slot]
                    hs = bool(wr & psR)
                    ho = bool(wr & poR)
                if hs and wall_changes_field(FS, LS, slot, nmD, nmU, nmR, nmL):
                    nS = wdist_ring(me, slot, FS, LS, nmD, nmU, nmR, nmL, BS, mD, mU, mR, mL)
                    if nS > dS:
                        continue
                else:
                    nS = dS
                if ho and wall_changes_field(FO, LO, slot, nmD, nmU, nmR, nmL):
                    nO = wdist_ring(op, slot, FO, LO, nmD, nmU, nmR, nmL)
                    if nO >= 999:
                        continue
                else:
                    nO = dO
                out.append((slot, nO, nS))
        return out

    def extra_walls(self, s, dS, dO, ts=None, cap=4):
        o = 1 - s
        me = self.pos[s]
        op = self.pos[o]
        gS = self.goals[s]
        gO = self.goals[o]
        W = self.W
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        LO, FO = self.get_field(gO, W, mD, mU, mR, mL)
        poD, poR = self.one_path_masks(op, FO, mD, mU, mR, mL)
        LS, FS = self.get_field(gS, W, mD, mU, mR, mL)
        psD, psR = self.one_path_masks(me, FS, mD, mU, mR, mL)
        BS = [1 << me]

        defense = {}
        for g, g1, a, b in self.find_trap_pairs(o, self.p["TS"] if ts is None else ts, 4):
            for cf in CONF_SLOTS[a]:
                if cf not in defense or defense[cf] < g:
                    defense[cf] = g
            gb = g - g1
            for cf in CONF_SLOTS[b]:
                if cf not in defense or defense[cf] < gb:
                    defense[cf] = gb
        out = []
        for slot, _ in sorted(defense.items(), key=lambda kv: kv[1], reverse=True)[:cap]:
            if W & CONF[slot]:
                continue
            if slot < 64:
                wd = WM_D[slot]
                nmD, nmU, nmR, nmL = mD ^ wd, mU ^ WM_U[slot], mR, mL
                hs = bool(wd & psD)
                ho = bool(wd & poD)
            else:
                wr = WM_R[slot]
                nmD, nmU, nmR, nmL = mD, mU, mR ^ wr, mL ^ WM_L[slot]
                hs = bool(wr & psR)
                ho = bool(wr & poR)
            if hs and wall_changes_field(FS, LS, slot, nmD, nmU, nmR, nmL):
                nS = wdist_ring(me, slot, FS, LS, nmD, nmU, nmR, nmL, BS, mD, mU, mR, mL)
                if nS > dS:
                    continue
            else:
                nS = dS
            if ho and wall_changes_field(FO, LO, slot, nmD, nmU, nmR, nmL):
                nO = wdist_ring(op, slot, FO, LO, nmD, nmU, nmR, nmL)
                if nO >= 999:
                    continue
            else:
                nO = dO
            out.append((slot, nO, nS))
        return out

    def offense_walls(self, s, dS, dO, ts=None):
        o = 1 - s
        me, op = self.pos[s], self.pos[o]
        gS, gO = self.goals[s], self.goals[o]
        W = self.W
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        LS, FS = self.get_field(gS, W, mD, mU, mR, mL)
        LO, FO = self.get_field(gO, W, mD, mU, mR, mL)
        psD, psR = self.one_path_masks(me, FS, mD, mU, mR, mL)
        out = []
        for _, _, x, _ in self.find_trap_pairs(s, self.p["TS"] if ts is None else ts, self.p["ON"]):
            if W & CONF[x]:
                continue
            if x < 64:
                wd = WM_D[x]
                nmD, nmU, nmR, nmL = mD ^ wd, mU ^ WM_U[x], mR, mL
                hs = bool(wd & psD)
            else:
                wr = WM_R[x]
                nmD, nmU, nmR, nmL = mD, mU, mR ^ wr, mL ^ WM_L[x]
                hs = bool(wr & psR)
            if hs and wall_changes_field(FS, LS, x, nmD, nmU, nmR, nmL):
                nS = wdist_ring(me, x, FS, LS, nmD, nmU, nmR, nmL)
                if nS > dS:
                    continue
            else:
                nS = dS
            if wall_changes_field(FO, LO, x, nmD, nmU, nmR, nmL):
                nO = wdist_ring(op, x, FO, LO, nmD, nmU, nmR, nmL)
                if nO >= 999:
                    continue
            else:
                nO = dO
            out.append((x, nO, nS))
        return out

    def root_threat_defense(self, dMe, dOp, allowed, seen, t_stop):
        """2-ply root defense: find legal walls that shrink opponent's strongest cut."""
        if self.barr[0] <= 0 or self.barr[1] <= 0:
            return []
        gains_op, _ = self.scored_walls_and_funnels(1, dOp, dMe, 99, 6, 0)
        if not gains_op:
            return []
        threat = max(nO - dMe - (nS - dOp) for _, _, nO, nS in gains_op)
        if threat < 2:
            return []
        W = self.W
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        # Candidate pool: walls conflicting with top threats or touching existing walls near me
        mr, mc = divmod(self.pos[0], 9)
        pool = set()
        for _, idx, _, _ in gains_op[:4]:
            pool.add(idx)
            pool.update(CONF_SLOTS[idx])
        for idx in range(128):
            if idx in seen or (W & CONF[idx]):
                continue
            if abs(_WR[idx] - mr) + abs(_WC[idx] - mc) <= 3.0:
                pool.add(idx)
        cands = []
        LS, FS = self.get_field(self.goals[0], W, mD, mU, mR, mL)
        LO, FO = self.get_field(self.goals[1], W, mD, mU, mR, mL)
        for idx in pool:
            if perf_counter() > t_stop:
                break
            if idx in seen or (W & CONF[idx]) or (allowed is not None and idx not in allowed):
                continue
            if idx < 64:
                nmD, nmU, nmR, nmL = mD ^ WM_D[idx], mU ^ WM_U[idx], mR, mL
            else:
                nmD, nmU, nmR, nmL = mD, mU, mR ^ WM_R[idx], mL ^ WM_L[idx]
            nS = wdist_ring(self.pos[0], idx, FS, LS, nmD, nmU, nmR, nmL) if wall_changes_field(FS, LS, idx, nmD, nmU, nmR, nmL) else dMe
            if nS >= 999 or nS > dMe + 1:
                continue
            nO = wdist_ring(self.pos[1], idx, FO, LO, nmD, nmU, nmR, nmL) if wall_changes_field(FO, LO, idx, nmD, nmU, nmR, nmL) else dOp
            if nO >= 999:
                continue
            self.toggle(idx)
            g2, _ = self.scored_walls_and_funnels(1, nO, nS, 10, 3, 0)
            self.toggle(idx)
            left = max((aO - nS - (aS - nO) for _, _, aO, aS in g2), default=0)
            ben = (threat - left) + (nO - dOp) - (nS - dMe)
            if ben >= 2:
                cands.append((ben, idx, nO, nS))
        cands.sort(reverse=True)
        return [(idx, nO, nS) for _, idx, nO, nS in cands[:4]]

    # --- PVS negamax alpha-beta with inline depth-1 frontier ----------------
    def search(self, s, dS, dO, depth, alpha, beta, ply, is_pv, wall_ply):
        self.nodes += 1
        if not (self.nodes & 31):
            if perf_counter() > self.deadline or (self.node_limit and self.nodes >= self.node_limit):
                self.aborted = True
        if self.aborted:
            return 0
        if ply >= self.horizon:
            return 0

        o = 1 - s
        pos = self.pos
        me = pos[s]
        op = pos[o]
        barr = self.barr
        wS = barr[s]
        wO = barr[o]
        gS = self.goals[s]
        gO = self.goals[o]
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL

        # Immediate 1-ply win check (incl. jumps from distance 2)
        moves = None
        if dS <= 2:
            moves = pawn_moves_m(me, op, mD, mU, mR, mL)
            for d in moves:
                if d // 9 == gS:
                    return BOT_WIN - ply

        # Exact retrograde race cutoffs (0-wall exact, or 1-sided 0-wall proven bound)
        W_cur = self.W
        if wS == 0 or wO == 0:
            tb = None
            if W_cur == self.root_W and self.root_race is not None:
                tb = self.root_race
            elif wS == 0 and wO == 0 and self.final_phase:
                tb = self.get_race_table(W_cur, mD, mU, mR, mL)
            if tb is not None:
                res = self.race_lookup(tb, s)
                left = self.horizon - ply
                if wS == 0 and wO == 0:
                    if res == 0 or abs(res) > left:
                        return 0
                    return (BOT_WIN - ply - res) if res > 0 else -(BOT_WIN - ply + res)
                if res > 0 and wS > 0 and res <= left:
                    return BOT_WIN - ply - res
                if res < 0 and wO == 0 and -res <= left:
                    return -(BOT_WIN - ply + res)

        # Sound exact 0-wall race resolution when tablebase is not loaded
        if wS == 0 and wO == 0:
            if dS <= dO - 3:
                return BOT_WIN - ply - (dS << 1)
            if dO <= dS - 3:
                return -(BOT_WIN - ply - (dO << 1))

        # Repetition check uses EXACT (non-mirrored) state hash
        z_t = ZT if s else 0
        zb_key = ZB[0][barr[0]] ^ ZB[1][barr[1]] ^ z_t
        exact_key = self.zob ^ zb_key
        pk = self.path_keys
        for i in range(ply - 2, wall_ply - 1, -2):
            if pk[i] == exact_key:
                return 0
        pk[ply] = exact_key

        # Leaf evaluation or dO == 1 threat extension
        if depth <= 0:
            if dO == 1 and ply < self.ext_ply:
                depth = 1
            else:
                return self.leaf_eval(s, dS, dO, wS, wO, me, op, gS, gO, alpha, beta, None, is_pv or ply <= 3)

        # --------------------------------------------------------------------
        # Upgrade 3: 2-stage Inline Frontier at depth == 1
        # (evaluate pawn moves first; if cutoff >= beta, skip all wall gen!)
        # --------------------------------------------------------------------
        if depth == 1 and dO > 2:
            if moves is None:
                moves = pawn_moves_m(me, op, mD, mU, mR, mL)
            LO, FO = self.get_field(gO, W_cur, mD, mU, mR, mL)
            LS, FS = self.get_field(gS, W_cur, mD, mU, mR, mL)
            best_frontier = -INF
            pm = [(FS[d], d) for d in moves]
            pm.sort()
            for nd, dest in pm:
                if nd >= 999:
                    continue
                if dest // 9 == gS:
                    return BOT_WIN - ply - 1
                pos[s] = dest
                v = -self.leaf_eval(o, dO, nd, wO, wS, op, dest, gO, gS, -beta, -alpha, FO, is_pv or ply <= 3)
                pos[s] = me
                if v > best_frontier:
                    best_frontier = v
                    if v > alpha:
                        alpha = v
                        if alpha >= beta:
                            return v
            if wS == 0:
                return best_frontier

        # Canonical horizontal-mirror Zobrist key for TT / wcache / xcache
        if self.zob <= self.zob_m:
            cz = self.zob
            mir = False
        else:
            cz = self.zob_m
            mir = True
        wkey = cz ^ z_t
        key = cz ^ zb_key

        ttmove = None
        orig_alpha = alpha
        ent = self.tt.get(key)
        if ent is not None:
            edepth, eflag, ev, ttmove = ent
            if ttmove is not None and mir:
                ttmove = MIR_MOVE[ttmove]
            if edepth >= depth and not is_pv:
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
        move_num = 0
        tried_wall = -1

        # 1. Try TT wall move FIRST (before pawn moves or wall generation)
        if ttmove is not None and ttmove >= 100 and wS > 0:
            idx = ttmove - 100
            if 0 <= idx < 128 and not (W_cur & CONF[idx]):
                if idx < 64:
                    nmD, nmU, nmR, nmL = mD ^ WM_D[idx], mU ^ WM_U[idx], mR, mL
                else:
                    nmD, nmU, nmR, nmL = mD, mU, mR ^ WM_R[idx], mL ^ WM_L[idx]
                LO, FO = self.get_field(gO, W_cur, mD, mU, mR, mL)
                LS, FS = self.get_field(gS, W_cur, mD, mU, mR, mL)
                nO = wdist_ring(op, idx, FO, LO, nmD, nmU, nmR, nmL) if wall_changes_field(FO, LO, idx, nmD, nmU, nmR, nmL) else dO
                if nO < 999 and (dO > 1 or nO >= 2):
                    nS = wdist_ring(me, idx, FS, LS, nmD, nmU, nmR, nmL) if wall_changes_field(FS, LS, idx, nmD, nmU, nmR, nmL) else dS
                    if nS < 999:
                        tried_wall = idx
                        self.toggle(idx)
                        barr[s] -= 1
                        v = -self.search(o, nO, nS, depth - 1, -beta, -alpha, ply + 1, is_pv, ply + 1)
                        barr[s] += 1
                        self.toggle(idx)
                        if self.aborted:
                            return 0
                        move_num = 1
                        best = v
                        bestmove = ttmove
                        if v > alpha:
                            alpha = v
                            if alpha >= beta:
                                if self.killer1[ply] != idx:
                                    self.killer2[ply] = self.killer1[ply]
                                    self.killer1[ply] = idx
                                h = self.hist[s]
                                h[idx] += depth * depth
                                if h[idx] > 1000000:
                                    for j in range(128):
                                        h[j] >>= 1
                                sv = best + ply if best > MATE_T else (best - ply if best < -MATE_T else best)
                                store_mv = MIR_MOVE[bestmove] if mir else bestmove
                                if ent is None or depth >= ent[0]:
                                    self.tt[key] = (depth, 1, sv, store_mv)
                                return best

        # 2. Pawn moves (O(1) cached distance layers + PVS)
        if moves is None:
            moves = pawn_moves_m(me, op, mD, mU, mR, mL)
        _, FS = self.get_field(gS, W_cur, mD, mU, mR, mL)
        pm = [(FS[d], d) for d in moves]
        pm.sort()
        if ttmove is not None and ttmove < 100:
            for i in range(len(pm)):
                if pm[i][1] == ttmove:
                    if i:
                        pm.insert(0, pm.pop(i))
                    break

        zp = ZP[s]
        zpm = ZPM[s]
        z_me = zp[me]
        zm_me = zpm[me]
        for nd, dest in pm:
            if nd >= 999:
                continue
            pos[s] = dest
            self.zob ^= z_me ^ zp[dest]
            self.zob_m ^= zm_me ^ zpm[dest]
            if move_num == 0:
                v = -self.search(o, dO, nd, depth - 1, -beta, -alpha, ply + 1, is_pv, wall_ply)
            else:
                v = -self.search(o, dO, nd, depth - 1, -alpha - 1, -alpha, ply + 1, False, wall_ply)
                if not self.aborted and v > alpha and v < beta:
                    v = -self.search(o, dO, nd, depth - 1, -beta, -alpha, ply + 1, True, wall_ply)
            self.zob ^= z_me ^ zp[dest]
            self.zob_m ^= zm_me ^ zpm[dest]
            pos[s] = me
            if self.aborted:
                return 0
            move_num += 1
            if v > best:
                best = v
                bestmove = dest
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break

        # 3. Wall moves
        if wS > 0 and alpha < beta:
            p = self.p
            kmax = p["KD"] if depth >= 4 else (p["K"] if depth >= 2 else p["K1"])
            if p["DK"] and barr[0] + barr[1] <= p["DT"]:
                kmax += p["DK"]

            full_dag = (ply <= 2)
            use_flow = (depth >= 3)
            ck_w = (wkey, 1 if full_dag else 0)
            cached = self.wcache.get(ck_w)
            if cached is None and not full_dag:
                cached = self.wcache.get((wkey, 1))
            if cached is None:
                kcap = max(p["K"], p["K1"], p["KD"]) + p["DK"]
                gain_all, funnels = self.scored_walls_and_funnels(
                    s, dS, dO, 99 if full_dag else p["TL"], kcap, 3 if dO > 4 else 0, use_flow=use_flow
                )
                if mir:
                    c_gains = [(sc, MIR_WALL[idx], nO, nS) for sc, idx, nO, nS in gain_all]
                    c_fun = [(MIR_WALL[idx], nO, nS) for idx, nO, nS in funnels]
                    self.wcache[ck_w] = (c_gains, c_fun)
                else:
                    self.wcache[ck_w] = (gain_all, funnels)
                lst = gain_all[:kmax]
            else:
                gain_all, funnels = cached
                if mir:
                    lst = [(sc, MIR_WALL[idx], nO, nS) for sc, idx, nO, nS in gain_all[:kmax]]
                    if funnels:
                        funnels = [(MIR_WALL[idx], nO, nS) for idx, nO, nS in funnels]
                else:
                    lst = gain_all[:kmax]

            k1 = self.killer1[ply]
            k2 = self.killer2[ply]
            h = self.hist[s]
            if len(lst) > 1:
                lst = sorted(
                    lst,
                    key=lambda item: (
                        2 if item[1] == k1 else (1 if item[1] == k2 else 0),
                        h[item[1]] if h[item[1]] > 8 else 0,
                        item[0],
                    ),
                    reverse=True,
                )

            seen = set()
            if tried_wall >= 0:
                seen.add(tried_wall)
            wall_i = 0
            opp_has_walls = (wO > 0)
            for _, idx, nO, nS in lst:
                if idx in seen:
                    continue
                if dO == 1 and nO <= 1:
                    continue
                seen.add(idx)
                self.toggle(idx)
                barr[s] -= 1
                do_lmr = (opp_has_walls and not is_pv and depth >= 3 and wall_i >= 3
                          and dO > 2 and (nO - dO) < 3 and idx != k1 and idx != k2)
                if move_num == 0:
                    v = -self.search(o, nO, nS, depth - 1, -beta, -alpha, ply + 1, is_pv, ply + 1)
                elif do_lmr:
                    red = 2 if (depth >= 5 and wall_i >= 6) else 1
                    v = -self.search(o, nO, nS, depth - 1 - red, -alpha - 1, -alpha, ply + 1, False, ply + 1)
                    if not self.aborted and v > alpha:
                        v = -self.search(o, nO, nS, depth - 1, -alpha - 1, -alpha, ply + 1, False, ply + 1)
                        if not self.aborted and v > alpha and v < beta:
                            v = -self.search(o, nO, nS, depth - 1, -beta, -alpha, ply + 1, True, ply + 1)
                else:
                    v = -self.search(o, nO, nS, depth - 1, -alpha - 1, -alpha, ply + 1, False, ply + 1)
                    if not self.aborted and v > alpha and v < beta:
                        v = -self.search(o, nO, nS, depth - 1, -beta, -alpha, ply + 1, True, ply + 1)
                barr[s] += 1
                self.toggle(idx)
                if self.aborted:
                    return 0
                move_num += 1
                wall_i += 1
                if v > best:
                    best = v
                    bestmove = 100 + idx
                    if v > alpha:
                        alpha = v
                        if alpha >= beta:
                            if self.killer1[ply] != idx:
                                self.killer2[ply] = self.killer1[ply]
                                self.killer1[ply] = idx
                            h[idx] += depth * depth
                            if h[idx] > 1000000:
                                for j in range(128):
                                    h[j] >>= 1
                            break

            # 4. Prophylactic, chain-defense, 2-wall offense, and funnel walls
            if dO > 1 and ply <= p["XP"] and depth >= 2 and alpha < beta:
                extra_list = []
                if ply <= p["XP"]:
                    ex_c = self.xcache.get(wkey)
                    if ex_c is None:
                        ex = self.extra_walls(s, dS, dO) if opp_has_walls else []
                        if p["CD"] and opp_has_walls:
                            ex = ex + self.chain_defense(s, dS, dO)
                        self.xcache[wkey] = [(MIR_WALL[idx], nO, nS) for idx, nO, nS in ex] if mir else ex
                    else:
                        ex = [(MIR_WALL[idx], nO, nS) for idx, nO, nS in ex_c] if mir else ex_c
                    extra_list = ex
                    if p["OT"] and depth >= p["OD"] and barr[s] >= 2:
                        ck = (wkey, 3)
                        of_c = self.xcache.get(ck)
                        if of_c is None:
                            of = self.offense_walls(s, dS, dO)
                            self.xcache[ck] = [(MIR_WALL[idx], nO, nS) for idx, nO, nS in of] if mir else of
                        else:
                            of = [(MIR_WALL[idx], nO, nS) for idx, nO, nS in of_c] if mir else of_c
                        if of:
                            extra_list = extra_list + of
                if depth >= 3 and barr[s] >= 2 and funnels:
                    extra_list = extra_list + (funnels if ply <= p["XP"] else funnels[:2])

                for idx, nO, nS in extra_list:
                    if idx in seen:
                        continue
                    seen.add(idx)
                    self.toggle(idx)
                    barr[s] -= 1
                    do_lmr = (opp_has_walls and not is_pv and depth >= 3 and wall_i >= 3
                              and idx != k1 and idx != k2)
                    if move_num == 0:
                        v = -self.search(o, nO, nS, depth - 1, -beta, -alpha, ply + 1, is_pv, ply + 1)
                    elif do_lmr:
                        v = -self.search(o, nO, nS, depth - 2, -alpha - 1, -alpha, ply + 1, False, ply + 1)
                        if not self.aborted and v > alpha:
                            v = -self.search(o, nO, nS, depth - 1, -alpha - 1, -alpha, ply + 1, False, ply + 1)
                            if not self.aborted and v > alpha and v < beta:
                                v = -self.search(o, nO, nS, depth - 1, -beta, -alpha, ply + 1, True, ply + 1)
                    else:
                        v = -self.search(o, nO, nS, depth - 1, -alpha - 1, -alpha, ply + 1, False, ply + 1)
                        if not self.aborted and v > alpha and v < beta:
                            v = -self.search(o, nO, nS, depth - 1, -beta, -alpha, ply + 1, True, ply + 1)
                    barr[s] += 1
                    self.toggle(idx)
                    if self.aborted:
                        return 0
                    move_num += 1
                    wall_i += 1
                    if v > best:
                        best = v
                        bestmove = 100 + idx
                        if v > alpha:
                            alpha = v
                            if alpha >= beta:
                                if self.killer1[ply] != idx:
                                    self.killer2[ply] = self.killer1[ply]
                                    self.killer1[ply] = idx
                                break

        if best == -INF:
            return self.leaf_eval(s, dS, dO, wS, wO, me, op, gS, gO, alpha, beta)

        flag = 2 if best <= orig_alpha else (1 if best >= beta else 0)
        sv = best + ply if best > MATE_T else (best - ply if best < -MATE_T else best)
        store_mv = MIR_MOVE[bestmove] if (mir and bestmove is not None) else bestmove
        if store_mv is None and ent is not None:
            store_mv = ent[3]
        if ent is None or depth >= ent[0] or flag == 0:
            self.tt[key] = (depth, flag, sv, store_mv)
        return best

    # --- root decision ------------------------------------------------------
    def decide(self, obs, t0):
        global LAST_INFO
        self._sync_params()
        p = self.p
        you = obs["you"]
        opp = obs["opponent"]
        me = you["position"][0] * 9 + you["position"][1]
        op = opp["position"][0] * 9 + opp["position"][1]
        self.pos = [me, op]
        self.goals = [you["goal_row"], opp["goal_row"]]
        self.barr = [you["walls_remaining"], opp["walls_remaining"]]

        self.mD = R0_7
        self.mU = R1_8
        self.mR = C0_7
        self.mL = C1_8
        self.W = self.Wm = self.zob = self.zob_m = 0
        h_walls = obs["walls"]["horizontal"]
        v_walls = obs["walls"]["vertical"]
        for r, c in h_walls:
            self.toggle(r * 8 + c)
        for r, c in v_walls:
            self.toggle(64 + r * 8 + c)
        wall_cnt = len(h_walls) + len(v_walls)
        self.zob ^= ZP[0][me] ^ ZP[1][op]
        self.zob_m ^= ZPM[0][me] ^ ZPM[1][op]
        zob_base = self.zob
        zob_m_base = self.zob_m

        self.nodes = 0
        self.aborted = False
        self.deadline = t0 + TIME_SOFT
        self.node_limit = NODE_LIMIT
        self.killer1 = [-1] * 64
        self.killer2 = [-1] * 64
        self.horizon = 500 - obs.get("turn", 0)
        self.root_W = self.W
        for s_i in (0, 1):
            hs = self.hist[s_i]
            for j in range(128):
                hs[j] >>= 1

        if len(self.tt) > TT_MAX:
            self.tt.clear()
        if len(self.wcache) > WC_MAX:
            self.wcache.clear()
        if len(self.xcache) > EX_MAX:
            self.xcache.clear()
        if len(self.dcache) > DC_MAX:
            self.dcache.clear()

        gM = self.goals[0]
        gO = self.goals[1]
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL

        legal = obs.get("legal_moves")
        if legal:
            cells = [mv[0] * 9 + mv[1] for mv in legal]
        else:
            cells = pawn_moves_m(me, op, mD, mU, mR, mL)

        # 0. Anti-camping gate-tiling breaker (defeats perimeter wall traps)
        camp_wall = _camp_poison(obs)
        if camp_wall is not None:
            _camp_note({"type": "wall", "orientation": "V" if camp_wall >= 64 else "H",
                        "row": (camp_wall - 64 if camp_wall >= 64 else camp_wall) // 8,
                        "col": (camp_wall - 64 if camp_wall >= 64 else camp_wall) % 8})
            LAST_INFO = {"score": 0.0, "depth": 0, "nodes": 0, "mode": "anti_camp"}
            rc = camp_wall - 64 if camp_wall >= 64 else camp_wall
            return {"type": "wall", "orientation": "V" if camp_wall >= 64 else "H",
                    "row": rc // 8, "col": rc % 8}

        # 1. Immediate 1-ply win
        for c in cells:
            if c // 9 == gM:
                _note_pos(obs, me, wall_cnt)
                LAST_INFO = {"score": BOT_WIN / SCALE, "depth": 0, "nodes": 0, "root": []}
                return {"type": "move", "to": [c // 9, c % 9]}

        # 2. Safe 6-ply straight-center opening book on empty board (0.000s)
        if self.W == 0 and self.barr[0] == 10 and self.barr[1] == 10:
            book_dest = -1
            if gM == 0:
                if me == 76 and op == 4:
                    book_dest = 67      # (8,4) -> (7,4)
                elif me == 67 and op == 13:
                    book_dest = 58      # (7,4) -> (6,4)
                elif me == 58 and op == 22:
                    book_dest = 49      # (6,4) -> (5,4)
            elif gM == 8:
                if me == 4 and (op == 76 or op == 67):
                    book_dest = 13      # (0,4) -> (1,4)
                elif me == 13 and op == 58:
                    book_dest = 22      # (1,4) -> (2,4)
                elif me == 22 and op == 49:
                    book_dest = 31      # (2,4) -> (3,4)
            if book_dest >= 0 and book_dest in cells:
                _note_pos(obs, me, wall_cnt)
                LAST_INFO = {"score": 0.0, "depth": 0, "nodes": 0, "root": []}
                return {"type": "move", "to": [book_dest // 9, book_dest % 9]}

        # Exact 0-wall retrograde tablebase solve at root
        zero_walls = (self.barr[0] == 0 and self.barr[1] == 0)
        self.final_phase = zero_walls or (self.barr[0] + self.barr[1] <= 1)
        self.root_race = None
        if zero_walls:
            self.root_race = self.get_race_table(self.W, mD, mU, mR, mL)
            turns_left = max(1, int(obs.get("max_turns", 500)) - int(obs.get("turn", 0)))

            def _tb_score(opp_res):
                if opp_res < 0:
                    plies = 1 - opp_res
                    return (BOT_WIN - plies) if plies <= turns_left else 0
                if opp_res > 0:
                    plies = 1 + opp_res
                    return (-BOT_WIN + plies) if plies <= turns_left else 0
                return 0

            best_tb_score = -INF
            best_tb_move = None
            for c in cells:
                if c // 9 == gM:
                    return {"type": "move", "to": [c // 9, c % 9]}
                opp_res = self.root_race.lookup(c, op, 1) if gM == 0 else self.root_race.lookup(op, c, 0)
                val = _tb_score(opp_res)
                if val > best_tb_score:
                    best_tb_score = val
                    best_tb_move = c
            opp_pass = self.root_race.lookup(me, op, 1) if gM == 0 else self.root_race.lookup(op, me, 0)
            pass_val = _tb_score(opp_pass)
            if pass_val > best_tb_score:
                LAST_INFO = {"score": pass_val, "depth": 0, "nodes": 0, "mode": "race_pass"}
                return {"type": "pass"}
            if best_tb_move is not None:
                LAST_INFO = {"score": best_tb_score, "depth": 0, "nodes": 0, "mode": "race_exact"}
                return {"type": "move", "to": [best_tb_move // 9, best_tb_move % 9]}

        LM, FM = self.get_field(gM, self.W, mD, mU, mR, mL)
        LO, FO = self.get_field(gO, self.W, mD, mU, mR, mL)
        dMe = FM[me]
        dOp = FO[op]

        # Plug-pass check: if we plug opponent's goal, pass can secure a draw!
        plugged = is_plugged(op, me, gO, mD, mU, mR, mL)

        # Seed root exact key for in-tree repetition detection
        self.path_keys[0] = self.zob ^ ZB[0][self.barr[0]] ^ ZB[1][self.barr[1]]

        kr_i = int(round(p["KR"] * SCALE))
        vd_i = int(round(p["VD"] * SCALE))
        wb_i = int(round(p["WB"] * SCALE))
        nm_i = int(round(p["NM"] * SCALE))
        side_i = 4000

        hist_cells = _history(obs, me, wall_cnt)
        root = []
        for c in cells:
            nd = FM[c]
            if nd >= 999:
                continue
            bonus = 0
            if c in hist_cells:
                bonus -= (kr_i * (4 - hist_cells.index(c))) // 4
            fwd = nd < dMe
            if fwd:
                bonus += vd_i
            elif nd == dMe:
                bonus += side_i
            cr, cc = divmod(c, 9)
            prog = (8 - cr) if gM == 0 else cr
            pri = -nd * 100 + prog * 3 - abs(cc - 4)
            root.append({"t": "m", "dest": c, "idx": -1, "dS": dOp, "dO": nd, "bonus": bonus,
                         "s": 0, "raw": 0, "ok": -INF, "ok_raw": -INF, "fwd": fwd, "pri": pri})

        if self.barr[0] > 0:
            allowed = None
            lw = obs.get("legal_walls")
            if lw is not None:
                allowed = set()
                for w in lw:
                    allowed.add((0 if w["orientation"] == "H" else 64) + w["row"] * 8 + w["col"])
            seen = set()
            gains, funnels = self.scored_walls_and_funnels(0, dMe, dOp, 99, 18, 4, use_flow=True)
            for gain, idx, nO, nS in gains:
                if allowed is not None and idx not in allowed:
                    continue
                if dOp == 1 and nO <= 1:
                    continue
                seen.add(idx)
                root.append({"t": "w", "dest": -1, "idx": idx, "dS": nO, "dO": nS, "bonus": wb_i,
                             "s": 0, "raw": 0, "ok": -INF, "ok_raw": -INF, "fwd": False, "pri": gain - 10000})

            # 2-ply root defense (shuts down opponent's biggest trap)
            def_walls = self.root_threat_defense(dMe, dOp, allowed, seen, t0 + 0.12)
            for idx, nO, nS in def_walls:
                if idx in seen or (allowed is not None and idx not in allowed):
                    continue
                seen.add(idx)
                root.append({"t": "w", "dest": -1, "idx": idx, "dS": nO, "dO": nS, "bonus": wb_i + 8000,
                             "s": 0, "raw": 0, "ok": -INF, "ok_raw": -INF, "fwd": False, "pri": 5000})

            if dOp > 1:
                rx = []
                if self.barr[1] > 0:
                    rx = self.extra_walls(0, dMe, dOp, ts=max(4, p["TS"]), cap=6)
                    if p["CD"]:
                        rx = rx + self.chain_defense(0, dMe, dOp)
                if p["OT"] and self.barr[0] >= 2:
                    rx = rx + self.offense_walls(0, dMe, dOp, ts=max(4, p["TS"]))
                if self.barr[0] >= 2 and funnels:
                    rx = rx + funnels
                for idx, nO, nS in rx:
                    if idx in seen or (allowed is not None and idx not in allowed):
                        continue
                    seen.add(idx)
                    root.append({"t": "w", "dest": -1, "idx": idx, "dS": nO, "dO": nS, "bonus": wb_i,
                                 "s": 0, "raw": 0, "ok": -INF, "ok_raw": -INF, "fwd": False, "pri": -20000})

        if not root:
            return _fallback(obs)
        root.sort(key=lambda r: r["pri"], reverse=True)
        if len(root) == 1:
            LAST_INFO = {"score": 0.0, "depth": 0, "nodes": 0, "root": []}
            return self._action(root[0], me, obs, wall_cnt)

        zp0 = ZP[0]
        zpm0 = ZPM[0]

        def eval_root_move(r, depth, a_raw, b_raw, is_pv_call):
            if r["t"] == "m":
                dest = r["dest"]
                self.pos[0] = dest
                self.zob = zob_base ^ zp0[me] ^ zp0[dest]
                self.zob_m = zob_m_base ^ zpm0[me] ^ zpm0[dest]
                sc = -self.search(1, r["dS"], r["dO"], depth - 1, -b_raw, -a_raw, 1, is_pv_call, 0)
                self.pos[0] = me
                self.zob = zob_base
                self.zob_m = zob_m_base
            else:
                self.toggle(r["idx"])
                self.barr[0] -= 1
                sc = -self.search(1, r["dS"], r["dO"], depth - 1, -b_raw, -a_raw, 1, is_pv_call, 1)
                self.barr[0] += 1
                self.toggle(r["idx"])
            return sc

        def eff_of(sc, bonus):
            return sc if (sc > MATE_T or sc < -MATE_T) else (sc + bonus)

        def pick(pool):
            best_ok = pool[0]["ok"]
            if pool[0]["ok_raw"] > MATE_T or pool[0]["ok_raw"] < -MATE_T:
                return pool[0]
            cand = [r for r in pool if r["ok"] >= best_ok - 500]
            if any(r["t"] == "m" and r["fwd"] for r in cand):
                cand = [r for r in cand if r["t"] == "w" or r["fwd"]]
            chosen = cand[0]
            if nm_i > 0 and not chosen["fwd"]:
                vorn = -INF
                for r in pool:
                    if r["t"] == "m" and r["fwd"] and r["ok_raw"] > -MATE_T and r["ok_raw"] > vorn:
                        vorn = r["ok_raw"]
                if vorn > -INF and chosen["ok_raw"] < vorn + nm_i:
                    for r in pool:
                        if r["t"] == "m" and r["fwd"]:
                            return r
            return chosen

        completed = 0
        last_iter = 0.0
        choice = None
        choice_raw = 0
        prev_best_eff = 0
        snap = []
        partial = False
        extended_time = False

        for depth in range(1, 40):
            now = perf_counter()
            deadline_check = self.deadline
            if depth > 1 and (now - t0) + p["TF"] * last_iter > (deadline_check - t0):
                break
            it0 = now
            self.ext_ply = depth + p["XT"]
            done = []

            # Move 0 (previous PV) with aspiration window for depth >= 4
            r0 = root[0]
            fail_low_r0 = False
            if depth >= 4 and abs(prev_best_eff) < MATE_T:
                delta = 45000
                lo_eff = prev_best_eff - delta
                hi_eff = prev_best_eff + delta
                while True:
                    a_raw = lo_eff - r0["bonus"]
                    b_raw = hi_eff - r0["bonus"]
                    sc0 = eval_root_move(r0, depth, a_raw, b_raw, True)
                    if self.aborted:
                        break
                    eff0 = eff_of(sc0, r0["bonus"])
                    if eff0 <= lo_eff:
                        fail_low_r0 = True
                        delta <<= 1
                        lo_eff = -INF if delta > 400000 else (prev_best_eff - delta)
                    elif eff0 >= hi_eff:
                        delta <<= 1
                        hi_eff = INF if delta > 400000 else (prev_best_eff + delta)
                    else:
                        break
            else:
                sc0 = eval_root_move(r0, depth, -INF, INF, True)
                eff0 = eff_of(sc0, r0["bonus"])

            if self.aborted:
                break

            # Adaptive time extension: if r0 fails low, extend time budget
            if fail_low_r0 and not extended_time:
                extended_time = True
                self.deadline = min(t0 + TIME_HARD, t0 + HARD_CAP)

            r0["s"] = eff0
            r0["raw"] = sc0
            done.append(r0)
            best_s = eff0

            # Remaining root moves with PVS
            for idx_r in range(1, len(root)):
                if perf_counter() > self.deadline:
                    self.aborted = True
                    break
                r = root[idx_r]
                bonus = r["bonus"]
                thresh = best_s if (best_s > MATE_T or best_s < -MATE_T) else (best_s - bonus)
                sc = eval_root_move(r, depth, thresh, thresh + 1, False)
                if self.aborted:
                    break
                eff = eff_of(sc, bonus)
                if eff > best_s:
                    sc = eval_root_move(r, depth, thresh, INF, True)
                    if self.aborted:
                        break
                    eff = eff_of(sc, bonus)
                r["s"] = eff
                r["raw"] = sc
                done.append(r)
                if eff > best_s:
                    best_s = eff
                    # Best move changed at deep depth -> extend time to verify
                    if depth >= 5 and not extended_time:
                        extended_time = True
                        self.deadline = min(t0 + TIME_HARD, t0 + HARD_CAP)

            if self.aborted:
                if p["PA"] and completed >= 1 and len(done) >= 2:
                    best_done = max(done, key=lambda x: x["s"])
                    if best_done is not r0 and best_done["s"] > r0["s"]:
                        for x in done:
                            x["ok"] = x["s"]
                            x["ok_raw"] = x["raw"]
                        done.sort(key=lambda x: x["ok"], reverse=True)
                        choice = pick(done)
                        choice_raw = choice["ok_raw"]
                        partial = True
                break

            completed = depth
            last_iter = perf_counter() - it0
            for r in root:
                r["ok"] = r["s"]
                r["ok_raw"] = r["raw"]
            root.sort(key=lambda r: r["ok"], reverse=True)
            choice = pick(root)
            choice_raw = choice["ok_raw"]
            prev_best_eff = root[0]["ok"]
            snap = [(r["ok"] / SCALE, r["t"], r["dest"] if r["t"] == "m" else r["idx"]) for r in root]
            if abs(root[0]["ok_raw"]) > MATE_T:
                break

        # Stand-off Zugzwang & Plug-Pass logic
        if plugged and choice_raw <= 0:
            LAST_INFO = {"score": 0.0, "depth": completed, "nodes": self.nodes, "mode": "plug_pass"}
            return {"type": "pass"}

        if self.barr[0] == 0 and self.barr[1] > 0 and dOp - dMe >= 3 and choice_raw <= 0:
            LAST_INFO = {"score": 0.0, "depth": completed, "nodes": self.nodes, "mode": "standoff_pass"}
            return {"type": "pass"}

        if completed == 0 or choice is None:
            return _fallback(obs)
        LAST_INFO = {"score": choice_raw / SCALE, "depth": completed, "nodes": self.nodes,
                     "partial": partial, "root": snap}
        return self._action(choice, me, obs, wall_cnt)

    def _action(self, r, me, obs, wall_cnt):
        _note_pos(obs, me, wall_cnt)
        if r["t"] == "m":
            d = r["dest"]
            return {"type": "move", "to": [int(d // 9), int(d % 9)]}
        idx = r["idx"]
        v = idx >= 64
        rc = idx - 64 if v else idx
        return {"type": "wall", "orientation": "V" if v else "H", "row": int(rc // 8), "col": int(rc % 8)}


# ----------------------------------------------------------------------------
# Per-game memory (oscillation penalty; auto-resets on wall placement)
# ----------------------------------------------------------------------------
_recent = []
_last_turn = [-1]
_last_walls = [-1]


def _history(obs, me, wall_cnt):
    t = obs.get("turn", 0)
    if _last_walls[0] != wall_cnt:
        del _recent[:]
        _last_walls[0] = wall_cnt
    if t != _last_turn[0]:
        _last_turn[0] = t
    return list(_recent)


def _note_pos(obs, me, wall_cnt):
    t = obs.get("turn", 0)
    if _last_walls[0] != wall_cnt:
        del _recent[:]
        _last_walls[0] = wall_cnt
    _recent.append(me)
    if len(_recent) > 6:
        _recent.pop(0)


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
    return {"type": "move", "to": [int(best[0]), int(best[1])]}


_ENGINE = Engine()



# ----------------------------------------------------------------------------
# Grandmaster Opening Book (851 positions with horizontal-mirror symmetry)
# ----------------------------------------------------------------------------
BOOK = {619761: 119, 639363: 121, 791580: 31, 791823: 49, 813603: 49, 948639: 40, 965820: 40, 966063: 31, 968240: 144, 968241: 120, 987843: 40, 1140060: 49, 1140303: 22, 1142480: 49, 1162083: 31, 1314300: 58, 1314543: 13, 1316720: 58, 1490960: 67, 29289039263961225094237932: 58, 146445196319806125465755080: 207, 615069824543185727155232884: 32, 615069824543185727155409544: 31, 615069824543185727155586204: 40, 615069824543185727155762864: 49, 59983952412592588990308247339: 23, 59983952412592588990308423515: 14, 240550879474913541688383679748: 23, 1200294118076394965533297212384: 22, 1260278070488987554523604299596: 21, 1275274058592135701771181056696: 20, 1275274058592135701875236607524: 132, 30711783635247405563037239304952: 126, 30711783635247405563037239464189: 118, 30711783635247405563037239638429: 40, 30771767587659998152027546763111: 33, 30771767587659998152027546939287: 24, 38389729544059256953796549175839: 229, 38389729544059257806219782178739: 67, 38389729544059257806219782331199: 49, 38389729544059257806219782333377: 245, 38389729544059257806219782352979: 58, 38389729544115122215216290583777: 58, 38389729544115122215216290762373: 67, 61423567270494811126074477999343: 119, 1996265936291081361597420515452102: 128, 3961820088946915317631803791951385: 32, 9858482546914417185734953620039074: 139, 15755204988834331646427093755938771: 32, 15755204988834331646853305372427979: 231, 15755204988834331650269657860851379: 33, 15755444924643982020625619089278863: 117, 17724838050254221902355382020261751: 100, 17724838079543261166316607113143759: 23, 17724838079543261166316607113165539: 24, 17724838079543261166529712921388231: 203, 17724838079543261166529712934109927: 233, 17724838079543261180168484661792631: 22, 19686253310193586965906870001125109: 33, 19686253310193586965906870001301769: 118, 19693931256102398817304288867481841: 24, 19693931256102398817304288969096409: 116, 19695850742579601780151978796300833: 234, 19695850742579601780151978796320677: 32, 19695850742579601780151978796494917: 33, 125800580016986371247597784564831756: 134, 628997798988697487695181421877728756: 21, 628997798988697487695181421877748116: 22, 2012727452319573970979208474775159307: 126, 2014693006472229804935242858051325595: 128, 2525737086162746633504182509849464451: 124, 2526228474700910591993191105668481519: 235, 2526228474700910592047746192579310351: 251, 2526228474700914167369921969096025723: 41, 2526228474700914167371626815561983831: 139, 16111678101103506185019402751813704970: 213, 16111678101103506185237623112463260914: 146, 18628048093257505935205294613755671527: 42, 18628048093257505935205294613755848187: 158, 257629113896905468285338684771099485693: 127, 257629113896905468285338684771099657755: 119, 257629129252797285909041466289718826231: 121, 257629129252797285909041466289719022251: 121, 257629190676364556403852592364196225415: 123, 257629190676364556403852592364196364807: 49, 257629190676364556403852592364196382231: 40, 257629190676364556403961702538017671795: 226, 257629190676364556403961702538017689219: 117, 257629190676364556403961809090921774559: 134, 257629436370633638383097096662105920167: 226, 257629436370633638383097203215010201527: 251, 257629436370633638383097203215010218951: 40, 257629436370633641958419378991526956103: 133, 258132372539444449896713430595479158215: 140, 259893754754493162675770988525647940655: 41, 259893754754493162675771840948880919819: 40, 290336011776557633432380766191866670823: 250, 322036472989563877881222069110447197803: 108, 322036472997061871932796142734235566551: 209, 322036472997061871932796142735048481091: 229, 322036472997061871932796995158281440431: 250, 324301033228719529747106512141655591939: 39, 324301033228719529747106512141655593875: 49, 324301033228719529747106512141655768115: 48, 515258227793810936570677369542198170630: 142, 515258227793810936570677369542198172808: 142, 515258227793810936570677369542198175228: 142, 515258227793810936570677369542198175229: 128, 515258227793810936570677369542198347048: 40, 515258227793810936570677369542198347290: 40, 515258227793810936570677369542198347291: 120, 515258243149702754194380151060817343705: 121, 515258243149702754194380151060817520122: 142, 515258243149702754194380151060817692184: 142, 515258258505594571818082932579436686664: 300, 515258258505594571818082932579436688842: 146, 515258258505594571818082932579436860663: 118, 515258258505594571818082932579436860904: 31, 515258258505594571818082932579436865018: 237, 515258258505594571818082932579437037080: 40, 515258258505594571818083145685245105396: 146, 515258258505594571818301152927079470304: 142, 515258266183540480629934323338746533108: 142, 515258304573270024689191277135294723287: 123, 515258550267539106668490336520114894015: 226, 515258550267539106668599553246840321191: 251, 515266090010421559906501507075302757380: 142, 516264591519970723556166973779585451544: 50, 517270955246130510541656578016972555800: 48, 517774137109210404034401380135666068964: 229, 517774137109210404034401380135666088324: 229, 517774137109210404034402232558899065068: 213, 517774137109210404034402232558899067004: 213, 517774137109210404034402232571906013528: 47, 517774137109210404037893758121180802508: 213, 517774137109210404037893758134187748548: 56, 517774137109210404037893758134187922788: 57, 517774137109210404037893758134187940212: 132, 517774137109210404037893758134187942148: 58, 517774137109210404093758167130696035732: 57, 517899932574980377466944367660369402204: 204, 517899932574980381042266543436911541348: 220, 520290046424609871498125390729133888168: 51, 520290046424609871498125390729133905592: 142, 531393748316319400065228302039602068986: 41, 531393748320068397202744156844412358404: 30, 644072784742263670713346711927747517554: 237, 644072784742263670713346711927747518038: 237, 644072784742263670713564932275389775086: 161, 644072784742263670713564932275389949084: 221, 644072784742263670713564932275389949326: 22, 644072784742263670713564932275390125018: 31, 644072784742263670713564932275390125502: 31, 644072784742263670713564935605168022112: 13, 644072784742263670713564935605168200708: 22, 644072784744606793854681833612601756254: 114, 644072784982668104992158671171134783780: 120, 644072785224478413155422545535058610760: 205, 644072785224478413155422545535109421300: 16, 644072800098155488337049706552174933185: 50, 644072800098155488392914115548683007389: 41, 644072800098155488392914967971915984133: 220, 644072800098155488392914969636805287461: 113, 644072815454047305960752274964986207828: 237, 644072815454047305960752274964986382068: 40, 644072815454047305960970495312628638874: 221, 644072815454047305962716261423547769986: 148, 644072815694451740239564234208373473792: 206, 644072815694451740239564234208475088360: 14, 644072823131993214772603665724295877855: 32, 644072823131993214772603665724295878096: 41, 644072823131993214772603665724295897699: 122, 644072823131993214772603665724295897940: 137, 644072823131993214772821886071938487496: 140, 644072823131993214772821886071938489916: 140, 644072861521722758831860619520844068033: 227, 644072861521722758831860619520844244450: 140, 644072861521722758831860619520844399088: 236, 644072861521722758831860619520844416512: 48, 644072861521722758831969730110887985624: 220, 644072861521722758831969731775777112272: 140, 644072861521722758831969942800473617577: 40, 644072861521722758831983581572201278481: 243, 644072861521723674128426682609612450809: 230, 644072865360695713237786314900499233132: 47, 644072865360695713237786368176951274712: 146, 644072945979127755762225917873250656864: 137, 644072945979127755762229327566182592240: 129, 644073107215991844386591071408906400911: 134, 644075242167227814601826799413854156936: 74, 644075242167315908752467733473818875532: 111, 644076715850568982381258780694299810928: 237, 644076715850568982381477001041942420328: 140, 644080646958874294049170849460852104304: 140, 644080646958874294049170849460852106724: 237, 644080646958874294049170849460852106725: 126, 644080646958874294051134832589635593676: 148, 644082612513026949883126883844128273013: 50, 644082612513026949938991292840636347217: 130, 644092440283790229053125276108151594072: 38, 644093423060866556970103293299789628210: 140, 644324452490752737512320350967056977316: 231, 644326848454747673122549734605204292616: 67, 644326848454747673122549734605204447012: 75, 644576289079071737879335873527599972639: 40, 644576289079071737879335873527600146879: 31, 644576289079071737879335873527600164303: 138, 646087477748735900518281954785797872750: 31, 646126788831789017253267051447828902713: 239, 646126788831789017254139932838399360969: 255, 648098278036632362714562082673844314700: 228, 648098278036632362714562082673844317120: 228, 648098278036632362714562508885460804392: 139, 648098278036632362715435390276031245224: 246, 648098278040381359852951245080941587344: 32, 648098278041318609109398004283914959468: 147, 648098400883766903704184334822799073624: 140, 648098400883766903704184334822799073867: 116, 648098400883766903704184334822799074108: 228, 648098400883766903705057642424986002212: 246, 648098400883766903816786460418002150400: 147, 648098402803253380907147182512626491976: 139, 649104603373062605752523551107699398304: 60, 649104603373062605752523551107699576900: 140, 649104603373069928012339541413972805568: 140, 652642923321571280434900982492906171831: 32, 664200097655188954482396176683654470288: 140, 664200222421809972674980850310819985569: 107, 664200222421809972674980850310820160051: 40, 664200222421809972674980850310820161986: 215, 664200222421809972674980850310820181589: 107, 664200222421809972674980850362847947181: 39, 664200222421809972674980850362847966541: 129, 664200222425558969700767887122714199345: 130, 664215946855031219346683680515967775254: 236, 664215946855031219346738235602878425250: 42, 664215946855031219346738235602878444610: 43, 664215946855031219346738235602878463970: 132, 664215946855031219346792790689789077886: 42, 664215946855031219346792790689789099666: 43, 664215946855031219346792790689789117090: 34, 664341742320801192719924436132551851738: 34, 665238035018161250029554041492519650585: 128, 676276439575204481578952661194421050893: 115, 676276440534947720180434085039334936365: 32, 676276462369106398308489221668325825602: 138, 676276464288592875511452069358153085444: 138, 676276464288592875511452069358153241776: 32, 676276500758835942367528061670135702986: 48, 676276500758835942367637067372164448200: 47, 676276500758835942381617019417715633145: 32, 676276500758835942381617019417715670413: 230, 676276504597808896773453703773338611124: 146, 676276750592290631208518934010198329500: 300, 676280355087682165917144336638329754320: 41, 676284286195987477584838185057239438296: 219, 676284286195987477584838185889683999552: 39, 676284286196104633741894030790055673516: 146, 676296079520903412588792611704538947424: 40, 676297062297979740505770628896176940664: 212, 676297062297979740505770628896176960024: 37, 676297062297979740505770628896176981804: 38, 676297062297979740505770628896177001164: 39, 676297064217466217708733476586004382490: 226, 676297064217466217708733583138908507014: 210, 676297064217466217708733583140534156754: 138, 676297064217466217708733583140534333414: 27, 676297064217466217708733583140534353258: 36, 676297064217466217708733583140534375038: 37, 676297069975925649317622019661990086240: 36, 676779682621915835860272863788829411928: 237, 676779682621915835860381869490857980724: 46, 676905478087685809233568070020531349152: 47, 676905478087685809233568070020531366576: 48, 676905478087685809233568070020531401424: 40, 676905478087685809233677284666145409600: 130, 676905478102681797336716217268108160440: 208, 676936926954128302576973834798563756828: 49, 676936926954128302576973834798563774252: 223, 676936926954128302576973848117676611172: 31, 676936926954128302576973848117676787348: 40, 676936926954128302576974274329292924224: 40, 676936927913871541178455258643477148136: 34, 676936927913871541178455258643477187824: 25, 676936927913871541178455258643477465640: 50, 676936927913871541178455258643477502908: 32, 676936928153807350828825614604705438668: 24, 678330428068902257994962080859054456753: 234, 678330428068902257994989358402509959377: 49, 678330428068902257994989358402510135553: 48, 678330428068902257994989358402510154913: 39, 678330428068902257994989358402510329153: 40, 680302040120880087239855080112118325568: 228, 680302040120880087463313142309767110952: 245, 680302040120880087519177551306275184672: 225, 680302040120880087519177604582727248012: 42, 680302040120880087519177604582727269792: 234, 680302040120880087519204882126182593800: 43, 681308242610175789288190886704086912828: 226, 681308242610175789288190993256991032996: 210, 681308242610175789288190993258616899084: 101, 681308242610183111548006877010359947412: 226, 681308242610183111548006877010359967256: 50, 681308242610183111548006877010360141496: 51, 681308242610234367366718915708802743668: 139, 681308242610234367366718915708802919844: 70, 681308242610234367366718915708802939204: 61, 681308242640175087754303278058417601384: 48, 681308242640175087754303278058417623164: 49, 681308242647673081805877351682205970132: 47, 681308246486646036211803047061860394712: 153, 684327364508522560217409880925059267694: 155, 684327372178384694192406055567422659628: 41, 684327372178384694192406055567422677052: 155, 684327496945005712384991155406204678636: 34, 684327496945005712384991168725317733134: 43, 684327496945005712384991168725317909794: 207, 684327496945005712384991168725521145244: 44, 684327496948754709410778205537212103726: 44, 684327496948754709410778205537212125506: 35, 684327496948754709410778205537313565854: 26, 684329360766667966854557633468249561710: 155, 694517092888708070277562702581910003278: 40, 696403736892302138018063512280041804280: 32, 696403859739436679007685764428996387028: 33, 696403859739436679007685764428996406388: 34, 696403859739436679007685764428996425748: 35, 696419586092144402882296461025444476213: 243, 696419586092144402896262563274571514309: 131, 696482483825029389582855663539408169361: 49, 696482483825029389582855663539408188721: 40, 697410062228790959134552583506996234840: 50, 697410062228790959134552583506996411500: 51, 697449536471885056901045514622011573505: 39, 697701127403425003647417915681358349305: 38, 697701127403425003647417915681358368665: 223, 1288145646263986429545207331448590944091: 117, 1288145646263986429545207331448590963935: 30, 1288145650102959383951133026828245584293: 224, 1288145650102959383951133026828245760711: 224, 1288145650102959383951133053466471791301: 133, 1288149500592832653094605492622046537189: 129, 1288165225026053899766253767688255671245: 47, 1288165225026053899766253767688255691089: 48, 1288228122758938886452955978126913689913: 125, 1288774873276067502867504047046454088795: 36, 1288774873276067502867504047046454091699: 40, 1289403604760659117682995058763205671597: 123, 1352552928577185751022467724659246287245: 39, 1352552928577185751022467724659246463663: 39, 1352552928577185751022481363430973930725: 123, 1352552928577185751022481363430973952505: 30, 1352552928584683746861812822130934546195: 138, 1352552928584683746861812822130934566039: 39, 1352553174271454833001725867728883468661: 240, 1352553174271454833003471630510024385175: 32, 1352553174271454833003471630510024424863: 34, 1352553174271454833003471630510024601765: 238, 1352636384010241581441268666511326435617: 226, 1352636384010241581443014535845371435273: 256, 1352636384010241695853324160693906974105: 48, 1352636384010241695853324160693907150281: 47, 1353139565873321589346068962812600660521: 36, 1353139565873321589346068962812600682301: 37, 1353139565873321589346068962812600702145: 46, 1360603838393962042745729656030031203823: 38, 2077144589276347252467947101281252777422: 238, 2077144589276347252468383541976537994550: 30, 2077144596954293161280234932735847647394: 31, 2077144596954293161280234932735847664818: 32, 2077144596954293161280234932735847684662: 33, 2576291177358784226912643801507535877554: 239, 2576291177358784226913517109109722805658: 235, 2576291179278270704116534511886460876162: 219, 2576291292527972859090414876002989380828: 155, 2576291302125405245106156764867860198762: 40, 2705105776535939459523987371908022545600: 148, 2705105857154371502044935396042040153287: 32, 2705146972554713189564997321141844210489: 124, 2705147463943255014653394324890799862561: 231, 2705147463943255014653397734583731797937: 115, 2705147464902998253254879158428645683409: 113, 2705147465142934062905249514389873971521: 51, 2705147465142934062905249514389874130273: 41, 2705147465142934062905249514389874147697: 42, 2705147484337798834934877991294651429525: 50, 2705147709637520435502839944235407495345: 61, 2721459183247092332668476676685377447852: 156, 2737309411934079688664328202432971144565: 138, 2737317197371377669063867470183938113172: 155, 2737325140206273889731302982570619055736: 230, 2737325140206273889731331964960540339808: 239, 2737325140206273889732204846351110778200: 223, 2737325140206273889732204859670223618992: 29, 2737325140206273889732204859670223793232: 38, 2737373292447790000279609346198134857464: 155, 2745360321743357984548245036332068155029: 41, 2745360321743357984548245036332068314023: 51, 2745360321743357984548245036332068355647: 255, 2747876232018500690599359821521530468136: 155, 2747876232018500747804514633945798389648: 51, 2747876232018500747804514633945798411428: 52, 2753447673040895948929315033133964297124: 20, 4770164100391806101674816960621493989844: 140, 4770164223234254396382205416755581183196: 215, 4770164223234254396382205416807608966212: 32, 4770164223234254396382205420137386753217: 224, 4770164223234254396382205420137387043616: 41, 4770164223234254396382205420137387217856: 42, 4802367739628919285210484299547659579836: 41, 4802367739628919285210484299547659754076: 42, 5411469672805415692227658519398694222485: 39, 5411469672805415692227658519398694263867: 41, 5475876951279642059298993190591468897025: 40, 5475876951279642059298993190591468916869: 41, 5475876951279642059298993190591468936713: 50, 5475876951279642059298993190591468958493: 137, 5479902406184281207240951607541017395117: 49, 8888204460155022291093554174098705834632: 29, 8888204460185014267299850468593859348834: 241, 8888204460192512261354916067779929491786: 212, 8888204460192512261354916067786432962738: 30, 8888204467870458170166767458545742654786: 29, 8888204510061670698368624280852109342020: 146, 8888208395619955037122161433753537255948: 47, 8888209374557765520240546866083307082034: 30, 8888209374557765520240546866083307103814: 21, 8888209374557765520240546866083307260630: 31, 8888209374557999832554658555884050312352: 22, 8888209374557999832554658555884050486592: 21, 8888209374557999832554658555884050656476: 32, 8888212291659849279181972745264793656386: 219, 8888212291659849279181972746097238195862: 241, 8888212291659849279181972746097238217642: 39, 8888212291659849279185464271659519948286: 30, 8888707645857221584192036216398750860942: 39, 9596684819452887219112646332998070636963: 106, 9596717005883883076207529059818672981503: 50, 9598716957234093231102456272246962597135: 29, 9598716957234093231102456272246962618915: 46, 9604735483094937027876567568705189268711: 300, 10949237421236914444654825284583180610972: 48, 10949237421236914444654825284583180630816: 49, 10949237421236914444654825284583180650660: 50, 10949237421236914444654825284583180672440: 51, 10949237422196657683256306708428094339628: 49, 10949237422196657683256306708428094359472: 50, 10949237422196657683256306708428094381252: 155, 10949253145670135691326473559649389865544: 139, 10949363216702684418024519959550572246316: 48, 10949363216702684418024519959550572266160: 163, 10965354965288692283094307227447583533376: 43, 10966597191831655719430847557344600383332: 20, 10967351968315288604442171056535898199088: 27, 16778599301178507605481717679430441168591: 233, 16778599301178507605928646590174233423543: 230, 17132336154792696240018985707827585198634: 47, 17809115756766129479070003034105093960955: 31, 17809115756766129479070003034105094139551: 40, 19211483613016263589573008969211056501158: 47, 21125603140758930693471688463657297435408: 155, 33494300715913110344617109817831328276736: 58, 33494300715913114005747017812984464911760: 67, 33494300715913114005747017812984465087936: 66, 34264691803829953840289605418388887931589: 125, 38388006079455088141479504785388607923481: 47, 38418942915769082509049528369154323870709: 43, 41885188659026674201576701406836960414373: 102, 42508824431308005153337421348255684070061: 232, 42508824431308005153344411218766111410837: 131, 42508887329040890140031004319030948085249: 38, 42508887329040890140031004319030948259489: 39, 42508887329040890140031004319030948416789: 116, 42508887329040890140031004319030948436149: 40, 43943878547119188544965522707236530521142: 48, 43943878547119188544965522707236530697318: 47, 43943878547119188544965522707236530699738: 39, 65953053157607799881046703301401265489435: 111, 76910357214046957164064602812609503089124: 50, 131906106315215599762093406602802530010651: 120, 131906106345927383397340812165839768680839: 118, 131906106353605329306152664409022311397567: 137, 131910131808509968454095495707362430253223: 130, 131910163257376410947438792257494848580627: 255, 164882632932409229246676015207299710613871: 122, 164882633055256363787665637459552720943447: 225, 164882652589870242285797406658577786526345: 139, 170293473589526086793224059638211295133967: 58, 170325049230984682271142934971956852916749: 58, 173130790131985598069665261153664770577419: 115, 174479317712992925348084733162915610040849: 57, 175848640419452821326994964812931638700646: 51, 175848640419452821326994964812931638703550: 41, 264343606378751267921389557362449468918426: 300, 264493647651284287515103512329549760658834: 159, 283022815675217065333572705611129266128280: 28, 329765265788098983357646109095996630330191: 113, 329765265788098983357646109095996630504431: 39, 329765265788098983357646109095996630681091: 30, 329765768970201999060789224254076552290199: 218, 329765768970201999060789224254076552309559: 40, 329765768970201999060789224254492774748343: 125, 329765769954898561865916148170498803749021: 232, 329765769954898561865916154989936695365765: 214, 329765769954898561865916154989962709297575: 107, 329765769954902310862941942026774603668167: 41, 330290666352040033055107338123453714673764: 51, 330446700808892087396150215630846969609596: 300, 330446700808892087396150215630846970178054: 38, 330446700812731060350556141326122568875388: 300, 334568640344388259429124150207139255308298: 46, 346253529403761148501316316114059105611203: 51, 346254033242381025358967878097034728951967: 233, 346254033242381025358967884916420592783517: 115, 346254033242381025358967891735858484400263: 107, 692507058316118762836039263924039289174335: 40, 693188690878283292363385015910522633563712: 26, 693188690878283292363385015910522633564196: 24, 703472418030217614789085151256261666545160: 22, 1055892923383246521770875681209876310748129: 32, 1055892923383246521770875681209876310785397: 42, 1055892923383246521770875681209876311140653: 152, 1055933185756119793414275483015520759603236: 219, 1057825141814256519952863454735235115914436: 247, 1057825644996120537095850289973308415886996: 156, 1057827154541708839527057891579695922418860: 138, 1057835205451518117822941808413595019253128: 41, 1057835205451518117822941808413595019272972: 130, 1057835213321923709515742401586405228608778: 14, 1057835236900384560316285104963727437620200: 223, 1057835236900384560316285104977046550635232: 42, 1057835236900384560316285104977046550654592: 43, 1057835236900384560316285104977046550676372: 44, 1057962007290607934372102539174860984390573: 104, 1057986159937497850739806907529924642221688: 48, 1057986159937497850739806908382347875220232: 136, 1057986167719096644390439343672205657226876: 40, 1057986167719096644390439344524628890225420: 49, 1057986167719098518888952238043034837498924: 153, 1057988172664950170313777887590822649428964: 49, 1057988172664950170313777887590822649450744: 50, 1057988204113816612807121184140955067817352: 51, 1057996768115797652795391539377982782604309: 107, 1058004306015013352016576043528983266945534: 42, 1064137087705315773634719048801950017042297: 53, 1064137087705315773634719048801950017059721: 34, 1064137087705315773634719048801950017064077: 52, 1066198087943921455780003559530848326720928: 51, 1066198087943921455780003559530848326722864: 239, 1066198089167721668051929027373626314791261: 61, 1066198103668354677026675207805914535914032: 237, 1066202113398826094927946390829188445578520: 52, 1123957359172621152126443366080081602452656: 163, 1123957359172621152126443366080081602470080: 247, 1140299165082367400130694336438986187179818: 300, 1187799029698462121532969087812678840202685: 246, 1187799029698462121533080816630671856174233: 51, 1187807080608271399828964733464570953184677: 41, 1187807080608271399828964733464570953204037: 50, 1187807080608271399828964733477916079587261: 106, 1187807080608271399828964733477916079761501: 113, 1187807080608271399828964733477916080111917: 105, 1187807080608511335638615103833877307838105: 103, 1187807080608511335638615103833877308012345: 106, 1187807080608513210137127997352283254933013: 50, 1319387135319805748752890350651994792734405: 238, 1319705177704924005228179207286547016051249: 36, 1319705177704924005228179207286547016227909: 214, 1319705177950618274310158451790870939285509: 37, 1319705177950618274310158451790870939287929: 45, 1319705177950618274310158451790870939462169: 36, 1319705177950619211559414898550073912816869: 45, 1319705177950619211559414898550073912991109: 36, 1319709194969381720656682457580436187110655: 39, 1319737371063399044506637425903417827012099: 110, 1321798380349769654222789421604601124011028: 50, 1385016763083249193360657418314356430646507: 109, 1385016763083249193360657418314356430823167: 209, 1401502883764109572452740931595090610933871: 206, 1401502883764109572452740931595090712589841: 49, 1401502883764109572452740931595090712768437: 58, 1401502883765065566694316619162685738792317: 46, 1401502883765065566694316619162685738832005: 38, 1401502883765065566694316619162685739147089: 54, 2110497701043449596193494505644840466169851: 13, 2111850253972026781944516973369499711144731: 123, 2115972320040071538519061636830135199695619: 133, 2127630039575018861843688029953135084229924: 300, 2129707840213578986891164797944259517468616: 31, 2129709184656465859783067514614051521006050: 48, 2638186533909160140494679328617250339993590: 68, 3339517388969285615245513833705731294992098: 42, 3431879449023814504872110237060547930095915: 26, 3438447001379196100727772144272794053029601: 44, 3438447001379196100727772144272794053048961: 33, 3438447001379196100727772144272794053051381: 43, 4220995673865369947600970076311103352353085: 38, 4220995673865369947600970076311103352359135: 45, 4221671945833936535932924694470613206503533: 159, 4223700507863472680395741645374024711098328: 106, 4223700633655100356085886824715927517391100: 68, 4254489702802828503235471243928110397162260: 18, 4254489702802828503235471243928110397338436: 27, 4254489702802828503235471243928110397338920: 27, 4254489702802828503235471243928110397515096: 36, 4254497753712637781531355153941895241544170: 37, 4287592653901531976816260614533916105646608: 42, 4287592653901531976816260614533916105823268: 51, 4563808174075988426801244006228777151014172: 47, 4563808174075988426801244006228777151188412: 48, 8442009432221891642279913227873975614544231: 249, 8442009432221891642280807058417919743551555: 141, 8475611529409627267420539780724319720502352: 73, 8784803576162887619188233017518458080371996: 47, 10552488505217247980967472528224202324887655: 263, 10552488505217367963516817345382795485562959: 262, 10552488505217367970839077161373101758813407: 14, 10552488505217847842458377902085024215668155: 13, 10552488505217877834434584198379519369221299: 107, 10552488505463575852513589229920629172933787: 14, 10552488505524999419784084041046703650313591: 108, 10552488505540362809595759317901846058046815: 15, 10552488505544201782550165243597225712883259: 16, 10557963375804801463239786031810556405187307: 108, 10563454504880464457656200798956296952291226: 14, 10684394930116622332563222101914664810499179: 50, 16883981608347596769547956045158723718399515: 119, 16883981608347596769547956045158723718573755: 144, 16883981608362952661365579747940242337393751: 226, 16883981608362952661365579747940242337744409: 40, 16883981608362952661365579748046795241496515: 49, 16883981608362952661365579748046795241518295: 121, 16883981608424376228636074559172869718878275: 58, 16883981608424376228636074559172869719056871: 242, 16883981608424376228636081542237313395581391: 115, 16883981608425335971874683023661158309466863: 143, 16884496866575390580484526722528265916111819: 142, 16884496866575390580484526722528265916129243: 31, 16884499508280171749928998311703825518099532: 111, 16884625681132339033218669391870651465436983: 140, 16884625681212987515930785537494305039552672: 39, 17148475255998881057063059557488273478109710: 10, 17148475255998881057063059557488273478266526: 18, 17148475255998881057063059557488273478482148: 47, 17148475255998881057063059557488273478658566: 38, 17148475255998881057063059557488273478697770: 48, 17193201959480006026996132237745448291916335: 48, 17235038763572318519008498546397631252004964: 50, 17422572630800290824344363314753838210630820: 161, 18203117655977934540043336596645104051328631: 66, 19160006644170044156296696261871848850304287: 239, 21105494910367130926268399915582496754564148: 56, 22160230893097325287608667571508812922900679: 40, 33767963216695193539095912090317447435830811: 120, 33767963216725905322731159495880484674500999: 118, 33767963216733583268639971347271243983997027: 116, 33767963216733583268639971347271243984193047: 40, 33767963216733583268639971347271243984214827: 49, 33767963216733583268639971348123667217043487: 130, 33767963216733583268640027212532663725627121: 69, 33767963216735502755117174310118933811434739: 49, 33767963216735502755117174310118933811458697: 237, 33767963216735502755117174528339294461014641: 129, 33767963232459935976363846176614360670364561: 253, 33767963232459935976378147574427640558609273: 135, 33767963248182449711136889966849576152125447: 123, 33767963248428143980218869211353874061820199: 113, 33767963248428383916028519581709835290267063: 222, 33767963248428383919689649489711647983390111: 238, 33767964238823662136165133064031877945852919: 56, 33767964238823662136165133064031877945870101: 57, 33784452502113064086135394739857228261982717: 133, 33784452753703995626082141112258287608758779: 55, 33800940765402466036105656415682578578132865: 56, 33800940765402466036105656415682578578309041: 133, 42209954020899703707505137518459846532885569: 228, 42209954020899703707505137518459846533236227: 40, 42209954020899703707505137518886474371639321: 211, 42209954020899703707505137518886474371656745: 49, 42209954020899703707505137518886477623552313: 108, 42209954020899711205499189092960101412117081: 50, 42209954020899711205499189092960101412136925: 244, 42209954020899711205499217025164599666350333: 151, 42209954020907381653413949369850605842932631: 137, 42209958046362286292561891328267555391310449: 116, 42209958046364205779039094291115245218904977: 58, 42210598093734382670137859761691398304282470: 47, 42212570647307945838064138092911773328109919: 46, 42212571148524254765301796881679508745672175: 46, 42276937590512906627253405083205085325629669: 110, 42276937590512936619229611815940275764402381: 250, 42276937590512936619231399477034823579277493: 41, 44320451722239395321646077333914673147669599: 23, 44320451722239395321646077333914673147689443: 24, 44320451722239395321646077333914673147709287: 25, 44320451722239395321646077333914673147726711: 26, 44320451722239395321646077333914673147746071: 17, 44320967013593057839976429984915543081140871: 55, 44325926592500002500329749696201627628438227: 110, 44325926592500032492305955992496122782013413: 135, 44325926592500032492305955992496122782030837: 48, 44452487649312687762886725094634015039474629: 64, 44452487649312687762886725094634015039492053: 45, 44454548682223863006633004312586621547253717: 55, 67536570506175129341862537745567170259498070: 129, 67536570506175189325814950338156160566607062: 163, 67536570506175249309767362930745150873713878: 163, 67536570521899562563109209393842236468671310: 163, 67536570521899563031733837617221837955445822: 221, 67536570521899622547061621986431226775778366: 131, 67536570584797355432048308579531491612472118: 23, 67536570584797355432048308579531491612491478: 127, 67536570588728463737359976491600258164785074: 14, 67536570588974159178003526294553995523939960: 300, 67536570647733478983828312635749638643294374: 22, 67544814653545345358048593903573271745606358: 24, 67711775065947623054583169209620492660259070: 39, 68593912601272941259657582908997450791270331: 37, 72371109643169720510282899668424716260328593: 47, 76011537962800014345612365707121995731089316: 54, 78253619610432066685178943747230523767084985: 63, 84419908041753339739557403928575137207118913: 226, 84419908041753339739557403928575137207469571: 40, 84419908041753339739557403928685019889495081: 49, 84419908041753339739557403928685019889516861: 128, 84420584318161963224594029239841142722498335: 250, 84420584318161963224595816900929030981042239: 32, 84420584318161963224595816900929030981062083: 33, 84420584318161963224595816900929030981081927: 42, 84420584318161963224595816900929030981103707: 51, 84420584318161963224595816900929030981125487: 52, 84684401877262849747547753486418010732467448: 17, 84684401877262850919109324044867014347747880: 23, 84684401877262850919109324044867014348139436: 35, 84684401877262850919109324044867014348158796: 26, 84948208743422825623644190527340241097295435: 61, 84948208743422825623644413984976227129593527: 139, 84948224845242444180236181818644025323281223: 60, 84949855846430664230924688548533893474828863: 50, 84958499064190677902536187495388733080181984: 27, 84958499064190677902536187495388733080203764: 28, 84958499064190677902536187495388733080356224: 28, 84958499064190677902536187495388733080360580: 28, 88640903451702455542567728764112233923461413: 112, 88640903451702575510472553949290214537636081: 263, 88640903451702575510472553949290214537655441: 50, 88640903451702575525117073581270827084274193: 51, 88640903451702575525117073581270827084294037: 236, 88640903451702575525117073690381000905775285: 110, 88640903451702605517093279986675496059309089: 252, 88649147827383110452001163739494855674039435: 58, 135072537194277719162096033352438515260615212: 35, 135073149063300917970863309740054343726930803: 42, 135082803110566697032494536829121745463971216: 49, 135240862597315777285665502990340283927704128: 148, 136127783340196933654776695689126214765991968: 16, 136261712929390411521663179480605645923081363: 51, 136261712929390411521663179480605698357176831: 43, 137201560706994356892271388539453326804766664: 159, 139567627078689936204014255033322420327278984: 18, 140416805628040294493346000303399548926619562: 30, 143524811054372706576135248704348900106870400: 49, 143524811054372706576135248704348900106887824: 48, 157234724458295544599069313258259341242570314: 102, 157234724458295544613713832890239953789032472: 102, 157234724458295544672291911418162403974876572: 59, 157234724458295544730869989946084854160723356: 67, 157234724458295544730869989946084854160900016: 76, 157234724458295544730869989946084854160921796: 79, 168839816083514357425023675573802453465077951: 154, 169367440508775219838716568832194276127709351: 67, 169408661297708075865716399445398407576839985: 4, 171510914741311366214489139221641197594378117: 10, 177281810913144979935422742652385034958357501: 122, 177281810913267827069963732274637183912940249: 229, 177549813814005211728810759642184929492469717: 27, 177809431312949018223490546854773637986424493: 66, 177817675948758359355040318358232048246865677: 1, 179919929517174330899584688404763806448969461: 14, 270146410839418702684269341657935621519054243: 41, 270146410839418702684269341657935621519095625: 131, 270146429100315100674747445739148190452778496: 10, 270146443105955672682439563918371482743125809: 226, 270146443105955672682439564136698383289857817: 230, 270146443105955672682439564138403229755597903: 33, 270146443105955672682439564138403229755639285: 32, 270146443105955672682439564138403229755774563: 42, 270146443105955672682439564138403229755953159: 235, 270146459648224497270977592927422211153700205: 160, 270154655096778250997185321242499130051164696: 49, 270154657109505703316759292221707604825392808: 161, 270674035327493440403747117463442568402878035: 43, 270836212791877667075603335986463618768077227: 107, 270844456923522371799585492611413105820336531: 160, 274375687734323018109027558371327045781919332: 39, 274639499946953449301222111293830684067052120: 39, 289171247110774442363126304821867144686074229: 54, 304176177639474335622813149699366913162659552: 232, 304612420140217565338681404702156764871688571: 241, 304612421146581291498468393683286564540547427: 39, 304612421146581291498468450420576951619315111: 32, 304616542206032234131268174382430664791805725: 41, 313032415899908773629542376063576373535151613: 103, 315123696541219541250608411432647024829461408: 70, 337680276239736737638582247060695740045505598: 221, 337680276239736737638582247060699069823757222: 114, 337680276239736797622534659653284730352612414: 130, 337680276239737217510201547801410992331420110: 21, 337680276239737217627357704857255892703094074: 30, 337680276271185694057004209246129357924512806: 23, 337680276271186173928623509986841280381386934: 159, 337680308474824931316632941236684596750346722: 18, 337680308946884210575342873291858477258851917: 53, 337680308946884210575342873291858477259204753: 43, 337680317516440413128362541913440040812753884: 49, 337682337306799896392489399993961979305295538: 21, 337683754264791639129389634501846721570840042: 18, 337688520387121170085802403523154870958594538: 33, 337688520387355347553177322043006678135340962: 13, 337688520411997869945105651761197799920935299: 48, 337688520537793215747174199762220348980069769: 27, 337688520537793215747174199762220348980244009: 36, 337688529444379349778512849034944924554900594: 27, 337690583542896090394951116402342499695118212: 235, 337690591593805899673247000373731485702604652: 50, 337722161181565097026381033569661605802140773: 61, 338207900680783699105087952739585561655992476: 25, 338867439247560206790788085636652390428215557: 104, 338867439247560207259412713860031991914813409: 106, 338867439247560208665286598530170796375136225: 101, 354563618807379469926645024945674179636667227: 208, 354564257879533774447168491819036815993012382: 140, 354564290084157708123157147427238594540574438: 157, 354564290334763943100298889079223840068553090: 262, 354564290334763943136910184667650641597498230: 47, 354564290334779298999438772597995664961146234: 49, 354564291341127669267408130900112207310554182: 17, 354564291341127669267408134384818383728712962: 29, 354564292068536171521775700712648876207472842: 13, 354564295398193003397842487730164769947019336: 35, 354564298118359028695892652833214714896444978: 20, 354564311478392489738166558322296581813613930: 44, 354566318881118837273565135817807058795030734: 14, 354572510542009334526976116152965071448088699: 39, 354574565355657483816748650685859766058758060: 61, 355264367040885578341856300227081805003117325: 28, 355621616053722837339957075176771983931148208: 48, 358785285486244607461989332758334400934568798: 20, 358787314325003938208670108820083686098358929: 67, 358787314325003938267248187348006136284166265: 58, 358787314325003938267248187348006136284186109: 67}

def _tkey(H, V, p0, p1, w0, w1, side):
    return (((((H << 64 | V) * 81 + p0) * 81 + p1) * 11 + w0) * 11 + w1) * 2 + side

def _mirror_bits(b):
    r = 0
    for i in range(8):
        row = (b >> (i * 8)) & 0xFF
        # reverse bits 0..7
        m = 0
        for bit in range(8):
            if row & (1 << bit):
                m |= (1 << (7 - bit))
        r |= (m << (i * 8))
    return r

def _mirror_key(H, V, p0, p1, w0, w1, side):
    mp0 = p0 - p0 % 9 + 8 - p0 % 9
    mp1 = p1 - p1 % 9 + 8 - p1 % 9
    return _tkey(_mirror_bits(H), _mirror_bits(V), mp0, mp1, w0, w1, side)

def _mirror_code(c):
    if c < 100:
        return c - c % 9 + 8 - c % 9
    if c == 300:
        return 300
    base = 100 if c < 200 else 200
    idx = c - base
    r, col = idx // 8, idx % 8
    return base + r * 8 + (7 - col)

def _book_action(obs):
    if obs.get("turn", 0) > 8:
        return None
    # Parse state
    you = obs["you"]
    opp = obs["opponent"]
    pid = obs["player_id"]
    p0 = you["position"][0] * 9 + you["position"][1] if pid == 0 else opp["position"][0] * 9 + opp["position"][1]
    p1 = opp["position"][0] * 9 + opp["position"][1] if pid == 0 else you["position"][0] * 9 + you["position"][1]
    w0 = you["walls_remaining"] if pid == 0 else opp["walls_remaining"]
    w1 = opp["walls_remaining"] if pid == 0 else you["walls_remaining"]
    side = pid
    H = V = 0
    for r, c in obs["walls"]["horizontal"]:
        H |= (1 << (r * 8 + c))
    for r, c in obs["walls"]["vertical"]:
        V |= (1 << (r * 8 + c))
    
    if H == 0 and V == 0 and side == 0 and p0 == 49 and p1 == 31 and w0 == 10 and w1 == 10:
        if {"orientation": "H", "row": 5, "col": 3} in obs.get("legal_walls", []):
            return {"type": "wall", "orientation": "H", "row": 5, "col": 3}
    k = _tkey(H, V, p0, p1, w0, w1, side)
    code = BOOK.get(k)
    if code is None:
        mk = _mirror_key(H, V, p0, p1, w0, w1, side)
        code = BOOK.get(mk)
        if code is not None:
            code = _mirror_code(code)
    if code is None:
        return None
    if code < 100:
        to = [code // 9, code % 9]
        if to in obs.get("legal_moves", []):
            return {"type": "move", "to": to}
    elif code == 300:
        return {"type": "pass"}
    else:
        ori = "H" if code < 200 else "V"
        idx = code - (100 if ori == "H" else 200)
        r, c = idx // 8, idx % 8
        cand = {"type": "wall", "orientation": ori, "row": r, "col": c}
        if {"orientation": ori, "row": r, "col": c} in obs.get("legal_walls", []):
            return cand
    return None


def choose_action(observation):
    # Grandmaster book lookup
    _bm = _book_action(observation)
    if _bm is not None:
        _camp_note(_bm)
        return _bm

    global LAST_INFO
    t0 = perf_counter()
    try:
        return _ENGINE.decide(observation, t0)
    except Exception as e:
        LAST_INFO = {"error": repr(e)}
        return _fallback(observation)


# ----------------------------------------------------------------------------
# Training hooks (100% compatible with research/ pipeline)
# ----------------------------------------------------------------------------
def set_params(d):
    for k, v in d.items():
        if k in _DEFAULTS:
            t = type(_DEFAULTS[k])
            PARAMS[k] = int(round(v)) if t is int else float(v)
    _ENGINE.clear()


def set_eval(w):
    EVAL_W[:] = [float(x) for x in w]
    _sync_eval()
    _ENGINE.clear()


def reset():
    _ENGINE.clear()
    _camp_reset()
    del _recent[:]
    _last_turn[0] = -1
    _last_walls[0] = -1
