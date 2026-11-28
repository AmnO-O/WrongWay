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
  * Race-gift guard (root + opening book): a pawn move that lets the opponent jump
    over us and thereby flips a race we were winning (their remaining distance
    <= ours after the jump) is never played while any other candidate exists.
    This removed the losing "close the gap in the centre file" opening move.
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
TIME_SOFT = 0.72      # normal budget; extends to TIME_MAX on unstable roots
TIME_HARD = 0.79      # extended budget on root fail-low / PV flip
HARD_CAP = 0.80       # absolute safety cap (official arena limit is 1.0s)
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


def _gift_loses_race(dest, op, gMine, gOpp, mD, mU, mR, mL):
    """We step to `dest`. Does that hand the opponent a jump that wins the race?

    Exact under the plain race model: after our move the opponent moves first, so
    they win when their remaining distance <= ours.  We only veto moves that turn
    a race we were winning (dOpp > dMine) into one we lose through a jump.
    """
    dMine = dist_fast(dest, gMine, mD, mU, mR, mL)
    if dMine >= 999:
        return False
    # Our own jump over them counts too: we move first after standing next to them.
    for y in pawn_moves_m(dest, op, mD, mU, mR, mL):
        if dist_fast(y, gMine, mD, mU, mR, mL) <= dMine - 2:
            dMine -= 1
            break
    dOp = dist_fast(op, gOpp, mD, mU, mR, mL)
    if dOp >= 999 or dOp <= dMine:
        return False
    r1, c1 = divmod(dest, 9)
    r2, c2 = divmod(op, 9)
    if abs(r1 - r2) + abs(c1 - c2) != 1:
        return False
    for x in pawn_moves_m(op, dest, mD, mU, mR, mL):
        dx = dist_fast(x, gOpp, mD, mU, mR, mL)
        if dx <= dOp - 2 and dx <= dMine:
            return True
    return False


def _obs_masks(obs):
    bD = bR = 0
    for r, c in obs["walls"]["horizontal"]:
        bD |= (1 << (r * 9 + c)) | (1 << (r * 9 + c + 1))
    for r, c in obs["walls"]["vertical"]:
        bR |= (1 << (r * 9 + c)) | (1 << ((r + 1) * 9 + c))
    return make_masks(bD, bR)


def _gift_loses_race_obs(obs, dest):
    you = obs["you"]
    opp = obs["opponent"]
    m = _obs_masks(obs)
    return _gift_loses_race(dest, opp["position"][0] * 9 + opp["position"][1],
                            you["goal_row"], opp["goal_row"], *m)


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


# Balanced Texel + Strategic Blend evaluation (combines v15 Texel vs 014 with v12 wall-reserve vs 009_boost)
_WALL_VAL = [
    0, 0, 0, 0, 0, 0, 0, 0,
    20000, 38000, 55000, 72000, 90000, 103000, 115000, 130000,
    145000, 160000, 174000, 174000, 174000, 174000, 174000, 174000,
]
# Diminishing returns multiplier (x1000) for holding w walls (0..10)
_WCURVE = [0, 1170, 2280, 3300, 4280, 5240, 6160, 7060, 7950, 8810, 9650]
# Vulnerability weight per step of single-wall detour threat (balanced Texel, cap=3)
_VULN_W = [0, 58000, 60000, 62000, 64000, 65000, 65000, 65000, 64000, 62000, 60000]
_VULN_CAP = 3
USE_BOOK = True     # verified opening book (empirically tested at 1.0s official protocol)

# Precomputed positional tie-breaker tables (zero divmod / abs in evaluate_int!)
_POS_B0 = tuple(
    (-4500 if (u % 9 == 0 or u % 9 == 8) else 0)
    + 1800 * (8 - u // 9)
    - 1100 * abs((u % 9) - 4)
    for u in range(81)
)
_POS_B8 = tuple(
    (-4500 if (u % 9 == 0 or u % 9 == 8) else 0)
    + 1800 * (u // 9)
    - 1100 * abs((u % 9) - 4)
    for u in range(81)
)


def evaluate_int(dMe, dOp, wMe, wOp, me, op, gMe, gOp):
    """Hot-path balanced Texel non-linear integer evaluation (1 step = 100,000), 100% mirror-invariant."""
    # Exact decided-race cutoffs
    if dMe <= 1:
        return RACE_WIN + 900000
    if wOp == 0 and dMe <= dOp:
        return RACE_WIN - dMe * 10000
    if wMe == 0 and dOp < dMe:
        return -(RACE_WIN - dOp * 10000)

    diff = dOp - dMe
    # 1. Path difference + side-to-move tempo (0.30 steps)
    s = 100000 * diff + 30000

    # 2. Non-linear diminishing-returns wall value scaled by total race distance
    tot_d = dMe + dOp
    wv = _WALL_VAL[tot_d] if tot_d < 24 else 174000
    s += (wv * (_WCURVE[wMe] - _WCURVE[wOp])) // 1000

    # 3. Mild one-sided wall exhaustion bonus
    if wMe == 0 and wOp > 0:
        s -= 35000
    elif wOp == 0 and wMe > 0:
        s += 35000

    # 4. Precomputed positional tie-breakers (edge avoidance, progress, center)
    s += (_POS_B0[me] - _POS_B8[op]) if gMe == 0 else (_POS_B8[me] - _POS_B0[op])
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
        self.ccache = {}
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
        self.ccache.clear()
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
        if len(self.ccache) > WC_MAX:
            self.ccache.clear()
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

    # --- Exact bitboard DAG cut finder (100% exact, mirror-canonical cache) -
    def get_cuts(self, pos, g, W, Wm, mD, mU, mR, mL, LF=None):
        """Return (best_legal_gain, {wall_idx: new_dist}) for all single walls that lengthen pos->g.
        Cached mirror-canonically; O(d0) bit ops when no bottleneck exists."""
        mpos = MIR_CELL[pos]
        if W < Wm or (W == Wm and pos <= mpos):
            ck = (W << 8) | (pos << 1) | (1 if g else 0)
            mir = False
        else:
            ck = (Wm << 8) | (mpos << 1) | (1 if g else 0)
            mir = True
        ent = self.ccache.get(ck)
        if ent is not None:
            if not mir or not ent[1]:
                return ent
            return ent[0], {MIR_WALL[k]: v for k, v in ent[1].items()}

        L, F = self.get_field(g, W, mD, mU, mR, mL) if LF is None else LF
        d0 = F[pos]
        if d0 <= 0 or d0 >= 999:
            res = (0, {})
            self.ccache[ck] = res
            return res

        S = 1 << pos
        F_dag = [0] * (d0 + 1)
        VE = [0] * d0
        HE = [0] * d0
        F_dag[d0] = S
        VA = HA = SV = SH = 0
        sure_mask = 0
        edw = EDGE_D_WMASK
        erw = EDGE_R_WMASK

        for j in range(d0 - 1, -1, -1):
            T = (L[j] ^ L[j - 1]) if j > 0 else L[0]
            a = S & mU & (T << 9)
            b = S & mD & (T >> 9)
            c = S & mL & (T << 1)
            e = S & mR & (T >> 1)
            S = (a >> 9) | (b << 9) | (c >> 1) | (e << 1)
            F_dag[j] = S
            ve = (a >> 9) | b
            he = (c >> 1) | e
            VE[j] = ve
            HE[j] = he
            VA |= ve
            HA |= he
            SV |= ve & (ve >> 1) & C0_7
            SH |= he & (he >> 9)

            y = S & (S - 1)
            if not (y & (y - 1)):
                if not he:
                    vy = ve & (ve - 1)
                    if not vy:
                        if ve:
                            sure_mask |= edw[ve.bit_length() - 1]
                    elif not (vy & (vy - 1)):
                        adj = ve & (ve >> 1) & C0_7
                        if adj:
                            x = adj.bit_length() - 1
                            sure_mask |= 1 << ((x // 9) * 8 + (x % 9))
                elif not ve:
                    hy = he & (he - 1)
                    if not hy:
                        if he:
                            sure_mask |= erw[he.bit_length() - 1]
                    elif not (hy & (hy - 1)):
                        adj = he & (he >> 9)
                        if adj:
                            x = adj.bit_length() - 1
                            sure_mask |= 1 << (64 + (x // 9) * 8 + (x % 9))

        MV = VA & (VA >> 1) & C0_7 & ~SV
        while MV:
            low = MV & -MV
            MV ^= low
            x = low.bit_length() - 1
            idx = (x // 9) * 8 + (x % 9)
            if (W & CONF[idx]) or ((sure_mask >> idx) & 1):
                continue
            m2 = low | (low << 1)
            j = d0 - 1
            while not (VE[j] & m2):
                j -= 1
            u2 = mU ^ WM_U[idx]
            d2 = mD ^ WM_D[idx]
            cur = F_dag[j + 1]
            Tj = (L[j] ^ L[j - 1]) if j > 0 else L[0]
            cur = (((cur & u2) >> 9) | ((cur & d2) << 9) | ((cur & mL) >> 1) | ((cur & mR) << 1)) & Tj
            while cur and j > 0:
                j -= 1
                hit = VE[j] & m2
                Tj = (L[j] ^ L[j - 1]) if j > 0 else L[0]
                cur = (((cur & u2) >> 9) | ((cur & d2) << 9) | ((cur & mL) >> 1) | ((cur & mR) << 1)) & Tj
                if hit:
                    break
            if not cur:
                sure_mask |= 1 << idx

        MH = HA & (HA >> 9) & ~SH
        while MH:
            low = MH & -MH
            MH ^= low
            x = low.bit_length() - 1
            idx = 64 + (x // 9) * 8 + (x % 9)
            if (W & CONF[idx]) or ((sure_mask >> idx) & 1):
                continue
            m2 = low | (low << 9)
            j = d0 - 1
            while not (HE[j] & m2):
                j -= 1
            l2 = mL ^ WM_L[idx]
            r2 = mR ^ WM_R[idx]
            cur = F_dag[j + 1]
            Tj = (L[j] ^ L[j - 1]) if j > 0 else L[0]
            cur = (((cur & mU) >> 9) | ((cur & mD) << 9) | ((cur & l2) >> 1) | ((cur & r2) << 1)) & Tj
            while cur and j > 0:
                j -= 1
                hit = HE[j] & m2
                Tj = (L[j] ^ L[j - 1]) if j > 0 else L[0]
                cur = (((cur & mU) >> 9) | ((cur & mD) << 9) | ((cur & l2) >> 1) | ((cur & r2) << 1)) & Tj
                if hit:
                    break
            if not cur:
                sure_mask |= 1 << idx

        cuts = {}
        best_g = 0
        if sure_mask:
            B = [1 << pos]
            while sure_mask:
                low = sure_mask & -sure_mask
                sure_mask ^= low
                idx = low.bit_length() - 1
                if W & CONF[idx]:
                    continue
                if idx < 64:
                    nmD, nmU, nmR, nmL = mD ^ WM_D[idx], mU ^ WM_U[idx], mR, mL
                else:
                    nmD, nmU, nmR, nmL = mD, mU, mR ^ WM_R[idx], mL ^ WM_L[idx]
                nd = wdist_ring(pos, idx, F, L, nmD, nmU, nmR, nmL, B, mD, mU, mR, mL)
                if nd > d0:
                    cuts[idx] = nd
                    if nd < 999 and nd - d0 > best_g:
                        best_g = nd - d0

        if len(self.ccache) > PC_MAX:
            self.ccache.clear()
        if mir and cuts:
            self.ccache[ck] = (best_g, {MIR_WALL[k]: v for k, v in cuts.items()})
        else:
            self.ccache[ck] = (best_g, cuts)
        return best_g, cuts

    # --- Exact asymmetric lazy leaf evaluation ------------------------------
    def leaf_eval(self, s, dS, dO, wS, wO, me, op, gS, gO, alpha, beta, FS=None, allow_k2=False):
        """Consistent leaf evaluation for side s with jump-awareness and exact DAG lazy vulnerability."""
        eff_dS = dS
        if abs(me // 9 - op // 9) + abs((me % 9) - (op % 9)) == 1 and dS >= 2:
            if FS is None:
                _, FS = self.get_field(gS, self.W, self.mD, self.mU, self.mR, self.mL)
            for dest in pawn_moves_m(me, op, self.mD, self.mU, self.mR, self.mL):
                if FS[dest] <= dS - 2:
                    eff_dS = dS - 1
                    break

        ev = evaluate_int(eff_dS, dO, wS, wO, me, op, gS, gO)
        if ev >= RACE_T or ev <= -RACE_T or self.W == 0 or (wS == 0 and wO == 0):
            return ev

        vw_s = _VULN_W[wS]
        vw_o = _VULN_W[wO]
        # Tight lazy window cutoff before any vulnerability lookup
        hi = vw_s * _VULN_CAP
        lo = vw_o * _VULN_CAP
        if ev + hi <= alpha or ev - lo >= beta:
            return ev

        W, Wm = self.W, self.Wm
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        if ev <= alpha:
            if wS > 0:
                ps = self.get_cuts(op, gO, W, Wm, mD, mU, mR, mL)[0]
                if ps > 1:
                    g = ps - 1
                    ev += vw_s * (g if g <= _VULN_CAP else _VULN_CAP)
                if ev <= alpha:
                    return ev
            if wO > 0:
                po = self.get_cuts(me, gS, W, Wm, mD, mU, mR, mL)[0]
                if po > 1:
                    g = po - 1
                    ev -= vw_o * (g if g <= _VULN_CAP else _VULN_CAP)
            return ev

        if ev >= beta:
            if wO > 0:
                po = self.get_cuts(me, gS, W, Wm, mD, mU, mR, mL)[0]
                if po > 1:
                    g = po - 1
                    ev -= vw_o * (g if g <= _VULN_CAP else _VULN_CAP)
                if ev >= beta:
                    return ev
            if wS > 0:
                ps = self.get_cuts(op, gO, W, Wm, mD, mU, mR, mL)[0]
                if ps > 1:
                    g = ps - 1
                    ev += vw_s * (g if g <= _VULN_CAP else _VULN_CAP)
            return ev

        if wS > 0:
            ps = self.get_cuts(op, gO, W, Wm, mD, mU, mR, mL)[0]
            if ps > 1:
                g = ps - 1
                ev += vw_s * (g if g <= _VULN_CAP else _VULN_CAP)
        if wO > 0:
            po = self.get_cuts(me, gS, W, Wm, mD, mU, mR, mL)[0]
            if po > 1:
                g = po - 1
                ev -= vw_o * (g if g <= _VULN_CAP else _VULN_CAP)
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
        flow_o = self.route_pressure(op, FO, mD, mU, mR, mL) if use_flow else None
        flow_s = self.route_pressure(me, FS, mD, mU, mR, mL) if use_flow else None

        # 1. Exact DAG cuts for all lengthening walls (do_gain >= 1) — lazy own_cuts + learned policy score!
        _, opp_cuts = self.get_cuts(op, gO, W, self.Wm, mD, mU, mR, mL, (LO, FO))
        pD, pR = self.one_path_masks(me, FS, mD, mU, mR, mL)
        own_cuts = None
        dir_o = 1.0 if gO == 8 else -1.0
        gains = []
        for idx, nO in opp_cuts.items():
            if nO >= 999:
                continue
            hits_self = bool(WM_D[idx] & pD) if idx < 64 else bool(WM_R[idx] & pR)
            if hits_self:
                if own_cuts is None:
                    _, own_cuts = self.get_cuts(me, gS, W, self.Wm, mD, mU, mR, mL, (LS, FS))
                nS = own_cuts.get(idx, dS)
                if nS >= 999:
                    continue
            else:
                nS = dS
            do_gain = nO - dO
            sc = do_gain - WL * (nS - dS)
            if AW:
                adj = _popcount(W & TOUCH_ALL[idx]) + (1 if HAS_BORDER[idx] else 0)
                sc += AW * adj
            if PW:
                sc -= PW * (abs(_WR[idx] - orow) + abs(_WC[idx] - ocol))
            if WT:
                sc += WT * do_gain * do_gain
            # Soft boost from learned policy: walls right ahead of opponent
            dr = (_WR[idx] - orow) * dir_o
            if -0.6 <= dr <= 1.6 and abs(_WC[idx] - ocol) <= 2.5:
                sc += 0.65
            if flow_o is not None:
                sc += 0.35 * (flow_o[idx] - flow_s[idx])
            gains.append((sc, idx, nO, nS))

        # 2. Optional quiet funnel / setup walls (only when requested)
        funnels = []
        if n_funnels > 0 and dO > 1:
            wm = self.critical_wall_mask(op, gO, W, mD, mU, mR, mL, tl, (LO, FO))
            while wm:
                low = wm & -wm
                wm ^= low
                idx = low.bit_length() - 1
                if (W & CONF[idx]) or (idx in opp_cuts):
                    continue
                hits_self = bool(WM_D[idx] & pD) if idx < 64 else bool(WM_R[idx] & pR)
                if hits_self:
                    if own_cuts is None:
                        _, own_cuts = self.get_cuts(me, gS, W, self.Wm, mD, mU, mR, mL, (LS, FS))
                    if idx in own_cuts:
                        continue
                t_cnt = _popcount(W & TOUCH_ALL[idx])
                b_cnt = 1 if HAS_BORDER[idx] else 0
                mdist = abs(_WR[idx] - orow) + abs(_WC[idx] - ocol)
                if flow_o is None and t_cnt == 0 and b_cnt == 0 and mdist > 2.5:
                    continue
                fsc = 2.0 * t_cnt + 1.5 * b_cnt - 0.5 * mdist
                if flow_o is not None:
                    fsc += 4.5 * (flow_o[idx] - flow_s[idx])
                funnels.append((fsc, idx, dO, dS))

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
                if res > 0 and wO == 0 and res <= left:
                    return BOT_WIN - ply - res
                if res < 0 and wS == 0 and -res <= left:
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
                return self.leaf_eval(s, dS, dO, wS, wO, me, op, gS, gO, alpha, beta)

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

        # --------------------------------------------------------------------
        # True 2-stage Inline Frontier at depth == 1 (zero recursion, zero double-eval!)
        # --------------------------------------------------------------------
        if depth == 1 and dO > 2:
            if moves is None:
                moves = pawn_moves_m(me, op, mD, mU, mR, mL)
            LO, FO = self.get_field(gO, W_cur, mD, mU, mR, mL)
            LS, FS = self.get_field(gS, W_cur, mD, mU, mR, mL)
            best_f = -INF
            bm_f = None
            pm = [(FS[d], d) for d in moves]
            pm.sort()
            for nd, dest in pm:
                if nd >= 999:
                    continue
                if dest // 9 == gS:
                    return BOT_WIN - ply - 1
                pos[s] = dest
                v = -self.leaf_eval(o, dO, nd, wO, wS, op, dest, gO, gS, -beta, -alpha, FO)
                pos[s] = me
                if v > best_f:
                    best_f = v
                    bm_f = dest
                    if v > alpha:
                        alpha = v
                        if alpha >= beta:
                            sv = best_f + ply if best_f > MATE_T else (best_f - ply if best_f < -MATE_T else best_f)
                            store_mv = MIR_MOVE[bm_f] if (mir and bm_f is not None) else bm_f
                            if ent is None or 1 >= ent[0]:
                                self.tt[key] = (1, 1, sv, store_mv)
                            return best_f
            if wS > 0:
                # Direct DAG cut lookup with lazy own_cuts — zero wasted BFS!
                _, opp_cuts = self.get_cuts(op, gO, W_cur, self.Wm, mD, mU, mR, mL, (LO, FO))
                if opp_cuts:
                    pD, pR = self.one_path_masks(me, FS, mD, mU, mR, mL)
                    own_cuts = None
                    wS1 = wS - 1
                    for idx, nO in opp_cuts.items():
                        if nO >= 999:
                            continue
                        hits_self = bool(WM_D[idx] & pD) if idx < 64 else bool(WM_R[idx] & pR)
                        if hits_self:
                            if own_cuts is None:
                                _, own_cuts = self.get_cuts(me, gS, W_cur, self.Wm, mD, mU, mR, mL, (LS, FS))
                            nS = own_cuts.get(idx, dS)
                            if nS >= 999:
                                continue
                        else:
                            nS = dS
                        v = -evaluate_int(nO, nS, wO, wS1, op, me, gO, gS)
                        if v > best_f:
                            best_f = v
                            bm_f = 100 + idx
                            if v > alpha:
                                alpha = v
                                if alpha >= beta:
                                    break
            if best_f == -INF:
                best_f = self.leaf_eval(s, dS, dO, wS, wO, me, op, gS, gO, alpha, beta)
            flag_f = 2 if best_f <= orig_alpha else (1 if best_f >= beta else 0)
            sv = best_f + ply if best_f > MATE_T else (best_f - ply if best_f < -MATE_T else best_f)
            store_mv = MIR_MOVE[bm_f] if (mir and bm_f is not None) else bm_f
            if ent is None or 1 >= ent[0] or flag_f == 0:
                self.tt[key] = (1, flag_f, sv, store_mv)
            return best_f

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
            elif not is_pv and depth >= 3 and move_num >= 2 and nd >= dS:
                # Safe LMR for non-improving late pawn moves
                v = -self.search(o, dO, nd, depth - 2, -alpha - 1, -alpha, ply + 1, False, wall_ply)
                if not self.aborted and v > alpha:
                    v = -self.search(o, dO, nd, depth - 1, -alpha - 1, -alpha, ply + 1, False, wall_ply)
                    if not self.aborted and v > alpha and v < beta:
                        v = -self.search(o, dO, nd, depth - 1, -beta, -alpha, ply + 1, True, wall_ply)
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
            use_flow = (ply <= 1)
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
                gain_w = nO - dO - (nS - dS)
                do_lmr = (not is_pv and depth >= 3 and dO > 2 and idx != k1 and idx != k2
                          and ((wall_i >= 3 and gain_w <= 1) or (wall_i >= 4 and (nO - dO) < 3)))
                if move_num == 0:
                    v = -self.search(o, nO, nS, depth - 1, -beta, -alpha, ply + 1, is_pv, ply + 1)
                elif do_lmr:
                    red = 2 if (depth >= 5 and wall_i >= 6 and gain_w <= 1) else 1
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
        self.horizon = int(obs.get("max_turns", 500) or 500) - obs.get("turn", 0)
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
        if len(self.ccache) > WC_MAX:
            self.ccache.clear()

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
            _, FM_tb = self.get_field(gM, self.W, mD, mU, mR, mL)
            best_rank = (-2, 0, 0, 0)
            best_tb_move = None
            for c in cells:
                if c // 9 == gM:
                    return {"type": "move", "to": [c // 9, c % 9]}
                reply = self.root_race.lookup(c, op, 1) if gM == 0 else self.root_race.lookup(op, c, 0)
                sc = 0 if (reply == 0 or abs(reply) + 1 > self.horizon) else -reply
                rank = ((1 if sc > 0 else (-1 if sc < 0 else 0)), -sc, 1, -FM_tb[c])
                if rank > best_rank:
                    best_rank = rank
                    best_tb_move = c
            reply = self.root_race.lookup(me, op, 1) if gM == 0 else self.root_race.lookup(op, me, 0)
            sc = 0 if (reply == 0 or abs(reply) + 1 > self.horizon) else -reply
            pass_rank = ((1 if sc > 0 else (-1 if sc < 0 else 0)), -sc, 0, -FM_tb[me])
            if pass_rank > best_rank:
                LAST_INFO = {"score": pass_rank[0], "depth": 0, "nodes": 0, "mode": "race_pass"}
                return {"type": "pass"}
            if best_tb_move is not None:
                LAST_INFO = {"score": best_rank[0], "depth": 0, "nodes": 0, "mode": "race_exact"}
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
        vetoed = []
        for c in cells:
            nd = FM[c]
            if nd >= 999:
                continue
            if _gift_loses_race(c, op, gM, gO, mD, mU, mR, mL):
                vetoed.append(c)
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

        if not root and vetoed:
            for c in vetoed:
                nd = FM[c]
                cr, cc = divmod(c, 9)
                prog = (8 - cr) if gM == 0 else cr
                root.append({"t": "m", "dest": c, "idx": -1, "dS": dOp, "dO": nd, "bonus": 0,
                             "s": 0, "raw": 0, "ok": -INF, "ok_raw": -INF, "fwd": nd < dMe,
                             "pri": -nd * 100 + prog * 3 - abs(cc - 4)})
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
BOOK = {968240: 40, 515258227793810936570677369542198347291: 235}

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
    if obs.get("turn", 0) > 30:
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
        if to in obs.get("legal_moves", []) and not _gift_loses_race_obs(obs, code):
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
    # Opening book lookup (only when USE_BOOK is enabled)
    if USE_BOOK:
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
