"""Wrongway / Quoridor agent - single file, pure Python (stdlib only, Python 3.9+).

Submission entry point:  choose_action(observation) -> action dict

v9 Engine Upgrades (targeting bigbook, trong_mcts, web_bot_chameleon & web_bot_hard):
  * Eliminates root WB/VD/NM distortion (WB=0, VD=12, SIDE=4, NM=0): stops burning
    wasteful walls (e.g. T8 H(2,3) vs H(5,0), T12 V(5,2)) over strong sidesteps
    and stops walking into dead-end corridors for forward bonuses.
  * Full-DAG wall scanning (TL=99 at ply<=2, TL=10 deeper) with mirror-canonical
    caching: sees long-range bottleneck/choke-point seals (e.g. H(5,7), H(5,0)).
  * Sound 0-wall exact race cutoff (|dS - dO| >= 3) + no-LMR conversion when
    opponent has 0 walls: searches 2-3 plies deeper in critical 1-3 wall endgames.
  * Widened lazy-eval margin (LZ=9.0) so large corridor traps at leaves are never
    skipped; strict Stockfish-style partial-iteration adoption (only if a move
    beats Move 0).
  * Safe 6-ply center opening book (0.000s) + early-game Ala/Reed wing-wall root
    candidates, incremental O(1) 2-XOR bitboard masks, and horizontal-mirror
    canonical Zobrist hashing across TT, wcache, xcache, and pcache.
"""

from time import perf_counter
import gc

gc.disable()

# <<PARAMS_BEGIN>>
PARAMS = {"WB": 0.0, "KR": 140.0, "VD": 12.0, "NM": 0.0,
          "K": 10, "K1": 6, "KD": 6, "TL": 10, "XP": 2, "TS": 3, "TF": 0.15,
          "XT": 2, "PA": 1, "WL": 1.281, "AW": 0.579, "PW": 0.12, "WT": 0.197,
          "WS": 40.0, "KS": 1, "LZ": 9.0, "CD": 1, "CG": 2, "CN": 3,
          "OT": 1, "ON": 4, "OD": 3, "DK": 4, "DT": 6}
# <<PARAMS_END>>
# <<EVAL_BEGIN>>
EVAL_W = [-27.528, 94.729, 85.834, 47.713, 280.907, 73.887, -49.586, -6.522, -6.893,
          76.755, -11.768, 35.182, -4.986, 4.237, -44.217, 71.311]
# <<EVAL_END>>

_DEFAULTS = {"WB": 0.0, "KR": 140.0, "VD": 12.0, "NM": 0.0, "K": 10, "K1": 6, "KD": 6, "TL": 10,
             "XP": 2, "TS": 3, "TF": 0.15, "XT": 2, "PA": 1, "WL": 1.3, "AW": 0.5, "PW": 0.1,
             "WT": 0.0, "WS": 40.0, "KS": 1, "LZ": 9.0, "CD": 1, "CG": 2, "CN": 3,
             "OT": 1, "ON": 4, "OD": 3, "DK": 4, "DT": 6}

N_FEATS = 16
SCALE = 1000
TIME_HARD = 0.75      # ~0.77s wall time: safe under 0.8s test & 1.0s official arena
NODE_LIMIT = 0        # >0: deterministic node budget (tuning only)
BOT_WIN = 100_000_000
MATE_T = BOT_WIN - 1_000_000
INF = 1_000_000_000
TT_MAX = 350000
WC_MAX = 90000
EX_MAX = 30000
DC_MAX = 90000
PC_MAX = 200000

LAST_INFO = {}

if hasattr(int, "bit_count"):
    _popcount = int.bit_count
else:
    def _popcount(x):
        return bin(x).count("1")

# ----------------------------------------------------------------------------
# Bitboard primitives, incremental O(1) wall masks, & horizontal-mirror tables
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
CONF = [0] * 128
CONF_SLOTS = [() for _ in range(128)]
_WR = [0.0] * 128
_WC = [0.0] * 128
_VERTS = [None] * 128

for _r in range(8):
    for _c in range(8):
        _i = _r * 8 + _c
        _v = 64 + _i
        WM_D[_i] = 3 << (_r * 9 + _c)
        WM_U[_i] = 3 << ((_r + 1) * 9 + _c)
        _vr = (1 << (_r * 9 + _c)) | (1 << ((_r + 1) * 9 + _c))
        WM_R[_v] = _vr
        WM_L[_v] = _vr << 1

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

# Horizontal reflection tables across center file c=4 (c <-> 8-c, wall col c <-> 7-c)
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

# Exact 3-vertex wall-touching & border-touching bitmasks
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

# Edge-to-wall-bitmask tables for O(1) critical wall extraction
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

# Early-game structural wing/Reed opening walls for root evaluation
_OPEN_WALLS_G0 = (5 * 8 + 0, 5 * 8 + 2, 5 * 8 + 5, 5 * 8 + 6)
_OPEN_WALLS_G8 = (2 * 8 + 0, 2 * 8 + 2, 2 * 8 + 5, 2 * 8 + 6)

# Zobrist hashing keys (normal + mirrored)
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
# Fast bitboard BFS & movement helpers
# ----------------------------------------------------------------------------
def make_masks(bD, bR):
    return (R0_7 & ~bD, R1_8 & ~((bD << 9) & ALL), C0_7 & ~bR, C1_8 & ~((bR << 1) & ALL))


def dist_fast(pos, goal_row, mD, mU, mR, mL):
    """Bitboard BFS distance from pos to goal_row (999 if unreachable)."""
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
    """Legal pawn destinations incl. straight jumps and diagonal hops."""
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
    """True iff wall idx touches existing walls or board borders at >= 2 of its 3 vertices."""
    c = 1 if (BORDER_V0[idx] or (W & TOUCH_V0[idx])) else 0
    if W & TOUCH_V1[idx]:
        c += 1
        if c >= 2:
            return True
    if BORDER_V2[idx] or (W & TOUCH_V2[idx]):
        c += 1
    return c >= 2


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


def evaluate_int(dMe, dOp, wMe, wOp, me, op, gMe, gOp):
    """Hot-path integer evaluation (1000x scale of EVAL_W), 100% mirror-invariant."""
    W = _EW
    diff = dOp - dMe
    wd = wMe - wOp
    s = W[0] + W[1] * diff + W[2] * wd
    s += W[3] * ((wMe if wMe < dOp else dOp) - (wOp if wOp < dMe else dMe))
    if wMe == 0:
        s += W[7] * diff
        if wOp == 0:
            s += (W[4] if dMe <= dOp else -W[4]) + W[8] * diff
            if diff >= 2:
                s += 180000
            elif diff <= -2:
                s -= 180000
        else:
            s -= W[5]
            if diff <= -2:
                s -= 120000
    elif wOp == 0:
        s += W[5] + W[8] * diff
        if diff >= 2:
            s += 120000
    s += (W[6] * diff * (wMe + wOp)) // 20
    s += (W[9] * (dMe + dOp)) >> 5
    s += (W[10] * wd * (dMe if dMe < dOp else dOp)) >> 3
    mr, mc = divmod(me, 9)
    or_, oc = divmod(op, 9)
    if mc == 0 or mc == 8:
        s += W[11]
    if oc == 0 or oc == 8:
        s += W[12]
    if abs(mr - or_) + abs(mc - oc) == 1:
        s += W[13]
    if dMe <= 3:
        s += W[14]
    if dOp <= 3:
        s += W[15]
    # Small mirror-invariant tie-breakers (advance & stay central on equal-distance paths)
    prog_me = (8 - mr) if gMe == 0 else mr
    prog_op = (8 - or_) if gOp == 0 else or_
    s += 2200 * (prog_me - prog_op)
    s -= 1000 * (abs(mc - 4) - abs(oc - 4))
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
        self.p = dict(_DEFAULTS, **PARAMS)
        self._ws_i = 40000
        self._lm_i = 360000

    def clear(self):
        self.tt.clear()
        self.wcache.clear()
        self.xcache.clear()
        self.pcache.clear()
        self.dcache.clear()
        self.hist = [[0] * 128, [0] * 128]

    def _sync_params(self):
        p = self.p = dict(_DEFAULTS, **PARAMS)
        self._ws_i = int(round(p["WS"] * SCALE))
        self._lm_i = int(round(p["WS"] * p["LZ"] * SCALE))

    # --- O(1) incremental board & cached distance helpers -------------------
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

    def get_dist_and_layers(self, pos, g, W, mD, mU, mR, mL):
        """Return (distance, cumulative_layers_L) for (W, g), expanding L lazily."""
        bit = 1 << pos
        dk = (W << 1) | (1 if g else 0)
        dcache = self.dcache
        L = dcache.get(dk)
        if L is None:
            L = [ROW[g]]
            dcache[dk] = L
        last = L[-1]
        if last == 0:
            if not (L[-2] & bit):
                return 999, L
            lo = 0
            hi = len(L) - 2
            while lo < hi:
                mid = (lo + hi) >> 1
                if L[mid] & bit:
                    hi = mid
                else:
                    lo = mid + 1
            return lo, L
        if last & bit:
            lo = 0
            hi = len(L) - 1
            while lo < hi:
                mid = (lo + hi) >> 1
                if L[mid] & bit:
                    hi = mid
                else:
                    lo = mid + 1
            return lo, L
        seen = last
        while True:
            nxt = seen | ((seen & mD) << 9) | ((seen & mU) >> 9) | ((seen & mR) << 1) | ((seen & mL) >> 1)
            if nxt == seen:
                L.append(0)
                return 999, L
            L.append(nxt)
            if nxt & bit:
                return len(L) - 1, L
            seen = nxt

    def dist_cached(self, pos, g, W, mD, mU, mR, mL):
        d, _ = self.get_dist_and_layers(pos, g, W, mD, mU, mR, mL)
        return d

    def one_path_masks(self, pos, D, L, mD, mU, mR, mL):
        """Extract ONE shortest path (pD, pR) from pos using cached layers L in O(D)."""
        if D <= 0 or D >= 999:
            return 0, 0
        pD = pR = 0
        u = pos
        for k in range(D - 1, -1, -1):
            t = L[k]
            if ((mD >> u) & 1) and ((t >> (u + 9)) & 1):
                pD |= 1 << u
                u += 9
            elif ((mU >> u) & 1) and ((t >> (u - 9)) & 1):
                u -= 9
                pD |= 1 << u
            elif ((mR >> u) & 1) and ((t >> (u + 1)) & 1):
                pR |= 1 << u
                u += 1
            else:
                u -= 1
                pR |= 1 << u
        return pD, pR

    def critical_wall_mask(self, pos, g, W, mD, mU, mR, mL, tl):
        """128-bit mask of walls cutting any shortest-path DAG edge within tl steps of pos."""
        D, L = self.get_dist_and_layers(pos, g, W, mD, mU, mR, mL)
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

    # --- wall-spam potential (mirror-canonicalized & legality-checked) ------
    def potential(self, a):
        n = self.barr[a]
        ks = self.p["KS"]
        if n > ks:
            n = ks
        if n <= 0:
            return 0
        v = 1 - a
        pv = self.pos[v]
        gv = self.goals[v]
        W = self.W
        Wm = self.Wm
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        if n == 1:
            if W <= Wm:
                ck = (W << 8) | (pv << 1) | a
            else:
                ck = (Wm << 8) | (MIR_CELL[pv] << 1) | a
            r = self.pcache.get(ck)
            if r is not None:
                return r
            d0, _ = self.get_dist_and_layers(pv, gv, W, mD, mU, mR, mL)
            if d0 <= 1 or d0 >= 999:
                self.pcache[ck] = 0
                return 0
            wm = self.critical_wall_mask(pv, gv, W, mD, mU, mR, mL, 99)
            pa = self.pos[a]
            ga = self.goals[a]
            dA, LA = self.get_dist_and_layers(pa, ga, W, mD, mU, mR, mL)
            paD, paR = self.one_path_masks(pa, dA, LA, mD, mU, mR, mL)
            bd = d0 + 1
            best = 0
            skipped_illegal = False
            while wm:
                low = wm & -wm
                wm ^= low
                idx = low.bit_length() - 1
                if W & CONF[idx]:
                    continue
                if idx < 64:
                    nmD = mD ^ WM_D[idx]
                    nmU = mU ^ WM_U[idx]
                    nmR = mR
                    nmL = mL
                else:
                    nmD = mD
                    nmU = mU
                    nmR = mR ^ WM_R[idx]
                    nmL = mL ^ WM_L[idx]
                d = dist_fast(pv, gv, nmD, nmU, nmR, nmL)
                if d >= 999 or d <= bd:
                    continue
                if two_contacts(idx, W) and ((WM_D[idx] & paD) or (WM_R[idx] & paR)):
                    if dist_fast(pa, ga, nmD, nmU, nmR, nmL) >= 999:
                        skipped_illegal = True
                        continue
                bd = d
                best = d - d0 - 1
            if not skipped_illegal:
                if len(self.pcache) > PC_MAX:
                    self.pcache.clear()
                self.pcache[ck] = best
            return best

        ck = (W, pv, a, n) if W <= Wm else (Wm, MIR_CELL[pv], a, n)
        r = self.pcache.get(ck)
        if r is not None:
            return r
        d0 = self.dist_cached(pv, gv, W, mD, mU, mR, mL)
        best = 0
        placed = []
        for k in range(1, n + 1):
            cD, cU, cR, cL, curW = self.mD, self.mU, self.mR, self.mL, self.W
            wm = self.critical_wall_mask(pv, gv, curW, cD, cU, cR, cL, 99)
            bi = -1
            bd = -1
            while wm:
                low = wm & -wm
                wm ^= low
                idx = low.bit_length() - 1
                if curW & CONF[idx]:
                    continue
                if idx < 64:
                    d = dist_fast(pv, gv, cD ^ WM_D[idx], cU ^ WM_U[idx], cR, cL)
                else:
                    d = dist_fast(pv, gv, cD, cU, cR ^ WM_R[idx], cL ^ WM_L[idx])
                if d < 999 and d > bd:
                    bd = d
                    bi = idx
            if bi < 0:
                break
            self.toggle(bi)
            placed.append(bi)
            if bd - d0 - k > best:
                best = bd - d0 - k
        for idx in placed:
            self.toggle(idx)
        if len(self.pcache) > PC_MAX:
            self.pcache.clear()
        self.pcache[ck] = best
        return best

    # --- wall candidate generators (O(1) 2-XOR mask updates) ----------------
    def scored_walls_and_funnels(self, s, dS, dO, tl, kmax, n_funnels=3):
        """Return (gain_walls, funnel_walls) for side s."""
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

        _, LS = self.get_dist_and_layers(me, gS, W, mD, mU, mR, mL)
        pD, pR = self.one_path_masks(me, dS, LS, mD, mU, mR, mL)

        wm = self.critical_wall_mask(op, gO, W, mD, mU, mR, mL, tl)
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
                nmD = mD ^ wd
                nmU = mU ^ WM_U[idx]
                nmR = mR
                nmL = mL
                hits_self = bool(wd & pD)
            else:
                wr = WM_R[idx]
                nmD = mD
                nmU = mU
                nmR = mR ^ wr
                nmL = mL ^ WM_L[idx]
                hits_self = bool(wr & pR)

            nO = dist_fast(op, gO, nmD, nmU, nmR, nmL)
            if nO >= 999:
                continue
            do_gain = nO - dO

            if do_gain >= 1:
                if hits_self:
                    nS = dist_fast(me, gS, nmD, nmU, nmR, nmL)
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
                gains.append((sc, idx, nO, nS))
            elif n_funnels > 0 and dO > 1:
                t_cnt = _popcount(W & TOUCH_ALL[idx])
                b_cnt = 1 if HAS_BORDER[idx] else 0
                mdist = abs(_WR[idx] - orow) + abs(_WC[idx] - ocol)
                if t_cnt == 0 and b_cnt == 0 and mdist > 2.5:
                    continue
                if hits_self:
                    nS = dist_fast(me, gS, nmD, nmU, nmR, nmL)
                    if nS > dS:
                        continue
                else:
                    nS = dS
                fsc = 2.0 * t_cnt + 1.5 * b_cnt - 0.5 * mdist
                funnels.append((fsc, idx, nO, nS))

        gains.sort(reverse=True)
        if funnels:
            funnels.sort(reverse=True)
            fun_out = [(idx, nO, nS) for _, idx, nO, nS in funnels[:n_funnels]]
        else:
            fun_out = []
        return gains[:kmax], fun_out

    def find_trap_pairs(self, a, ts, max_n):
        """Distinct first-wall 2-wall traps (keeps best follow-up y per distinct x)."""
        v = 1 - a
        pv = self.pos[v]
        gv = self.goals[v]
        dv = self.dist_cached(pv, gv, self.W, self.mD, self.mU, self.mR, self.mL)
        if dv <= 1 or dv >= 999:
            return []
        pairs = []
        wm1 = self.critical_wall_mask(pv, gv, self.W, self.mD, self.mU, self.mR, self.mL, ts)
        while wm1:
            low1 = wm1 & -wm1
            wm1 ^= low1
            x = low1.bit_length() - 1
            if self.W & CONF[x]:
                continue
            self.toggle(x)
            mD, mU, mR, mL, curW = self.mD, self.mU, self.mR, self.mL, self.W
            da = self.dist_cached(pv, gv, curW, mD, mU, mR, mL)
            if da < 999:
                wm2 = self.critical_wall_mask(pv, gv, curW, mD, mU, mR, mL, ts)
                best_db = dv + 2
                best_y = -1
                while wm2:
                    low2 = wm2 & -wm2
                    wm2 ^= low2
                    y = low2.bit_length() - 1
                    if curW & CONF[y]:
                        continue
                    if y < 64:
                        db = dist_fast(pv, gv, mD ^ WM_D[y], mU ^ WM_U[y], mR, mL)
                    else:
                        db = dist_fast(pv, gv, mD, mU, mR ^ WM_R[y], mL ^ WM_L[y])
                    if db < 999 and db > best_db:
                        best_db = db
                        best_y = y
                if best_y >= 0:
                    pairs.append((best_db - dv, da - dv, x, best_y))
            self.toggle(x)
        pairs.sort(key=lambda t: t[0], reverse=True)
        return pairs[:max_n]

    def chain_defense(self, s, dS, dO):
        """Prophylactic counters to opponent's next wall touching any wall or board border."""
        o = 1 - s
        me = self.pos[s]
        op = self.pos[o]
        gS = self.goals[s]
        gO = self.goals[o]
        W = self.W
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        _, LO = self.get_dist_and_layers(op, gO, W, mD, mU, mR, mL)
        poD, poR = self.one_path_masks(op, dO, LO, mD, mU, mR, mL)
        _, LS = self.get_dist_and_layers(me, gS, W, mD, mU, mR, mL)
        psD, psR = self.one_path_masks(me, dS, LS, mD, mU, mR, mL)

        cg = self.p["CG"]
        wm = self.critical_wall_mask(me, gS, W, mD, mU, mR, mL, 99)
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
            d = dist_fast(me, gS, nmD, nmU, nmR, nmL)
            if 999 > d - dS >= cg:
                if not two_contacts(y, W) or not hits_op or dist_fast(op, gO, nmD, nmU, nmR, nmL) < 999:
                    threats.append((d - dS, y))
        threats.sort(reverse=True)
        out = []
        seen = set()
        for _, y in threats[:self.p["CN"]]:
            for slot in CONF_SLOTS[y]:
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
                if hs:
                    nS = dist_fast(me, gS, nmD, nmU, nmR, nmL)
                    if nS > dS:
                        continue
                else:
                    nS = dS
                if ho:
                    nO = dist_fast(op, gO, nmD, nmU, nmR, nmL)
                    if nO >= 999:
                        continue
                else:
                    nO = dO
                out.append((slot, nO, nS))
        return out

    def extra_walls(self, s, dS, dO, ts=None, cap=4):
        """Prophylactic walls breaking opponent's 2-wall traps against s."""
        o = 1 - s
        me = self.pos[s]
        op = self.pos[o]
        gS = self.goals[s]
        gO = self.goals[o]
        W = self.W
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        _, LO = self.get_dist_and_layers(op, gO, W, mD, mU, mR, mL)
        poD, poR = self.one_path_masks(op, dO, LO, mD, mU, mR, mL)
        _, LS = self.get_dist_and_layers(me, gS, W, mD, mU, mR, mL)
        psD, psR = self.one_path_masks(me, dS, LS, mD, mU, mR, mL)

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
            if hs:
                nS = dist_fast(me, gS, nmD, nmU, nmR, nmL)
                if nS > dS:
                    continue
            else:
                nS = dS
            if ho:
                nO = dist_fast(op, gO, nmD, nmU, nmR, nmL)
                if nO >= 999:
                    continue
            else:
                nO = dO
            out.append((slot, nO, nS))
        return out

    def offense_walls(self, s, dS, dO, ts=None):
        """Setup walls for distinct 2-wall traps against the opponent."""
        o = 1 - s
        me, op = self.pos[s], self.pos[o]
        gS, gO = self.goals[s], self.goals[o]
        W = self.W
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL
        _, LS = self.get_dist_and_layers(me, gS, W, mD, mU, mR, mL)
        psD, psR = self.one_path_masks(me, dS, LS, mD, mU, mR, mL)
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
            if hs:
                nS = dist_fast(me, gS, nmD, nmU, nmR, nmL)
                if nS > dS:
                    continue
            else:
                nS = dS
            nO = dist_fast(op, gO, nmD, nmU, nmR, nmL)
            if nO >= 999:
                continue
            out.append((x, nO, nS))
        return out

    # --- PVS negamax alpha-beta with horizontal-mirror canonical TT ---------
    def search(self, s, dS, dO, depth, alpha, beta, ply, is_pv, wall_ply):
        self.nodes += 1
        if not (self.nodes & 31):
            if perf_counter() > self.deadline or (self.node_limit and self.nodes >= self.node_limit):
                self.aborted = True
        if self.aborted:
            return 0

        o = 1 - s
        pos = self.pos
        me = pos[s]
        op = pos[o]
        barr = self.barr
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

        # Sound exact 0-wall race resolution (collapses 0-wall subtrees in O(1))
        if barr[0] == 0 and barr[1] == 0:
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
                ev = evaluate_int(dS, dO, barr[s], barr[o], me, op, gS, gO)
                ws = self._ws_i
                if ws and (barr[0] or barr[1]):
                    lm = self._lm_i
                    if lm > 0 and (ev + lm <= alpha or ev - lm >= beta):
                        return ev
                    ev += ws * (self.potential(s) - self.potential(o))
                return ev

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
        if ttmove is not None and ttmove >= 100 and barr[s] > 0:
            idx = ttmove - 100
            if 0 <= idx < 128 and not (self.W & CONF[idx]):
                if idx < 64:
                    nmD, nmU, nmR, nmL = mD ^ WM_D[idx], mU ^ WM_U[idx], mR, mL
                else:
                    nmD, nmU, nmR, nmL = mD, mU, mR ^ WM_R[idx], mL ^ WM_L[idx]
                nO = dist_fast(op, gO, nmD, nmU, nmR, nmL)
                if nO < 999 and (dO > 1 or nO >= 2):
                    nS = dist_fast(me, gS, nmD, nmU, nmR, nmL)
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
        W_cur = self.W
        pm = [(self.dist_cached(d, gS, W_cur, mD, mU, mR, mL), d) for d in moves]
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

        # 3. Wall moves (full-DAG at ply<=2, TL=10 deeper; mirror-canonical wcache; PVS + safe LMR)
        if barr[s] > 0 and alpha < beta:
            p = self.p
            kmax = p["KD"] if depth >= 4 else (p["K"] if depth >= 2 else p["K1"])
            if p["DK"] and barr[0] + barr[1] <= p["DT"]:
                kmax += p["DK"]

            full_dag = (ply <= 2)
            ck_w = (wkey, 1) if full_dag else (wkey, 0)
            cached = self.wcache.get(ck_w)
            if cached is None and not full_dag:
                cached = self.wcache.get((wkey, 1))
            if cached is None:
                kcap = max(p["K"], p["K1"], p["KD"]) + p["DK"]
                gain_all, funnels = self.scored_walls_and_funnels(
                    s, dS, dO, 99 if full_dag else p["TL"], kcap, 3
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
            opp_has_walls = (barr[o] > 0)
            for _, idx, nO, nS in lst:
                if idx in seen:
                    continue
                if dO == 1 and nO <= 1:
                    continue
                seen.add(idx)
                self.toggle(idx)
                barr[s] -= 1
                # No LMR when opponent has 0 walls (exact endgame conversion) or wall is big gain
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

            # 4. Prophylactic, chain-defense, 2-wall offense, and funnel walls at shallow plies
            if dO > 1 and ply <= p["XP"] and depth >= 2 and alpha < beta:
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
                    extra_list = extra_list + funnels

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
            return evaluate_int(dS, dO, barr[s], barr[o], me, op, gS, gO)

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
        self.deadline = t0 + TIME_HARD
        self.node_limit = NODE_LIMIT
        self.killer1 = [-1] * 64
        self.killer2 = [-1] * 64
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

        dMe = self.dist_cached(me, gM, self.W, mD, mU, mR, mL)
        dOp = self.dist_cached(op, gO, self.W, mD, mU, mR, mL)

        # Seed root exact key for in-tree repetition detection
        self.path_keys[0] = self.zob ^ ZB[0][self.barr[0]] ^ ZB[1][self.barr[1]]

        kr_i = int(round(p["KR"] * SCALE))
        vd_i = int(round(p["VD"] * SCALE))
        wb_i = int(round(p["WB"] * SCALE))
        nm_i = int(round(p["NM"] * SCALE))
        side_i = 4000   # mild tie-breaker preferring free sidestep over equal-eval wall

        hist_cells = _history(obs, me, wall_cnt)
        root = []
        for c in cells:
            nd = self.dist_cached(c, gM, self.W, mD, mU, mR, mL)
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
            gains, funnels = self.scored_walls_and_funnels(0, dMe, dOp, 99, 18, 4)
            for gain, idx, nO, nS in gains:
                if allowed is not None and idx not in allowed:
                    continue
                if dOp == 1 and nO <= 1:
                    continue
                seen.add(idx)
                root.append({"t": "w", "dest": -1, "idx": idx, "dS": nO, "dO": nS, "bonus": wb_i,
                             "s": 0, "raw": 0, "ok": -INF, "ok_raw": -INF, "fwd": False, "pri": gain - 10000})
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
                # Early-game structural wing/Reed opening candidates at root
                if wall_cnt <= 2 and self.barr[0] >= 8:
                    ow_list = _OPEN_WALLS_G0 if gM == 0 else _OPEN_WALLS_G8
                    for idx in ow_list:
                        if idx in seen or (self.W & CONF[idx]):
                            continue
                        if allowed is not None and idx not in allowed:
                            continue
                        nmD = mD ^ WM_D[idx]
                        nmU = mU ^ WM_U[idx]
                        nO = dist_fast(op, gO, nmD, nmU, mR, mL)
                        nS = dist_fast(me, gM, nmD, nmU, mR, mL)
                        if nO < 999 and nS <= dMe:
                            rx.append((idx, nO, nS))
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
        zero_walls = (self.barr[0] == 0 and self.barr[1] == 0)

        for depth in range(1, 40):
            now = perf_counter()
            if depth > 1 and (now - t0) + p["TF"] * last_iter > TIME_HARD:
                break
            if zero_walls and completed >= 18:
                break
            it0 = now
            self.ext_ply = depth + p["XT"]
            done = []

            # Move 0 (previous PV) with aspiration window for depth >= 4
            r0 = root[0]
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

            if self.aborted:
                # Strict Stockfish-style partial commit: only adopt if a move proved strictly > r0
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
    t = obs["turn"]
    if _last_walls[0] != wall_cnt:
        del _recent[:]
        _last_walls[0] = wall_cnt
    if t != _last_turn[0]:
        _last_turn[0] = t
    return list(_recent)


def _note_pos(obs, me, wall_cnt):
    t = obs["turn"]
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


def choose_action(observation):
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
    del _recent[:]
    _last_turn[0] = -1
    _last_walls[0] = -1


def features_from_obs(obs):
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
