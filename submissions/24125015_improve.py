"""Wrongway / Quoridor agent - single file, pure Python (stdlib only, Python 3.9+).

Submission entry point:  choose_action(observation) -> action dict

v7 Engine Upgrades over v3:
  * Lazy bitboard distance-layer cache per (W, goal) -> O(1) pawn distances and
    one-pass critical-path DAG wall bitmask generation (no backward BFS).
  * Single-shortest-path mask bypass -> skips ~80% of self-distance BFS calls.
  * Exact 3-vertex wall/border geometry -> 2-contact legality shortcut, true
    perpendicular L/T + border adjacency in chain_defense and wall scoring.
  * 1000x integer-scaled negamax with TT-move-first, PVS (null-window search),
    aspiration windows, safe LMR on late walls, 2 killers + history heuristic,
    in-tree repetition detection, and active dO==1 threat extensions (XT=2).
  * Strategic zero-gain funnel/setup walls at root & shallow plies, legality-checked
    wall-spam potential, mate-safe root selection, and safe partial-iteration commit.
  * Full compatibility with research/ training hooks (PARAMS, EVAL_W, set_params,
    set_eval, reset, features_from_obs, LAST_INFO).
"""

from time import perf_counter
import gc

gc.disable()

# <<PARAMS_BEGIN>>
PARAMS = {"WB": 34.48, "KR": 210.717, "VD": 54.255, "NM": 17.085,
          "K": 9, "K1": 5, "KD": 5, "TL": 6, "XP": 2, "TS": 3, "TF": 0.40,
          "XT": 2, "PA": 1, "WL": 1.281, "AW": 0.579, "PW": 0.12, "WT": 0.197,
          "WS": 40.0, "KS": 1, "LZ": 4.0, "CD": 1, "CG": 2, "CN": 3,
          "OT": 1, "ON": 4, "OD": 3, "DK": 4, "DT": 6}
# <<PARAMS_END>>
# <<EVAL_BEGIN>>
EVAL_W = [-27.528, 94.729, 85.834, 47.713, 280.907, 73.887, -49.586, -6.522, -6.893,
          76.755, -11.768, 35.182, -4.986, 4.237, -44.217, 71.311]
# <<EVAL_END>>

_DEFAULTS = {"WB": 40.0, "KR": 200.0, "VD": 60.0, "NM": 50.0, "K": 9, "K1": 5, "KD": 5, "TL": 6,
             "XP": 2, "TS": 3, "TF": 0.40, "XT": 2, "PA": 1, "WL": 1.3, "AW": 0.5, "PW": 0.1,
             "WT": 0.0, "WS": 40.0, "KS": 1, "LZ": 4.0, "CD": 1, "CG": 2, "CN": 3,
             "OT": 1, "ON": 4, "OD": 3, "DK": 4, "DT": 6}

N_FEATS = 16
SCALE = 1000
TIME_HARD = 0.76      # seconds from choose_action entry (arena hard limit is 1.0s)
NODE_LIMIT = 0        # >0: deterministic node budget (for tuning only)
BOT_WIN = 100_000_000
MATE_T = BOT_WIN - 1_000_000
INF = 1_000_000_000
TT_MAX = 350000
WC_MAX = 80000
EX_MAX = 30000
DC_MAX = 80000
PC_MAX = 200000

LAST_INFO = {}

if hasattr(int, "bit_count"):
    _popcount = int.bit_count
else:
    def _popcount(x):
        return bin(x).count("1")

# ----------------------------------------------------------------------------
# Bitboard primitives & exact wall geometry tables
#   Cell u = r*9 + c -> bit u.
#   bD bit u : edge u <-> u+9 blocked      bR bit u : edge u <-> u+1 blocked
#   Wall slots: 0..63 = H (r*8+c), 64..127 = V (64 + r*8+c)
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
CONF_SLOTS = [[] for _ in range(128)]
_WR = [0.0] * 128
_WC = [0.0] * 128
_VERTS = [None] * 128

for _r in range(8):
    for _c in range(8):
        _i = _r * 8 + _c
        _v = 64 + _i
        WALL_D[_i] = 3 << (_r * 9 + _c)
        WALL_R[_v] = (1 << (_r * 9 + _c)) | (1 << ((_r + 1) * 9 + _c))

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
        # Grid corner coordinates in [0..9] x [0..9]
        _VERTS[_i] = ((_c, _r + 1), (_c + 1, _r + 1), (_c + 2, _r + 1))
        _VERTS[_v] = ((_c + 1, _r), (_c + 1, _r + 1), (_c + 1, _r + 2))

# Exact 3-vertex wall-touching & border-touching bitmasks (for 2-contact legality & structure)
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

# Zobrist hashing keys
_seed = 0x9E3779B97F4A7C15


def _rand64():
    global _seed
    _seed = (_seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    return _seed ^ (_seed >> 29)


ZP = [[_rand64() for _ in range(81)] for _ in range(2)]
ZW = [_rand64() for _ in range(128)]
ZB = [[_rand64() for _ in range(11)] for _ in range(2)]
ZT = _rand64()

# Scaled integer evaluation weights (synced whenever EVAL_W / PARAMS change)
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
    d = 0
    while not (s & goal):
        n = s | ((s & mD) << 9) | ((s & mU) >> 9) | ((s & mR) << 1) | ((s & mL) >> 1)
        if n == s:
            return 999
        s = n
        d += 1
    return d


def dist(pos, goal_row, m):
    return dist_fast(pos, goal_row, m[0], m[1], m[2], m[3])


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
# Evaluation: 1000x integer-scaled linear model + exact race clarity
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


def evaluate_int(dMe, dOp, wMe, wOp, me, op):
    """Hot-path integer evaluation (1000x scale of EVAL_W)."""
    W = _EW
    diff = dOp - dMe
    wd = wMe - wOp
    s = W[0] + W[1] * diff + W[2] * wd
    s += W[3] * ((wMe if wMe < dOp else dOp) - (wOp if wOp < dMe else dMe))
    if wMe == 0:
        s += W[7] * diff
        if wOp == 0:
            s += W[4] if dMe <= dOp else -W[4]
            # Decisive 0-wall race margin (2+ steps survives any jump)
            if diff >= 2:
                s += 150000
            elif diff <= -2:
                s -= 150000
        else:
            s -= W[5]
            if diff <= -2:
                s -= 100000
    elif wOp == 0:
        s += W[5] + W[8] * diff
        if diff >= 2:
            s += 100000
    if wOp == 0 and wMe == 0:
        s += W[8] * diff
    s += (W[6] * diff * (wMe + wOp)) // 20
    s += (W[9] * (dMe + dOp)) >> 5
    s += (W[10] * wd * (dMe if dMe < dOp else dOp)) >> 3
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
        self.bD = 0
        self.bR = 0
        self.W = 0
        self.zob = 0
        self.nodes = 0
        self.aborted = False
        self.deadline = 0.0
        self.node_limit = 0
        self.ext_ply = 0
        self.p = dict(_DEFAULTS, **PARAMS)
        self._ws_i = 40000
        self._lm_i = 160000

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

    # --- board & cached distance helpers ------------------------------------
    def toggle(self, idx):
        self.bD ^= WALL_D[idx]
        self.bR ^= WALL_R[idx]
        self.W ^= 1 << idx
        self.zob ^= ZW[idx]

    def masks(self):
        bD = self.bD
        bR = self.bR
        return (R0_7 & ~bD, R1_8 & ~((bD << 9) & ALL), C0_7 & ~bR, C1_8 & ~((bR << 1) & ALL))

    def get_dist_and_layers(self, pos, g, W, m):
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
        mD, mU, mR, mL = m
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

    def dist_cached(self, pos, g, W, m):
        d, _ = self.get_dist_and_layers(pos, g, W, m)
        return d

    def one_path_masks(self, pos, D, L, m):
        """Extract ONE shortest path (pD, pR) from pos using cached layers L in O(D)."""
        if D <= 0 or D >= 999:
            return 0, 0
        pD = pR = 0
        u = pos
        mD, mU, mR, mL = m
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

    def critical_wall_mask(self, pos, g, W, m, tl):
        """128-bit mask of walls cutting any shortest-path DAG edge within tl steps of pos."""
        D, L = self.get_dist_and_layers(pos, g, W, m)
        if D <= 0 or D >= 999:
            return 0
        steps = tl if tl < D else D
        mD, mU, mR, mL = m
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

    # --- wall-spam potential (legality-checked & cached) --------------------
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
        if n == 1:
            ck = (W << 8) | (pv << 1) | a
            r = self.pcache.get(ck)
            if r is not None:
                return r
            m = self.masks()
            d0, _ = self.get_dist_and_layers(pv, gv, W, m)
            if d0 <= 1 or d0 >= 999:
                self.pcache[ck] = 0
                return 0
            wm = self.critical_wall_mask(pv, gv, W, m, 99)
            pa = self.pos[a]
            ga = self.goals[a]
            dA, LA = self.get_dist_and_layers(pa, ga, W, m)
            paD, paR = self.one_path_masks(pa, dA, LA, m)
            bD = self.bD
            bR = self.bR
            bd = d0 + 1   # need d - d0 - 1 >= 1 -> d >= d0 + 2
            best = 0
            skipped_illegal = False
            while wm:
                low = wm & -wm
                wm ^= low
                idx = low.bit_length() - 1
                if W & CONF[idx]:
                    continue
                nbD = bD ^ WALL_D[idx]
                nbR = bR ^ WALL_R[idx]
                nmD = R0_7 & ~nbD
                nmU = R1_8 & ~((nbD << 9) & ALL)
                nmR = C0_7 & ~nbR
                nmL = C1_8 & ~((nbR << 1) & ALL)
                d = dist_fast(pv, gv, nmD, nmU, nmR, nmL)
                if d >= 999 or d <= bd:
                    continue
                # Verify wall does not illegally trap player a
                if two_contacts(idx, W) and ((WALL_D[idx] & paD) or (WALL_R[idx] & paR)):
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

        # General KS > 1 path (if tuned to KS >= 2)
        ck = (W, pv, a, n)
        r = self.pcache.get(ck)
        if r is not None:
            return r
        m0 = self.masks()
        d0 = self.dist_cached(pv, gv, W, m0)
        best = 0
        placed = []
        for k in range(1, n + 1):
            m = self.masks()
            wm = self.critical_wall_mask(pv, gv, self.W, m, 99)
            bi = -1
            bd = -1
            bD, bR, curW = self.bD, self.bR, self.W
            while wm:
                low = wm & -wm
                wm ^= low
                idx = low.bit_length() - 1
                if curW & CONF[idx]:
                    continue
                nbD = bD ^ WALL_D[idx]
                nbR = bR ^ WALL_R[idx]
                d = dist_fast(pv, gv, R0_7 & ~nbD, R1_8 & ~((nbD << 9) & ALL),
                              C0_7 & ~nbR, C1_8 & ~((nbR << 1) & ALL))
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

    # --- wall candidate generators ------------------------------------------
    def scored_walls_and_funnels(self, s, m, dS, dO, tl, kmax, n_funnels=3):
        """Return (gain_walls, funnel_walls) for side s.
        gain_walls: [(score, idx, nO, nS)] with nO - dO >= 1.
        funnel_walls: [(idx, nO, nS)] with nO == dO, nS == dS, structural/proximate.
        """
        o = 1 - s
        op = self.pos[o]
        me = self.pos[s]
        gO = self.goals[o]
        gS = self.goals[s]
        W = self.W
        bD = self.bD
        bR = self.bR
        p = self.p
        WL = p["WL"]
        AW = p["AW"]
        PW = p["PW"]
        WT = p["WT"]
        orow, ocol = divmod(op, 9)

        # Single-shortest-path mask for me -> O(1) bypass for ~80% of nS checks
        _, LS = self.get_dist_and_layers(me, gS, W, m)
        pD, pR = self.one_path_masks(me, dS, LS, m)

        wm = self.critical_wall_mask(op, gO, W, m, tl)
        gains = []
        funnels = []

        while wm:
            low = wm & -wm
            wm ^= low
            idx = low.bit_length() - 1
            if W & CONF[idx]:
                continue
            wd = WALL_D[idx]
            wr = WALL_R[idx]
            nbD = bD ^ wd
            nbR = bR ^ wr
            nmD = R0_7 & ~nbD
            nmU = R1_8 & ~((nbD << 9) & ALL)
            nmR = C0_7 & ~nbR
            nmL = C1_8 & ~((nbR << 1) & ALL)

            nO = dist_fast(op, gO, nmD, nmU, nmR, nmL)
            if nO >= 999:
                continue
            do_gain = nO - dO

            if do_gain >= 1:
                if (wd & pD) or (wr & pR):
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
                # Zero-immediate-gain funnel/setup wall on opponent's shortest-path DAG
                t_cnt = _popcount(W & TOUCH_ALL[idx])
                b_cnt = 1 if HAS_BORDER[idx] else 0
                mdist = abs(_WR[idx] - orow) + abs(_WC[idx] - ocol)
                if t_cnt == 0 and b_cnt == 0 and mdist > 2.5:
                    continue
                if (wd & pD) or (wr & pR):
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
        v = 1 - a
        pv = self.pos[v]
        gv = self.goals[v]
        m0 = self.masks()
        dv = self.dist_cached(pv, gv, self.W, m0)
        if dv <= 1 or dv >= 999:
            return []
        pairs = []
        wm1 = self.critical_wall_mask(pv, gv, self.W, m0, ts)
        while wm1:
            low1 = wm1 & -wm1
            wm1 ^= low1
            x = low1.bit_length() - 1
            if self.W & CONF[x]:
                continue
            self.toggle(x)
            ma = self.masks()
            da = self.dist_cached(pv, gv, self.W, ma)
            if da < 999:
                wm2 = self.critical_wall_mask(pv, gv, self.W, ma, ts)
                bD, bR, curW = self.bD, self.bR, self.W
                while wm2:
                    low2 = wm2 & -wm2
                    wm2 ^= low2
                    y = low2.bit_length() - 1
                    if curW & CONF[y]:
                        continue
                    nbD = bD ^ WALL_D[y]
                    nbR = bR ^ WALL_R[y]
                    db = dist_fast(pv, gv, R0_7 & ~nbD, R1_8 & ~((nbD << 9) & ALL),
                                   C0_7 & ~nbR, C1_8 & ~((nbR << 1) & ALL))
                    if db < 999 and db - dv >= 3:
                        pairs.append((db - dv, da - dv, x, y))
            self.toggle(x)
        pairs.sort(key=lambda t: t[0], reverse=True)
        return pairs[:max_n]

    def chain_defense(self, s, dS, dO):
        """Defend against opponent's next wall touching any existing wall or board border."""
        o = 1 - s
        me = self.pos[s]
        op = self.pos[o]
        gS = self.goals[s]
        gO = self.goals[o]
        W = self.W
        bD = self.bD
        bR = self.bR
        m0 = self.masks()
        _, LO = self.get_dist_and_layers(op, gO, W, m0)
        poD, poR = self.one_path_masks(op, dO, LO, m0)
        _, LS = self.get_dist_and_layers(me, gS, W, m0)
        psD, psR = self.one_path_masks(me, dS, LS, m0)

        cg = self.p["CG"]
        wm = self.critical_wall_mask(me, gS, W, m0, self.p["TL"])
        threats = []
        while wm:
            low = wm & -wm
            wm ^= low
            y = low.bit_length() - 1
            if W & CONF[y]:
                continue
            if not (HAS_BORDER[y] or (W & TOUCH_ALL[y])):
                continue
            nbD = bD ^ WALL_D[y]
            nbR = bR ^ WALL_R[y]
            nmD = R0_7 & ~nbD
            nmU = R1_8 & ~((nbD << 9) & ALL)
            nmR = C0_7 & ~nbR
            nmL = C1_8 & ~((nbR << 1) & ALL)
            d = dist_fast(me, gS, nmD, nmU, nmR, nmL)
            if 999 > d - dS >= cg:
                if not two_contacts(y, W) or not ((WALL_D[y] & poD) or (WALL_R[y] & poR)) or dist_fast(op, gO, nmD, nmU, nmR, nmL) < 999:
                    threats.append((d - dS, y))
        threats.sort(reverse=True)
        out = []
        seen = set()
        for _, y in threats[:self.p["CN"]]:
            for slot in CONF_SLOTS[y]:
                if slot in seen or (W & CONF[slot]):
                    continue
                seen.add(slot)
                wd = WALL_D[slot]
                wr = WALL_R[slot]
                nbD = bD ^ wd
                nbR = bR ^ wr
                nmD = R0_7 & ~nbD
                nmU = R1_8 & ~((nbD << 9) & ALL)
                nmR = C0_7 & ~nbR
                nmL = C1_8 & ~((nbR << 1) & ALL)
                if (wd & psD) or (wr & psR):
                    nS = dist_fast(me, gS, nmD, nmU, nmR, nmL)
                    if nS > dS:
                        continue
                else:
                    nS = dS
                if (wd & poD) or (wr & poR):
                    nO = dist_fast(op, gO, nmD, nmU, nmR, nmL)
                    if nO >= 999:
                        continue
                else:
                    nO = dO
                out.append((slot, nO, nS))
        return out

    def extra_walls(self, s, dS, dO, ts=None):
        """Prophylactic walls breaking opponent's 2-wall traps against s."""
        o = 1 - s
        me = self.pos[s]
        op = self.pos[o]
        gS = self.goals[s]
        gO = self.goals[o]
        W = self.W
        bD = self.bD
        bR = self.bR
        m0 = self.masks()
        _, LO = self.get_dist_and_layers(op, gO, W, m0)
        poD, poR = self.one_path_masks(op, dO, LO, m0)
        _, LS = self.get_dist_and_layers(me, gS, W, m0)
        psD, psR = self.one_path_masks(me, dS, LS, m0)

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
        for slot, _ in sorted(defense.items(), key=lambda kv: kv[1], reverse=True)[:4]:
            if W & CONF[slot]:
                continue
            wd = WALL_D[slot]
            wr = WALL_R[slot]
            nbD = bD ^ wd
            nbR = bR ^ wr
            nmD = R0_7 & ~nbD
            nmU = R1_8 & ~((nbD << 9) & ALL)
            nmR = C0_7 & ~nbR
            nmL = C1_8 & ~((nbR << 1) & ALL)
            if (wd & psD) or (wr & psR):
                nS = dist_fast(me, gS, nmD, nmU, nmR, nmL)
                if nS > dS:
                    continue
            else:
                nS = dS
            if (wd & poD) or (wr & poR):
                nO = dist_fast(op, gO, nmD, nmU, nmR, nmL)
                if nO >= 999:
                    continue
            else:
                nO = dO
            out.append((slot, nO, nS))
        return out

    def offense_walls(self, s, dS, dO, ts=None):
        """Setup walls for 2-wall traps against the opponent."""
        o = 1 - s
        me, op = self.pos[s], self.pos[o]
        gS, gO = self.goals[s], self.goals[o]
        W = self.W
        bD, bR = self.bD, self.bR
        m0 = self.masks()
        _, LS = self.get_dist_and_layers(me, gS, W, m0)
        psD, psR = self.one_path_masks(me, dS, LS, m0)
        out, seen = [], set()
        for _, _, x, _ in self.find_trap_pairs(s, self.p["TS"] if ts is None else ts, self.p["ON"]):
            if x in seen or (W & CONF[x]):
                continue
            seen.add(x)
            wd = WALL_D[x]
            wr = WALL_R[x]
            nbD = bD ^ wd
            nbR = bR ^ wr
            nmD = R0_7 & ~nbD
            nmU = R1_8 & ~((nbD << 9) & ALL)
            nmR = C0_7 & ~nbR
            nmL = C1_8 & ~((nbR << 1) & ALL)
            if (wd & psD) or (wr & psR):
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

    # --- PVS negamax alpha-beta ---------------------------------------------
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
        m = self.masks()

        # Immediate 1-ply win check (incl. jumps from distance 2)
        moves = None
        if dS <= 2:
            moves = pawn_moves(me, op, m)
            for d in moves:
                if d // 9 == gS:
                    return BOT_WIN - ply

        # Repetition detection since last irreversible wall placement
        wkey = self.zob ^ (ZT if s else 0)
        key = wkey ^ ZB[0][barr[0]] ^ ZB[1][barr[1]]
        pk = self.path_keys
        for i in range(ply - 2, wall_ply - 1, -2):
            if pk[i] == key:
                return 0
        pk[ply] = key

        # Leaf evaluation or dO == 1 threat extension
        if depth <= 0:
            if dO == 1 and ply < self.ext_ply:
                depth = 1
            else:
                ev = evaluate_int(dS, dO, barr[s], barr[o], me, op)
                ws = self._ws_i
                if ws and (barr[0] or barr[1]):
                    lm = self._lm_i
                    if lm > 0 and (ev + lm <= alpha or ev - lm >= beta):
                        return ev
                    ev += ws * (self.potential(s) - self.potential(o))
                return ev

        # Transposition table lookup
        ttmove = None
        orig_alpha = alpha
        ent = self.tt.get(key)
        if ent is not None:
            edepth, eflag, ev, ttmove = ent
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
        tried_pawn = -1
        gO = self.goals[o]

        # 1. Try TT wall move FIRST (before pawn moves or wall generation!)
        if ttmove is not None and ttmove >= 100 and barr[s] > 0:
            idx = ttmove - 100
            if 0 <= idx < 128 and not (self.W & CONF[idx]):
                nbD = self.bD ^ WALL_D[idx]
                nbR = self.bR ^ WALL_R[idx]
                nmD = R0_7 & ~nbD
                nmU = R1_8 & ~((nbD << 9) & ALL)
                nmR = C0_7 & ~nbR
                nmL = C1_8 & ~((nbR << 1) & ALL)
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
                                if ent is None or depth >= ent[0]:
                                    self.tt[key] = (depth, 1, sv, bestmove)
                                return best

        # 2. Pawn moves (ordered via O(1) cached distance layers)
        if moves is None:
            moves = pawn_moves(me, op, m)
        W_cur = self.W
        pm = [(self.dist_cached(d, gS, W_cur, m), d) for d in moves]
        pm.sort()
        if ttmove is not None and ttmove < 100:
            for i in range(len(pm)):
                if pm[i][1] == ttmove:
                    if i:
                        pm.insert(0, pm.pop(i))
                    break

        zp = ZP[s]
        for nd, dest in pm:
            if dest == tried_pawn:
                continue
            pos[s] = dest
            self.zob ^= zp[me] ^ zp[dest]
            if move_num == 0:
                v = -self.search(o, dO, nd, depth - 1, -beta, -alpha, ply + 1, is_pv, wall_ply)
            else:
                v = -self.search(o, dO, nd, depth - 1, -alpha - 1, -alpha, ply + 1, False, wall_ply)
                if not self.aborted and v > alpha and v < beta:
                    v = -self.search(o, dO, nd, depth - 1, -beta, -alpha, ply + 1, True, wall_ply)
            self.zob ^= zp[me] ^ zp[dest]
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

        # 3. Wall moves (PVS + safe LMR + killers/history)
        if barr[s] > 0 and alpha < beta:
            p = self.p
            kmax = p["KD"] if depth >= 4 else (p["K"] if depth >= 2 else p["K1"])
            if p["DK"] and barr[0] + barr[1] <= p["DT"]:
                kmax += p["DK"]
            cached = self.wcache.get(wkey)
            if cached is None:
                kcap = max(p["K"], p["K1"], p["KD"]) + p["DK"]
                cached = self.scored_walls_and_funnels(s, m, dS, dO, p["TL"], kcap, 3)
                self.wcache[wkey] = cached
            gain_all, funnels = cached
            lst = gain_all[:kmax]

            k1 = self.killer1[ply]
            k2 = self.killer2[ply]
            h = self.hist[s]
            if len(lst) > 1:
                # Lightweight ordering: killers first, then history-boosted score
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
            for _, idx, nO, nS in lst:
                if idx in seen:
                    continue
                if dO == 1 and nO <= 1:
                    continue
                seen.add(idx)
                self.toggle(idx)
                barr[s] -= 1
                do_lmr = (not is_pv and depth >= 3 and wall_i >= 3 and dO > 2
                          and (nO - dO) < 3 and idx != k1 and idx != k2)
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
                            h[idx] += depth * depth
                            if h[idx] > 1000000:
                                for j in range(128):
                                    h[j] >>= 1
                            break

            # 4. Prophylactic, chain-defense, 2-wall offense, and funnel walls at shallow plies
            if dO > 1 and ply <= p["XP"] and depth >= 2 and alpha < beta:
                ex = self.xcache.get(wkey)
                if ex is None:
                    ex = self.extra_walls(s, dS, dO)
                    if p["CD"]:
                        ex = ex + self.chain_defense(s, dS, dO)
                    self.xcache[wkey] = ex
                extra_list = ex
                if p["OT"] and depth >= p["OD"] and barr[s] >= 2:
                    ck = (wkey, 3)
                    of = self.xcache.get(ck)
                    if of is None:
                        of = self.offense_walls(s, dS, dO)
                        self.xcache[ck] = of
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
                    do_lmr = (not is_pv and depth >= 3 and wall_i >= 3 and idx != k1 and idx != k2)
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
            return evaluate_int(dS, dO, barr[s], barr[o], me, op)

        flag = 2 if best <= orig_alpha else (1 if best >= beta else 0)
        sv = best + ply if best > MATE_T else (best - ply if best < -MATE_T else best)
        if bestmove is None and ent is not None:
            bestmove = ent[3]
        if ent is None or depth >= ent[0] or flag == 0:
            self.tt[key] = (depth, flag, sv, bestmove)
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
        self.killer1 = [-1] * 64
        self.killer2 = [-1] * 64
        # Age history table across turns
        for s_i in (0, 1):
            hs = self.hist[s_i]
            for j in range(128):
                hs[j] >>= 1

        # Bounded cache cleanup
        if len(self.tt) > TT_MAX:
            self.tt.clear()
        if len(self.wcache) > WC_MAX:
            self.wcache.clear()
        if len(self.xcache) > EX_MAX:
            self.xcache.clear()
        if len(self.dcache) > DC_MAX:
            self.dcache.clear()

        m = self.masks()
        gM = self.goals[0]
        gO = self.goals[1]

        # Official legal moves are authoritative at root
        legal = obs.get("legal_moves")
        if legal:
            cells = [mv[0] * 9 + mv[1] for mv in legal]
        else:
            cells = pawn_moves(me, op, m)

        # 1. Immediate 1-ply win
        for c in cells:
            if c // 9 == gM:
                _note_pos(obs, me)
                LAST_INFO = {"score": BOT_WIN / SCALE, "depth": 0, "nodes": 0, "root": []}
                return {"type": "move", "to": [c // 9, c % 9]}

        # 2. Instant optimal Turn-0 opening (empty board, standard start)
        if self.W == 0 and me == 76 and op == 4 and gM == 0 and self.barr[0] == 10 and self.barr[1] == 10:
            if 67 in cells:
                _note_pos(obs, me)
                LAST_INFO = {"score": 0.0, "depth": 0, "nodes": 0, "root": []}
                return {"type": "move", "to": [7, 4]}

        dMe = self.dist_cached(me, gM, self.W, m)
        dOp = self.dist_cached(op, gO, self.W, m)

        # Seed root key for in-tree repetition detection
        root_key = self.zob ^ ZB[0][self.barr[0]] ^ ZB[1][self.barr[1]]
        self.path_keys[0] = root_key

        kr_i = int(round(p["KR"] * SCALE))
        vd_i = int(round(p["VD"] * SCALE))
        wb_i = int(round(p["WB"] * SCALE))

        hist_cells = _history(obs, me)
        root = []
        for c in cells:
            nd = self.dist_cached(c, gM, self.W, m)
            if nd >= 999:
                continue
            bonus = 0
            if c in hist_cells:
                bonus -= (kr_i * (4 - hist_cells.index(c))) // 4
            fwd = nd < dMe
            if fwd:
                bonus += vd_i
            root.append({"t": "m", "dest": c, "idx": -1, "dS": dOp, "dO": nd, "bonus": bonus,
                         "s": 0, "raw": 0, "ok": -INF, "ok_raw": -INF, "fwd": fwd, "pri": -nd})

        if self.barr[0] > 0:
            allowed = None
            lw = obs.get("legal_walls")
            if lw is not None:
                allowed = set()
                for w in lw:
                    allowed.add((0 if w["orientation"] == "H" else 64) + w["row"] * 8 + w["col"])
            seen = set()
            gains, funnels = self.scored_walls_and_funnels(0, m, dMe, dOp, 99, 16, 3)
            for gain, idx, nO, nS in gains:
                if allowed is not None and idx not in allowed:
                    continue
                if dOp == 1 and nO <= 1:
                    continue
                seen.add(idx)
                root.append({"t": "w", "dest": -1, "idx": idx, "dS": nO, "dO": nS, "bonus": wb_i,
                             "s": 0, "raw": 0, "ok": -INF, "ok_raw": -INF, "fwd": False, "pri": gain - 100})
            if dOp > 1:
                rx = self.extra_walls(0, dMe, dOp, ts=max(4, p["TS"]))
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
                                 "s": 0, "raw": 0, "ok": -INF, "ok_raw": -INF, "fwd": False, "pri": -200})

        if not root:
            return _fallback(obs)
        root.sort(key=lambda r: r["pri"], reverse=True)
        if len(root) == 1:
            LAST_INFO = {"score": 0.0, "depth": 0, "nodes": 0, "root": []}
            return self._action(root[0], me, obs)

        def eval_root_move(r, depth, a_raw, b_raw, is_pv_call):
            if r["t"] == "m":
                self.pos[0] = r["dest"]
                self.zob = zob_base ^ ZP[0][me] ^ ZP[0][r["dest"]]
                sc = -self.search(1, r["dS"], r["dO"], depth - 1, -b_raw, -a_raw, 1, is_pv_call, 0)
                self.pos[0] = me
                self.zob = zob_base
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
            cand = [r for r in pool if r["ok"] >= best_ok - 1000]
            for r in cand:
                if r["t"] == "m" and r["fwd"]:
                    return r
            return pool[0]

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
            if zero_walls and completed >= 16:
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

            # Remaining root moves with PVS (null-window probe, full re-search on fail-high)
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
                # Safe partial-iteration adoption: Move 0 already finished!
                if p["PA"] and completed >= 1 and len(done) >= 2:
                    best_done = max(done, key=lambda x: x["s"])
                    # Adopt if a move strictly beat Move 0 at this deeper depth, OR all fwd moves finished
                    fwd_ids = {id(x) for x in root if x["t"] == "m" and x["fwd"]}
                    done_ids = {id(x) for x in done}
                    if best_done is not r0 or fwd_ids.issubset(done_ids):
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
        return self._action(choice, me, obs)

    def _action(self, r, me, obs):
        _note_pos(obs, me)
        if r["t"] == "m":
            d = r["dest"]
            return {"type": "move", "to": [int(d // 9), int(d % 9)]}
        idx = r["idx"]
        v = idx >= 64
        rc = idx - 64 if v else idx
        return {"type": "wall", "orientation": "V" if v else "H", "row": int(rc // 8), "col": int(rc % 8)}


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