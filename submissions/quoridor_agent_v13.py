"""Wrongway / Quoridor agent (v7) - single file, pure Python stdlib only.

Submission entry point: choose_action(observation) -> action dict

Key upgrades over v3:
  * Zero-cost incremental bitboard movement masks (mD, mU, mR, mL) + bitboard distance cache.
  * Exact Single-Shortest-Path wall theorem + O(1) self-path intersection check (4x-8x faster
    wall generation & potential(), with no blind spot beyond TL=6).
  * Fixed illegal/self-harm wall bug in potential().
  * Modern alpha-beta search: Horizontal-mirror canonical TT with depth-preferred replacement,
    TT-move-first staged generation, Principal Variation Search (PVS), Aspiration Windows,
    Late Move Reductions (LMR), 2-slot Killer heuristic, and History heuristic.
  * Exact 0-wall race adjudication (asymmetric jump-safe bounds) + bounded jump-contact
    quiescence extension + contact-zone tactical walls + relaxed defensive wall filter.
  * Wall-change-aware oscillation memory + safe partial-iteration commit + verified opening march.
  * Full compatibility with existing training/tuning hooks (fit_eval, spsa_tune, pack_submission).
"""

from time import perf_counter
import gc

gc.disable()

# <<PARAMS_BEGIN>>
PARAMS = {
    "WB": 34.48, "KR": 210.717, "VD": 54.255, "NM": 17.085,
    "K": 10, "K1": 6, "KD": 6, "TL": 12, "XP": 2, "TS": 4, "TF": 0.35,
    "XT": 2, "PA": 1, "WL": 1.281, "AW": 0.579, "PW": 0.12, "WT": 0.197,
    "WS": 40.0, "KS": 1, "LZ": 4.0, "CD": 1, "CG": 2, "CN": 3,
    "OT": 1, "ON": 5, "OD": 3, "DK": 4, "DT": 6,
    "LMR": 1, "ASP": 75.0, "CW": 1,
}
# <<PARAMS_END>>
# <<EVAL_BEGIN>>
EVAL_W = [
    -27.528, 94.729, 85.834, 47.713, 280.907, 73.887, -49.586, -6.522,
    -6.893, 76.755, -11.768, 35.182, -4.986, 4.237, -44.217, 71.311,
]
# <<EVAL_END>>

_DEFAULTS = {
    "WB": 34.48, "KR": 210.717, "VD": 54.255, "NM": 17.085,
    "K": 10, "K1": 6, "KD": 6, "TL": 12, "XP": 2, "TS": 4, "TF": 0.35,
    "XT": 2, "PA": 1, "WL": 1.281, "AW": 0.579, "PW": 0.12, "WT": 0.197,
    "WS": 40.0, "KS": 1, "LZ": 4.0, "CD": 1, "CG": 2, "CN": 3,
    "OT": 1, "ON": 5, "OD": 3, "DK": 4, "DT": 6,
    "LMR": 1, "ASP": 75.0, "CW": 1,
}

N_FEATS = 16
TIME_HARD = 0.76      # seconds from choose_action entry (official limit 1.0 s)
NODE_LIMIT = 0        # >0: deterministic node budget for tuning
BOT_WIN = 100000.0
MATE_T = BOT_WIN - 1000.0
RACE_WIN = 50000.0
EPS = 1e-3
INF = float("inf")

TT_MAX = 320000
WC_MAX = 70000
EX_MAX = 25000
DC_MAX = 180000
SP_MAX = 50000
PC_MAX = 160000

LAST_INFO = {}

_popcount = int.bit_count if hasattr(int, "bit_count") else (lambda x: bin(x).count("1"))

# ----------------------------------------------------------------------------
# Bitboard primitives & precomputed tables
# Cell u = r*9 + c -> bit u.
# Wall slots: 0..63 = horizontal (r*8+c), 64..127 = vertical (64 + r*8+c).
# ----------------------------------------------------------------------------
ALL = (1 << 81) - 1
ROW = [((1 << 9) - 1) << (9 * r) for r in range(9)]
R0_7 = sum(ROW[:8])
R1_8 = sum(ROW[1:])
_COLM = [sum(1 << (9 * r + c) for r in range(9)) for c in range(9)]
C0_7 = sum(_COLM[:8])
C1_8 = sum(_COLM[1:])

WALL_D = [0] * 128
WALL_U = [0] * 128
WALL_R = [0] * 128
WALL_L = [0] * 128
WALL_BIT = [1 << i for i in range(128)]
CONF = [0] * 128
CONF_LIST = [() for _ in range(128)]

for _r in range(8):
    for _c in range(8):
        _i = _r * 8 + _c
        _wd = 3 << (_r * 9 + _c)
        WALL_D[_i] = _wd
        WALL_U[_i] = _wd << 9
        _wr = (1 << (_r * 9 + _c)) | (1 << ((_r + 1) * 9 + _c))
        WALL_R[64 + _i] = _wr
        WALL_L[64 + _i] = _wr << 1

        _m = (1 << _i) | (1 << (64 + _i))
        _cl = [64 + _i]
        if _c > 0:
            _m |= 1 << (_i - 1)
            _cl.append(_i - 1)
        if _c < 7:
            _m |= 1 << (_i + 1)
            _cl.append(_i + 1)
        CONF[_i] = _m
        CONF_LIST[_i] = tuple(_cl)

        _m = (1 << (64 + _i)) | (1 << _i)
        _cl = [_i]
        if _r > 0:
            _m |= 1 << (64 + _i - 8)
            _cl.append(64 + _i - 8)
        if _r < 7:
            _m |= 1 << (64 + _i + 8)
            _cl.append(64 + _i + 8)
        CONF[64 + _i] = _m
        CONF_LIST[64 + _i] = tuple(_cl)

# Precomputed edge -> touching walls tables
DOWN_EDGE_W = [() for _ in range(81)]
RIGHT_EDGE_W = [() for _ in range(81)]
for _u in range(81):
    _r, _c = divmod(_u, 9)
    if _r <= 7:
        DOWN_EDGE_W[_u] = tuple(_r * 8 + _wc for _wc in (_c, _c - 1) if 0 <= _wc <= 7)
    if _c <= 7:
        RIGHT_EDGE_W[_u] = tuple(64 + _wr * 8 + _c for _wr in (_r, _r - 1) if 0 <= _wr <= 7)

# Precomputed walls bordering each cell (for tactical contact-zone moves)
CELL_WALLS = [() for _ in range(81)]
for _u in range(81):
    _r, _c = divmod(_u, 9)
    _cw = []
    if _r <= 7:
        _cw.extend(DOWN_EDGE_W[_u])
    if _r >= 1:
        _cw.extend(DOWN_EDGE_W[_u - 9])
    if _c <= 7:
        _cw.extend(RIGHT_EDGE_W[_u])
    if _c >= 1:
        _cw.extend(RIGHT_EDGE_W[_u - 1])
    CELL_WALLS[_u] = tuple(dict.fromkeys(_cw))

# Wall adjacency bitmasks & coordinates
ADJ_MASK = [0] * 128
_WR = [0.0] * 128
_WC = [0.0] * 128
for _i in range(128):
    _j = _i % 64
    _WR[_i] = _j // 8 + 0.5
    _WC[_i] = _j % 8 + 0.5
    _am = 1 << ((_i + 64) % 128)
    if _i < 64:
        _c = _i % 8
        for _d in (-2, -1, 1, 2):
            if 0 <= _c + _d <= 7:
                _am |= 1 << (_i + _d)
    else:
        _r = (_i - 64) // 8
        for _d in (-2, -1, 1, 2):
            if 0 <= _r + _d <= 7:
                _am |= 1 << (_i + 8 * _d)
    ADJ_MASK[_i] = _am

# Horizontal mirror symmetry maps
MIR_CELL = [r * 9 + (8 - c) for r in range(9) for c in range(9)]
MIR_WALL = (
    [r * 8 + (7 - c) for r in range(8) for c in range(8)]
    + [64 + r * 8 + (7 - c) for r in range(8) for c in range(8)]
)

CELL_ROW = [u // 9 for u in range(81)]
CELL_COL = [u % 9 for u in range(81)]
CENTER_DIST = [abs((u % 9) - 4) for u in range(81)]

# Zobrist keys (normal + mirrored)
_seed = 0x9E3779B97F4A7C15


def _rand64():
    global _seed
    _seed = (_seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    return _seed ^ (_seed >> 29)


ZP = [[_rand64() for _ in range(81)] for _ in range(2)]
ZPM = [[ZP[p][MIR_CELL[u]] for u in range(81)] for p in range(2)]
ZW = [_rand64() for _ in range(128)]
ZWM = [ZW[MIR_WALL[w]] for w in range(128)]
ZB = [[_rand64() for _ in range(11)] for _ in range(2)]
ZT = _rand64()


def dist_raw(pos, goal, mD, mU, mR, mL):
    """Bitboard BFS distance from `pos` to `goal` bitmask. 999 if unreachable."""
    f = seen = 1 << pos
    if f & goal:
        return 0
    d = 0
    while True:
        n = (((f & mD) << 9) | ((f & mU) >> 9) | ((f & mR) << 1) | ((f & mL) >> 1)) & ~seen
        if not n:
            return 999
        d += 1
        if n & goal:
            return d
        seen |= n
        f = n


def shortest_path_raw(pos, goal, mD, mU, mR, mL):
    """Single-BFS shortest path extractor.
    Returns (distance, pathD_mask, pathR_mask, touching_walls_tuple).
    Every wall on the entire board that strictly increases dist(pos, goal)
    is mathematically guaranteed to be in touching_walls_tuple.
    """
    f = seen = 1 << pos
    if f & goal:
        return 0, 0, 0, ()
    fl = [f]
    while True:
        n = (((f & mD) << 9) | ((f & mU) >> 9) | ((f & mR) << 1) | ((f & mL) >> 1)) & ~seen
        if not n:
            return 999, 0, 0, ()
        fl.append(n)
        if n & goal:
            break
        seen |= n
        f = n
    D = len(fl) - 1
    hit = n & goal
    cur = (hit & -hit).bit_length() - 1
    pathD = 0
    pathR = 0
    edges = []
    for k in range(D - 1, -1, -1):
        prev = fl[k]
        if ((mU >> cur) & 1) and ((prev >> (cur - 9)) & 1):
            u = cur - 9
            pathD |= 1 << u
            edges.append(u)
            cur = u
        elif ((mD >> cur) & 1) and ((prev >> (cur + 9)) & 1):
            pathD |= 1 << cur
            edges.append(cur)
            cur = cur + 9
        elif ((mL >> cur) & 1) and ((prev >> (cur - 1)) & 1):
            u = cur - 1
            pathR |= 1 << u
            edges.append(100 + u)
            cur = u
        else:
            pathR |= 1 << cur
            edges.append(100 + cur)
            cur = cur + 1
    walls = []
    seen_w = set()
    for e in reversed(edges):
        ws = DOWN_EDGE_W[e] if e < 100 else RIGHT_EDGE_W[e - 100]
        for w in ws:
            if w not in seen_w:
                seen_w.add(w)
                walls.append(w)
    return D, pathD, pathR, tuple(walls)


def critical_dag_walls(pos, goal, mD, mU, mR, mL, tl):
    """Wall slots cutting any edge of pos's shortest-path DAG within `tl` steps (used for 2-wall traps)."""
    f = seen = 1 << pos
    if f & goal:
        return ()
    fl = [f]
    while True:
        n = (((f & mD) << 9) | ((f & mU) >> 9) | ((f & mR) << 1) | ((f & mL) >> 1)) & ~seen
        if not n:
            return ()
        fl.append(n)
        if n & goal:
            break
        seen |= n
        f = n
    D = len(fl) - 1
    bl = [goal]
    seen = f = goal
    for _ in range(D):
        n = (((f & mD) << 9) | ((f & mU) >> 9) | ((f & mR) << 1) | ((f & mL) >> 1)) & ~seen
        seen |= n
        f = n
        bl.append(n)
    dm = rm = 0
    lim = tl if tl < D else D
    for k in range(lim):
        a = fl[k] & bl[D - k]
        b = fl[k + 1] & bl[D - k - 1]
        dm |= (a & mD & (b >> 9)) | ((a & mU & (b << 9)) >> 9)
        rm |= (a & mR & (b >> 1)) | ((a & mL & (b << 1)) >> 1)
    out = []
    seen_w = set()
    while dm:
        low = dm & -dm
        dm ^= low
        for w in DOWN_EDGE_W[low.bit_length() - 1]:
            if w not in seen_w:
                seen_w.add(w)
                out.append(w)
    while rm:
        low = rm & -rm
        rm ^= low
        for w in RIGHT_EDGE_W[low.bit_length() - 1]:
            if w not in seen_w:
                seen_w.add(w)
                out.append(w)
    return tuple(out)


def pawn_moves(u, op, mD, mU, mR, mL):
    """Legal pawn destinations incl. straight jumps and forced diagonal hops."""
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


# ----------------------------------------------------------------------------
# Evaluation (side-to-move POV)
# ----------------------------------------------------------------------------
def features(dMe, dOp, wMe, wOp, me, op):
    diff = dOp - dMe
    wd = wMe - wOp
    race = 0.0
    if wMe == 0 and wOp == 0:
        race = 1.0 if dMe <= dOp else -1.0
    exh = (1.0 if wOp == 0 else 0.0) - (1.0 if wMe == 0 else 0.0)
    mc = CELL_COL[me]
    oc = CELL_COL[op]
    return [
        1.0,
        float(diff),
        float(wd),
        float((wMe if wMe < dOp else dOp) - (wOp if wOp < dMe else dMe)),
        race,
        exh,
        diff * (wMe + wOp) * 0.05,
        float(diff) if wMe == 0 else 0.0,
        float(diff) if wOp == 0 else 0.0,
        (dMe + dOp) * 0.03125,
        wd * (dMe if dMe < dOp else dOp) * 0.125,
        1.0 if (mc == 0 or mc == 8) else 0.0,
        1.0 if (oc == 0 or oc == 8) else 0.0,
        1.0 if abs(CELL_ROW[me] - CELL_ROW[op]) + abs(mc - oc) == 1 else 0.0,
        1.0 if dMe <= 3 else 0.0,
        1.0 if dOp <= 3 else 0.0,
    ]


def evaluate(dMe, dOp, wMe, wOp, me, op):
    """Hot-path inline dot product of EVAL_W and the 16 features."""
    W = EVAL_W
    diff = dOp - dMe
    wd = wMe - wOp
    s = W[0] + W[1] * diff + W[2] * wd
    s += W[3] * ((wMe if wMe < dOp else dOp) - (wOp if wOp < dMe else dMe))
    if wMe == 0:
        s += W[7] * diff
        if wOp == 0:
            s += W[4] if dMe <= dOp else -W[4]
        else:
            s -= W[5]
    elif wOp == 0:
        s += W[5]
    if wOp == 0:
        s += W[8] * diff
    s += W[6] * diff * (wMe + wOp) * 0.05
    s += W[9] * (dMe + dOp) * 0.03125
    s += W[10] * wd * (dMe if dMe < dOp else dOp) * 0.125
    mc = CELL_COL[me]
    oc = CELL_COL[op]
    if mc == 0 or mc == 8:
        s += W[11]
    if oc == 0 or oc == 8:
        s += W[12]
    if abs(CELL_ROW[me] - CELL_ROW[op]) + abs(mc - oc) == 1:
        s += W[13]
    if dMe <= 3:
        s += W[14]
    if dOp <= 3:
        s += W[15]
    return s


# ----------------------------------------------------------------------------
# Search Engine
# ----------------------------------------------------------------------------
class Engine:
    def __init__(self):
        self.tt = {}
        self.wcache = {}
        self.xcache = {}
        self.pcache = {}
        self.dcache = {}
        self.spcache = {}
        self.killer1 = [-1] * 64
        self.killer2 = [-1] * 64
        self.hist = [[0] * 128, [0] * 128]
        self.pos = [0, 0]
        self.barr = [10, 10]
        self.goals = [0, 8]
        self.goal_masks = [ROW[0], ROW[8]]
        self.goal_bits = [0, 1]
        self.mD = R0_7
        self.mU = R1_8
        self.mR = C0_7
        self.mL = C1_8
        self.W = 0
        self.zob = 0
        self.zob_m = 0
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
        self.pcache.clear()
        self.dcache.clear()
        self.spcache.clear()
        self.hist = [[0] * 128, [0] * 128]

    # --- incremental board state -----------------------------------------
    def toggle(self, idx):
        if idx < 64:
            self.mD ^= WALL_D[idx]
            self.mU ^= WALL_U[idx]
        else:
            self.mR ^= WALL_R[idx]
            self.mL ^= WALL_L[idx]
        self.W ^= WALL_BIT[idx]
        self.zob ^= ZW[idx]
        self.zob_m ^= ZWM[idx]

    def dist_c(self, W, pos, gbit, goal, mD, mU, mR, mL):
        key = (W << 8) | (pos << 1) | gbit
        d = self.dcache.get(key)
        if d is not None:
            return d
        d = dist_raw(pos, goal, mD, mU, mR, mL)
        if len(self.dcache) > DC_MAX:
            self.dcache.clear()
        self.dcache[key] = d
        return d

    def sp_c(self, W, pos, gbit, goal, mD, mU, mR, mL):
        key = (W << 8) | (pos << 1) | gbit
        res = self.spcache.get(key)
        if res is not None:
            return res
        res = shortest_path_raw(pos, goal, mD, mU, mR, mL)
        if len(self.spcache) > SP_MAX:
            self.spcache.clear()
        self.spcache[key] = res
        self.dcache[key] = res[0]
        return res

    # --- corrected & fast leaf wall-spam potential -----------------------
    def potential(self, a, da0, dv0):
        """Net tempo-adjusted wall threat of side `a` against opponent `v`."""
        n = self.barr[a]
        ks = self.p["KS"]
        if n > ks:
            n = ks
        if n <= 0:
            return 0
        v = 1 - a
        pv = self.pos[v]
        pa = self.pos[a]
        W = self.W
        ck = (W, pv, pa, a, n)
        r = self.pcache.get(ck)
        if r is not None:
            return r

        gv_bit = self.goal_bits[v]
        gv_mask = self.goal_masks[v]
        ga_bit = self.goal_bits[a]
        ga_mask = self.goal_masks[a]
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL

        if n == 1:
            d0, _, _, cand = self.sp_c(W, pv, gv_bit, gv_mask, mD, mU, mR, mL)
            _, aD, aR, _ = self.sp_c(W, pa, ga_bit, ga_mask, mD, mU, mR, mL)
            best = 0
            for idx in cand:
                if W & CONF[idx]:
                    continue
                nW = W | WALL_BIT[idx]
                if idx < 64:
                    nmD = mD ^ WALL_D[idx]
                    nmU = mU ^ WALL_U[idx]
                    d = self.dist_c(nW, pv, gv_bit, gv_mask, nmD, nmU, mR, mL)
                    if d >= 999 or d - d0 - 1 <= best:
                        continue
                    if WALL_D[idx] & aD:
                        da = self.dist_c(nW, pa, ga_bit, ga_mask, nmD, nmU, mR, mL)
                        if da >= 999:
                            continue
                        net = (d - d0) - (da - da0) - 1
                    else:
                        net = d - d0 - 1
                else:
                    nmR = mR ^ WALL_R[idx]
                    nmL = mL ^ WALL_L[idx]
                    d = self.dist_c(nW, pv, gv_bit, gv_mask, mD, mU, nmR, nmL)
                    if d >= 999 or d - d0 - 1 <= best:
                        continue
                    if WALL_R[idx] & aR:
                        da = self.dist_c(nW, pa, ga_bit, ga_mask, mD, mU, nmR, nmL)
                        if da >= 999:
                            continue
                        net = (d - d0) - (da - da0) - 1
                    else:
                        net = d - d0 - 1
                if net > best:
                    best = net
        else:
            d0 = dv0
            best = 0
            placed = []
            for k in range(1, n + 1):
                cW = self.W
                cmD, cmU, cmR, cmL = self.mD, self.mU, self.mR, self.mL
                _, _, _, cand = self.sp_c(cW, pv, gv_bit, gv_mask, cmD, cmU, cmR, cmL)
                _, aD, aR, _ = self.sp_c(cW, pa, ga_bit, ga_mask, cmD, cmU, cmR, cmL)
                bi = -1
                bd = -1
                for idx in cand:
                    if cW & CONF[idx]:
                        continue
                    nW = cW | WALL_BIT[idx]
                    if idx < 64:
                        nmD = cmD ^ WALL_D[idx]
                        nmU = cmU ^ WALL_U[idx]
                        d = self.dist_c(nW, pv, gv_bit, gv_mask, nmD, nmU, cmR, cmL)
                        if d >= 999 or d <= bd:
                            continue
                        if WALL_D[idx] & aD:
                            da = self.dist_c(nW, pa, ga_bit, ga_mask, nmD, nmU, cmR, cmL)
                            if da >= 999 or da > da0:
                                continue
                    else:
                        nmR = cmR ^ WALL_R[idx]
                        nmL = cmL ^ WALL_L[idx]
                        d = self.dist_c(nW, pv, gv_bit, gv_mask, cmD, cmU, nmR, nmL)
                        if d >= 999 or d <= bd:
                            continue
                        if WALL_R[idx] & aR:
                            da = self.dist_c(nW, pa, ga_bit, ga_mask, cmD, cmU, nmR, nmL)
                            if da >= 999 or da > da0:
                                continue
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

    # --- fast wall candidate generators ----------------------------------
    def scored_walls(self, s, dS, dO, max_edges, kmax):
        """Exact single-shortest-path interdiction walls for opponent of `s`, sorted by net gain."""
        o = 1 - s
        op = self.pos[o]
        me = self.pos[s]
        gO_bit = self.goal_bits[o]
        gO_mask = self.goal_masks[o]
        gS_bit = self.goal_bits[s]
        gS_mask = self.goal_masks[s]
        W = self.W
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL

        _, _, _, cand = self.sp_c(W, op, gO_bit, gO_mask, mD, mU, mR, mL)
        if len(cand) > max_edges * 2:
            cand = cand[: max_edges * 2]
        _, meD, meR, _ = self.sp_c(W, me, gS_bit, gS_mask, mD, mU, mR, mL)

        p = self.p
        WL = p["WL"]
        AW = p["AW"]
        PW = p["PW"]
        WT = p["WT"]
        orow = CELL_ROW[op]
        ocol = CELL_COL[op]
        out = []

        for idx in cand:
            if W & CONF[idx]:
                continue
            nW = W | WALL_BIT[idx]
            if idx < 64:
                nmD = mD ^ WALL_D[idx]
                nmU = mU ^ WALL_U[idx]
                nO = self.dist_c(nW, op, gO_bit, gO_mask, nmD, nmU, mR, mL)
                if nO >= 999 or nO <= dO:
                    continue
                if WALL_D[idx] & meD:
                    nS = self.dist_c(nW, me, gS_bit, gS_mask, nmD, nmU, mR, mL)
                    if nS >= 999:
                        continue
                else:
                    nS = dS
            else:
                nmR = mR ^ WALL_R[idx]
                nmL = mL ^ WALL_L[idx]
                nO = self.dist_c(nW, op, gO_bit, gO_mask, mD, mU, nmR, nmL)
                if nO >= 999 or nO <= dO:
                    continue
                if WALL_R[idx] & meR:
                    nS = self.dist_c(nW, me, gS_bit, gS_mask, mD, mU, nmR, nmL)
                    if nS >= 999:
                        continue
                else:
                    nS = dS

            gain = nO - dO
            sc = gain - WL * (nS - dS)
            if AW:
                sc += AW * _popcount(W & ADJ_MASK[idx])
            if PW:
                sc -= PW * (abs(_WR[idx] - orow) + abs(_WC[idx] - ocol))
            if WT:
                sc += WT * gain * gain
            out.append((sc, idx, nO, nS))

        out.sort(reverse=True)
        return out[:kmax]

    def find_trap_pairs(self, a, ts, max_n):
        """Find 2-wall traps by `a` against `v = 1-a` giving detour >= 3."""
        v = 1 - a
        pv = self.pos[v]
        pa = self.pos[a]
        gv_bit = self.goal_bits[v]
        gv_mask = self.goal_masks[v]
        ga_bit = self.goal_bits[a]
        ga_mask = self.goal_masks[a]
        W0 = self.W
        mD, mU, mR, mL = self.mD, self.mU, self.mR, self.mL

        dv = self.dist_c(W0, pv, gv_bit, gv_mask, mD, mU, mR, mL)
        outer = critical_dag_walls(pv, gv_mask, mD, mU, mR, mL, ts)
        pairs = []
        for x in outer:
            if W0 & CONF[x]:
                continue
            self.toggle(x)
            Wx = self.W
            xmD, xmU, xmR, xmL = self.mD, self.mU, self.mR, self.mL
            da, _, _, inner = self.sp_c(Wx, pv, gv_bit, gv_mask, xmD, xmU, xmR, xmL)
            if da < 999:
                # Inner wall y MUST increase dist beyond da -> exact single shortest path!
                lim = ts * 2 + 2
                if len(inner) > lim:
                    inner = inner[:lim]
                for y in inner:
                    if Wx & CONF[y]:
                        continue
                    nW = Wx | WALL_BIT[y]
                    if y < 64:
                        db = self.dist_c(nW, pv, gv_bit, gv_mask, xmD ^ WALL_D[y], xmU ^ WALL_U[y], xmR, xmL)
                    else:
                        db = self.dist_c(nW, pv, gv_bit, gv_mask, xmD, xmU, xmR ^ WALL_R[y], xmL