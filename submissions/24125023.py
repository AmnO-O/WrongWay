"""Atlas V16. Corpus-trained race value, selective alpha-beta and solved endgames."""
import time
from functools import lru_cache

FULL = (1 << 81) - 1
RIGHT_EDGE = sum(1 << (r*9+8) for r in range(9))
GOALS = ((1 << 9)-1, ((1 << 9)-1) << 72)
MATE = 100000
INF = 1000000
# Wall metadata: bit, orientation, row, column, blocked downward/right edges.
WALLS = tuple((1 << (r*8+c), o, r, c,
               (1 << (r*9+c)) | (1 << (r*9+c+(1 if o == 0 else 9))))
              for o in (0,1) for r in range(8) for c in range(8))


def spread(front, graph):
    down,up,right,left = graph
    return ((front & down)<<9) | ((front & up)>>9) | ((front & right)<<1) | ((front & left)>>1)


@lru_cache(maxsize=2048)
def graph(h,v):
    down=(1 << 72)-1
    right=FULL ^ RIGHT_EDGE
    for bits,o in ((h,0),(v,1)):
        while bits:
            b=bits & -bits
            k=b.bit_length()-1
            edges=WALLS[o*64+k][4]
            if o==0: down &= ~edges
            else: right &= ~edges
            bits-=b
    return down,down<<9,right,right<<1


@lru_cache(maxsize=1500)
def maps(h,v):
    g=graph(h,v)
    result=[]
    for goal in GOALS:
        front=seen=goal
        ds=[99]*81
        n=0
        while front:
            bits=front
            while bits:
                b=bits & -bits
                ds[b.bit_length()-1]=n
                bits-=b
            front=spread(front,g) & ~seen
            seen |= front
            n+=1
        result.append(tuple(ds))
    return tuple(result)


def neighbors(pos,g):
    b=1 << pos
    return tuple(pos+delta for mask,delta in zip(g,(9,-9,1,-1)) if b & mask)


@lru_cache(maxsize=6000)
def moves(h,v,pos,other):
    g=graph(h,v)
    out=[]
    for dest in neighbors(pos,g):
        if dest != other:
            out.append(dest)
            continue
        delta=other-pos
        beyond=other+delta
        adjacent=neighbors(other,g)
        if beyond in adjacent:
            out.append(beyond)
        else:
            for side in adjacent:
                if side != pos and abs(side-other) != abs(delta):
                    out.append(side)
    return tuple(sorted(set(out)))


def geometry(h,v,wall):
    b,o,r,c,_=wall
    if (h|v)&b: return False
    if o==0:
        return not h & (((b>>1) if c else 0) | ((b<<1) if c<7 else 0))
    return not v & ((b>>8)|(b<<8))


INDEXED_WALLS = tuple(enumerate(WALLS))


@lru_cache(maxsize=512)
def geometric_walls(h,v):
    """Geometry depends only on wall topology, not pawns, side or stock."""
    return tuple((k,wall) for k,wall in enumerate(WALLS) if geometry(h,v,wall))


@lru_cache(maxsize=5000)
def path_certificate(h,v,pos,pid):
    """Walls outside these masks preserve one entire shortest path.
    This certifies both unchanged distance and connectivity, without pruning.
    """
    ds=maps(h,v)[pid]
    g=graph(h,v)
    distance=ds[pos]
    hm=vm=0
    current=pos
    while ds[current] not in (0,99):
        dest=next(n for n in neighbors(current,g) if ds[n]==ds[current]-1)
        row,col=divmod(min(current,dest),9)
        if abs(current-dest)==9:
            if col<8: hm |= 1 << (row*8+col)
            if col>0: hm |= 1 << (row*8+col-1)
        else:
            if row<8: vm |= 1 << (row*8+col)
            if row>0: vm |= 1 << ((row-1)*8+col)
        current=dest
    return distance,hm,vm


@lru_cache(maxsize=8000)
def wall_distance(h,v,k,pos,pid):
    """Hypothetical child BFS using O(1) edge removal from the parent graph.
    Do not build/cache an entire topology for a wall never actually searched.
    """
    down,up,right,left=graph(h,v)
    edges=WALLS[k][4]
    if k<64:
        down &= ~edges
        up=down<<9
    else:
        right &= ~edges
        left=right<<1
    front=seen=1 << pos
    n=0
    goal=GOALS[pid]
    while front:
        if front & goal: return n
        front=(((front & down)<<9) | ((front & up)>>9) |
               ((front & right)<<1) | ((front & left)>>1)) & ~seen
        seen |= front
        n+=1
    return 99


def child(s,a):
    p,q,w,z,h,v,t=s
    if a<81:
        return (a,q,w,z,h,v,1) if t==0 else (p,a,w,z,h,v,0)
    b,o,_,_,_=WALLS[a-81]
    return (p,q,w-(t==0),z-(t==1),h|b if o==0 else h,v|b if o==1 else v,1-t)


def decode(obs):
    t=obs['player_id']
    own,opp=obs['you'],obs['opponent']
    p,q=(own,opp) if t==0 else (opp,own)
    h=sum(1 << (r*8+c) for r,c in obs['walls']['horizontal'])
    v=sum(1 << (r*8+c) for r,c in obs['walls']['vertical'])
    return (p['position'][0]*9+p['position'][1],q['position'][0]*9+q['position'][1],
            p['walls_remaining'],q['walls_remaining'],h,v,t)
_V7_NEAR=tuple(sum(1<<(r*8+c) for r in range(8) for c in range(8)
    if abs(2*r+1-2*(cell//9))+abs(2*c+1-2*(cell%9))<=6) for cell in range(81))
_V7_AHEAD=tuple(tuple(sum(1<<(r*8+c) for r in range(8) for c in range(8)
    if abs(2*r+1-2*(cell//9))+abs(2*c+1-2*(cell%9))<=8
    and (2*r+1-2*(cell//9))*(-1 if pid==0 else 1)>0) for cell in range(81)) for pid in (0,1))
_V7_CORRIDOR=tuple(tuple(sum(1<<a for a in range(q+9,p+1,9))
    if p>q and p%9==q%9 else 0 for q in range(81)) for p in range(81))
_V12_CAP=70.0
def _v12_evaluate(s):
    p,q,w,z,h,v,t=s
    ds=maps(h,v)
    m0=moves(h,v,p,q);m1=moves(h,v,q,p)
    e0=min((ds[0][a] for a in m0),default=ds[0][p])+1
    e1=min((ds[1][a] for a in m1),default=ds[1][q])+1
    d0=.7*e0+.3*ds[0][p];d1=.7*e1+.3*ds[1][q]
    f0=sum(ds[0][a]<ds[0][p] for a in m0)
    f1=sum(ds[1][a]<ds[1][q] for a in m1)
    raw_lead=d1-d0
    score=600.0*raw_lead/(5.0+abs(raw_lead))+(45*min(w,3)+22*max(0,w-3))-(45*min(z,3)+22*max(0,z-3))
    if w==0 and z:score-=50
    if z==0 and w:score+=50
    score+=10*(f0-f1)+2*(len(m0)-len(m1))
    score+=2*(abs(q%9-4)-abs(p%9-4))
    if e0<=2:score+=(3-e0)*95
    if e1<=2:score-=(3-e1)*95
    score=score if t==0 else -score
    original=int(max(-MATE//2,min(MATE//2,score+55)))
    if not w and not z: return original
    me,op=(p,q) if t==0 else (q,p)
    own,other=(w,z) if t==0 else (z,w)
    dm,do=(d0,d1) if t==0 else (d1,d0)
    em,eo=(e0,e1) if t==0 else (e1,e0)
    forward,opposing=(f0,f1) if t==0 else (f1,f0)
    ms,os=(m0,m1) if t==0 else (m1,m0)
    lead=do-dm
    near_me=_V7_NEAR[me];near_op=_V7_NEAR[op]
    ahead_me=_V7_AHEAD[t][me];ahead_op=_V7_AHEAD[1-t][op]
    can_me=int(own>0);can_op=int(other>0)
    unarmed=(int(other==0 and own>0)*max(-lead,0)-int(own==0 and other>0)*max(lead,0))/10
    parity=0.
    corridor=_V7_CORRIDOR[p][q]
    if corridor:
        gap=(p-q)//9
        if (graph(h,v)[1]&corridor)==corridor and ds[0][p]-ds[0][q]==gap and ds[1][q]-ds[1][p]==gap:
            parity=1. if gap%2 else -1.
    correction = ((-27.422766557902715)*(1.0) +
        (5.148078855378776)*(lead / 10) +
        (104.74467752093584)*((own - other) / 10) +
        (125.01047249546443)*(float(own >= 1) - float(other >= 1)) +
        (25.6346827801957)*(float(own >= 2) - float(other >= 2)) +
        (9.28883644950743)*(float(own >= 3) - float(other >= 3)) +
        (37.9310488473177)*(float(own >= 5) - float(other >= 5)) +
        (-30.333454735578943)*(float(own >= 8) - float(other >= 8)) +
        (209.20701764410904)*((own - other) * (dm + do) / 200) +
        (-47.149730209705794)*((can_me * max(0, 4 - do) - can_op * max(0, 4 - dm)) / 4) +
        (-159.38443178405066)*(unarmed) +
        (-52.12889587785945)*((forward - opposing) / 4) +
        (-8.508028682802383)*(float(forward == 1) - float(opposing == 1)) +
        (-186.11578657206897)*((len(ms) - len(os)) / 8) +
        (-83.35158352274551)*((abs(op % 9 - 4) - abs(me % 9 - 4)) / 4) +
        (52.543696331547835)*(((h & near_me).bit_count() * can_op - (h & near_op).bit_count() * can_me) / 8) +
        (133.22416314211614)*(((v & near_me).bit_count() * can_op - (v & near_op).bit_count() * can_me) / 8) +
        (-18.95051797218738)*(((h & ahead_me).bit_count() * can_op - (h & ahead_op).bit_count() * can_me) / 8) +
        (19.339043217651184)*(((v & ahead_me).bit_count() * can_op - (v & ahead_op).bit_count() * can_me) / 8) +
        (15.107265410276652)*((int(other == 0) * max(0, 3 - dm) - int(own == 0) * max(0, 3 - do)) / 3) +
        (-77.16150580599954)*((own - other) * min(10, abs(lead)) / 100) +
        (-28.38373568817493)*((ds[t][me] - em - (ds[1 - t][op] - eo)) / 2) +
        (-238.48892155824592)*((own - other) * (max(0, 6 - dm) + max(0, 6 - do)) / 120) +
        (50.406353721022214)*((max(0, 5 - dm) ** 2 - max(0, 5 - do) ** 2) / 25) +
        (5.690702632668417)*(parity))
    correction=max(-_V12_CAP,min(_V12_CAP,correction))
    return int(max(-MATE//2,min(MATE//2,original+correction)))


@lru_cache(maxsize=1000)
def route_pressure(h, v, origin, side):
    """Expected discounted edge hits by each wall on a shortest route.

    Split flow equally between all forward exits at each square. Parallel
    edges of one wall can both contribute. This orders moves, never proves
    that a route has been cut.
    """
    dist = maps(h, v)[side]
    grid = graph(h, v)
    frontier = {origin: 1.0}
    pressure = [0.0] * 128
    for ply in range(dist[origin]):
        following = {}
        for cell, weight in frontier.items():
            exits = [n for n in neighbors(cell, grid) if dist[n] < dist[cell]]
            for n in exits:
                part = weight / len(exits)
                following[n] = following.get(n, 0.0) + part
                row, col = divmod(min(cell, n), 9)
                hit = part / (1 + .18 * ply)
                if abs(n - cell) == 9:
                    if col < 8: pressure[8*row + col] += hit
                    if col > 0: pressure[8*row + col - 1] += hit
                else:
                    if row < 8: pressure[64 + 8*row + col] += hit
                    if row > 0: pressure[64 + 8*(row-1) + col] += hit
        frontier = following
    return pressure


def conflicts(k):
    orientation, anchor = divmod(k, 64)
    row, col = divmod(anchor, 8)
    result = [k, k ^ 64]
    if orientation == 0:
        if col: result.append(k-1)
        if col < 7: result.append(k+1)
    else:
        if row: result.append(k-8)
        if row < 7: result.append(k+8)
    return tuple(result)


CONFLICTS = tuple(conflicts(k) for k in range(128))


@lru_cache(maxsize=1024)
def open_anchors(h, v):
    return sum(1 << k for k, _ in geometric_walls(h, v))


@lru_cache(maxsize=3500)
def detours(h, v, pos, side):
    """Exact single-wall delays. Only anchors touching one witness can delay."""
    length, horizontal, vertical = path_certificate(h, v, pos, side)
    anchors = (horizontal | (vertical << 64)) & open_anchors(h, v)
    delays = {}
    while anchors:
        bit = anchors & -anchors
        anchors -= bit
        k = bit.bit_length()-1
        after = wall_distance(h, v, k, pos, side)
        if after != length:
            delays[k] = 99 if after == 99 else after-length
    return delays


def exposure(victim, attacker):
    best = second = 0
    for k, delay in victim.items():
        if delay == 99:
            continue
        gain = delay-attacker.get(k, 0)
        if gain > best:
            best, second = gain, best
        elif gain > second:
            second = gain
    return max(0, best-1) + .22*max(0, second-1)


@lru_cache(maxsize=1200)
def ranked_actions(s):
    t = s[-1]
    me, other = s[t], s[1-t]
    h, v = s[4:6]
    md = maps(h, v)[t]
    pawns = sorted(moves(h, v, me, other), key=lambda a: md[a])
    if not s[2+t]:
        return tuple(pawns), (), ()
    own_route = route_pressure(h, v, me, t)
    opp_route = route_pressure(h, v, other, 1-t)
    own_risk = detours(h, v, me, t)
    opp_risk = detours(h, v, other, 1-t)
    records = []
    threats = [0] * 128
    for k, _ in geometric_walls(h, v):
        theirs, ours = opp_risk.get(k, 0), own_risk.get(k, 0)
        if theirs == 99 or ours == 99:
            continue
        gain = theirs - ours
        threats[k] = max(0, -gain)
        records.append((k, gain, opp_route[k] - own_route[k]))
    scored, setups = [], []
    for k, gain, flow in records:
        # A crossing or overlapping placement can veto a future detour.
        veto = max(threats[i] for i in CONFLICTS[k] if i != k) if s[3-t] else 0
        setup = 64*flow + 38*min(veto, 5) + 100*min(gain, 0)
        scored.append((200*gain + setup, 81+k))
        if gain <= 0:
            setups.append((setup, 81+k))
    return tuple(pawns), tuple(a for _,a in sorted(scored, reverse=True)), tuple(a for _,a in sorted(setups, reverse=True))


def compact_actions(s, width):
    pawns, walls, setups = ranked_actions(s)
    # Every pawn stays in the list at every depth, including backward and
    # diagonal moves. Alpha-beta bounds may still terminate a node early.
    return tuple(dict.fromkeys(pawns[:1] + walls[:width] + pawns[1:] + setups[:max(1, width//3)]))


def race_index(p, q, t):
    return 2*(81*p + q) + t


STRIPES = sum(1 << (81*i) for i in range(81))


@lru_cache(maxsize=512)
def lift(cells, t):
    """Represent sets of (pawn0, pawn1) as bits indexed by 81*pawn0+pawn1."""
    if t:
        return cells * STRIPES
    return sum(FULL << (81*i) for i in range(81) if cells >> i & 1)


ACTIVE = (lift(FULL ^ GOALS[0],0) & lift(FULL ^ GOALS[1],1)
          & ~sum(1 << (82*i) for i in range(81)))


def predecessors(destinations, arcs):
    result = destinations & ACTIVE  # passing keeps both pawns stationary
    for offset, mask in arcs:
        result |= (destinations >> offset if offset > 0 else destinations << -offset) & mask
    return result


@lru_cache(maxsize=100)
def race_arcs(h, v):
    grid = graph(h,v)
    sides = [{},{}]
    for edge, delta in zip(grid, (9,-9,1,-1)):
        blocked = [0,0]
        for me in range(81):
            if not (edge >> me & 1):
                continue
            other = me + delta
            for t, idx in enumerate((81*me+other,81*other+me)):
                bit = 1 << idx
                blocked[t] |= bit
                for dest in moves(h,v,me,other):
                    step = dest-me
                    if step in (9,-9,1,-1):
                        continue
                    offset = step if t else 81*step
                    sides[t][offset] = sides[t].get(offset,0) | bit
        for t in (0,1):
            offset = delta if t else 81*delta
            sides[t][offset] = lift(edge,t) & ~blocked[t]
    return tuple(tuple((k, mask & ACTIVE) for k,mask in arcs.items()) for arcs in sides)


class RaceTable:
    def __init__(self, wins, losses):
        self.wins, self.losses = wins, losses

    def __getitem__(self, index):
        pair, t = divmod(index,2)
        bit = 1 << pair
        if self.wins[-1][t] & bit:
            levels, base, stride = self.wins, 1, 2
        elif self.losses[-1][t] & bit:
            levels, base, stride = self.losses, -2, -2
        else:
            return 0
        lo, hi = 0, len(levels)-1
        while lo < hi:
            mid = (lo+hi)//2
            if levels[mid][t] & bit:
                hi = mid
            else:
                lo = mid+1
        return base + stride*lo


def solve_layout(h, v, owner=None, options=()):
    arcs = race_arcs(h,v)
    direct = tuple(predecessors(lift(GOALS[t],t),arcs[t]) for t in (0,1))
    wins, losses = [], []
    # A win for the actor takes an odd number of plies, a loss an even number.
    # With one remaining wall, spending it enters a solved pawn-only board.
    last_child_level = max((len(table.wins)-1 for _,table in options), default=0)
    while True:
        i = len(wins)
        wall_wins = wall_escapes = 0
        for legal, table in options:
            enemy = 1-owner
            if i:
                wall_wins |= legal & table.losses[min(i-1,len(table.losses)-1)][enemy]
            wall_escapes |= legal & ~table.wins[min(i,len(table.wins)-1)][enemy]
        old_loss = losses[-1] if losses else (0,0)
        win = tuple(direct[t] | predecessors(old_loss[1-t],arcs[t]) |
                    (wall_wins if t==owner else 0) for t in (0,1))
        loss = tuple(ACTIVE & ~direct[t] & ~predecessors(ACTIVE ^ win[1-t],arcs[t])
                     & ~(wall_escapes if t==owner else 0) for t in (0,1))
        if wins and win == wins[-1] and loss == old_loss and i > last_child_level:
            return RaceTable(wins,losses)
        wins.append(win)
        losses.append(loss)


@lru_cache(maxsize=100)
def race_table(h,v):
    return solve_layout(h,v)


def reachable_cells(h,v,t):
    return sum(1 << i for i,d in enumerate(maps(h,v)[t]) if d != 99)


class LastWall:
    def __init__(self,h,v,owner):
        self.h, self.v, self.owner = h,v,owner
        self.options = {}
        self.remaining = list(geometric_walls(h,v))
        self.table = None

    def advance(self,deadline):
        while self.remaining:
            if time.perf_counter() >= deadline:
                return
            k,(b,orientation,*_) = self.remaining.pop()
            nh = self.h | b if orientation==0 else self.h
            nv = self.v | b if orientation else self.v
            legal = ACTIVE & lift(reachable_cells(nh,nv,0),0) & lift(reachable_cells(nh,nv,1),1)
            self.options[81+k] = (legal,race_table(nh,nv))
        if self.table is None and time.perf_counter() < deadline:
            self.table = solve_layout(self.h,self.v,self.owner,self.options.values())


def solved_action(s, horizon, table, options):
    p,q,_,_,h,v,t = s
    me = s[t]
    dist = maps(h,v)[t]
    bit = 1 << (81*p+q)
    targets = [(a, table) for a in (*moves(h,v,me,s[1-t]), me)]
    if s[2+t]:
        targets.extend((a, child_table) for a,(legal,child_table) in options.items() if legal & bit)
    best, selected = (-2,0,0,0), me
    for a, child_table in targets:
        if a < 81 and (1 << a) & GOALS[t]:
            return a
        dest = a if a < 81 else me
        nxt = race_index(dest,q,1) if t==0 else race_index(p,dest,0)
        reply = child_table[nxt]
        score = 0 if abs(reply)+1 > horizon else -reply
        rank = ((score>0)-(score<0), -score, int(a != me), -dist[dest])
        if rank > best:
            best, selected = rank, a
    return selected


def pawn_race(s, horizon):
    return solved_action(s,horizon,race_table(*s[4:6]),{})


# Fitted offline by tools/train_atlas_v16.py. Inference is standard library only.
VALUE_WEIGHTS = (-0.3929322, -0.5933155, 0.1087638, 0.5166504, 0.1111467, -0.0188323, -0.2180183, 0.0906103, 0.3263553, -0.1202261, -0.1069776, 0.3443977, 0.41317, -0.0753845, 0.1420354, 0.0193887, 0.3988267)


def side_features(s, side, distances):
    pos, rival = s[side], s[1-side]
    own, enemy = s[2+side], s[3-side]
    routes = distances[side]
    distance = routes[pos]
    destinations = moves(s[4], s[5], pos, rival)
    next_distance = min((routes[a] for a in destinations), default=distance)
    remaining = distance + distances[1-side][rival]
    return (
        distance, min(distance, 4), max(0, 3-distance)**2,
        int(distance == 1), distance - next_distance,
        sum(routes[a] < distance for a in destinations),
        len(destinations), abs(pos % 9 - 4),
        own, min(own, 4), int(own > 0), int(own > 1),
        min(own, 4) * min(remaining, 24) / 12,
        min(distance, 12) * int(enemy > 0),
        min(distance, 12) * min(enemy, 3) / 3,
        (distance - abs(pos // 9 - 8*side)) * int(enemy > 0),
        max(0, 5-distance) * int(enemy == 0),
    )


def race_features(s):
    distances = maps(*s[4:6])
    mine = side_features(s, s[-1], distances)
    theirs = side_features(s, 1-s[-1], distances)
    return tuple(a-b for a,b in zip(mine, theirs))


@lru_cache(maxsize=8000)
def evaluate(s):
    # The outcome model describes ordinary continuations. Account separately
    # for the legal one-wall replies that can change either route immediately.
    features = race_features(s)
    fitted = sum(w*x for w,x in zip(VALUE_WEIGHTS, features))
    side = s[-1]
    mine = detours(*s[4:6], s[side], side)
    other = detours(*s[4:6], s[1-side], 1-side)
    attack = min(8, exposure(other, mine)) if s[2+side] else 0
    danger = min(8, exposure(mine, other)) if s[3-side] else 0
    return int(.63 * _v12_evaluate(s) + 63*fitted - 14*features[0] +
               18*features[8] + 45*attack - 31*danger)


def race_payoff(mine, theirs, own_stock, other_stock):
    # Antisymmetric, monotone in each distance and wall reserve. Wall replies
    # with equal distance changes are equivalent ONLY in this shallow model.
    reserve = 84*(min(4,own_stock)-min(4,other_stock))
    reserve += 42*(max(0,own_stock-4)-max(0,other_stock-4))
    return 100*(theirs-mine) + reserve + 50*(max(0,3-mine)-max(0,3-theirs))


def reply_floor(s, remaining):
    """Worst next reply for the previous mover under the shallow race payoff."""
    enemy = s[-1]
    side = 1-enemy
    if s[0]<9 or s[1]>=72:
        return MATE, None
    if remaining<=0:
        return 0,None
    h,v=s[4:6]
    my,op = s[side],s[enemy]
    ds = maps(h,v)
    dm, de = ds[side][my],ds[enemy][op]
    own,other = s[2+side],s[2+enemy]
    # Passing is a legal reply. It dominates all quiet walls and walls which
    # solely lengthen the responder's own route in this monotone payoff.
    worst = 0 if remaining==1 else race_payoff(dm,de,own,other)
    reply = None
    for a in moves(h,v,op,my):
        if (1 << a) & GOALS[enemy]:
            return -MATE+2,a
        value = 0 if remaining==1 else race_payoff(dm,ds[enemy][a],own,other)
        if value<worst:
            worst,reply = value,a
    if other and remaining>1:
        vulnerable = detours(h,v,my,side)
        cost = detours(h,v,op,enemy)
        for k,delay in vulnerable.items():
            collateral = cost.get(k,0)
            if delay==99 or collateral==99:
                continue
            value = race_payoff(dm+delay,de+collateral,own,other-1)
            if value<worst:
                worst,reply = value,81+k
    return worst,reply


class RouteSearch:
    def __init__(self, budget=.72):
        self.budget = budget
        self.history = {}
        self.hints = {}
        self.last_turn = -1
        self.last_wall = None

    def clock(self):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError

    def search(self, s, depth, alpha, beta, ply):
        self.nodes += 1
        if self.nodes % 16 == 0:
            self.clock()
        t = s[-1]
        if s[0] < 9 or s[1] >= 72:
            return -MATE + ply
        if ply >= self.horizon:
            return 0
        if self.final_phase and not any(s[2:4]) and s[4:6] != self.race_layout:
            self.clock()
            race = race_table(*s[4:6])[race_index(s[0], s[1], t)]
            if not race or abs(race) > self.horizon-ply:
                return 0
            return MATE-ply-race if race>0 else -MATE+ply-race
        if self.race is not None and s[4:6] == self.race_layout:
            race = self.race[race_index(s[0], s[1], t)]
            left = self.horizon - ply
            if not any(s[2:4]):
                if not race or abs(race) > left:
                    return 0
                return MATE-ply-race if race > 0 else -MATE+ply-race
            # A player with walls can always follow a proven pawn-only win
            # against an empty stock. Its mate distance is an upper bound.
            if race and abs(race) <= left:
                if race > 0 and not s[3-t]:
                    return MATE//2-ply-race
                if race < 0 and not s[2+t]:
                    return -MATE//2+ply-race
        pm = moves(s[4], s[5], s[t], s[1-t])
        if any((1 << a) & GOALS[t] for a in pm):
            return MATE - ply - 1
        if depth == 0:
            return evaluate(s)
        key = (s, depth, ply)
        entry = self.tt.get(key)
        if entry:
            value, bound = entry
            if bound == 0 or (bound == 1 and value >= beta) or (bound == -1 and value <= alpha):
                return value
        opening_alpha = alpha
        # Search every legal defense against a one-ply goal, even a quiet wall.
        danger = any((1 << a) & GOALS[1-t] for a in moves(s[4], s[5], s[1-t], s[t]))
        if danger:
            pawns, walls, _ = ranked_actions(s)
            actions = pawns + walls
        else:
            actions = compact_actions(s, 5 if depth == 1 else 9)
        refutation = self.root_replies.get(s)
        if refutation is not None and refutation not in actions:
            actions = (refutation,) + tuple(actions)
        hint = self.hints.get(s,refutation)
        if hint in actions:
            actions = (hint,) + tuple(a for a in actions if a != hint)
        if not actions:
            return -self.search((*s[:-1], 1-t), depth-1, -beta, -alpha, ply+1)
        best = -INF
        for index, action in enumerate(actions):
            nxt = child(s, action)
            # Scout late walls first. Re-search every improvement at full
            # depth before using it as a new principal variation.
            if depth >= 3 and index >= 4 and action >= 81 and not danger:
                value = -self.search(nxt, depth-2, -alpha-1, -alpha, ply+1)
                if value > alpha:
                    value = -self.search(nxt, depth-1, -beta, -alpha, ply+1)
            else:
                value = -self.search(nxt, depth-1, -beta, -alpha, ply+1)
            if value > best:
                best, self.hints[s] = value, action
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        self.tt[key] = (best, -1 if best <= opening_alpha else 1 if best >= beta else 0)
        return best

    def choose(self, obs):
        self.deadline = time.perf_counter() + self.budget
        self.depth = self.nodes = 0
        turn = obs['turn']
        if turn <= self.last_turn or turn <= 1:
            self.history.clear()
            self.hints.clear()
            self.last_wall = None
        self.last_turn = turn
        self.horizon = obs.get('max_turns', 500) - turn
        s = decode(obs)
        t = s[-1]
        own_cell = s[t]
        key = s
        self.history[key] = self.history.get(key, 0) + 1
        pawns, walls, _ = ranked_actions(s)
        if pawns and (1 << pawns[0]) & GOALS[t]:
            return pawns[0]
        self.race_layout = s[4:6]
        self.final_phase = sum(s[2:4]) <= 2
        self.race = race_table(*self.race_layout) if 0 in s[2:4] else None
        if self.race is not None:
            result = self.race[race_index(s[0], s[1], t)]
            if not any(s[2:4]) or (s[2+t] > 1 and not s[3-t] and 0 < result <= self.horizon):
                return pawn_race(s, self.horizon)
        if sum(s[2:4]) == 1:
            owner = 0 if s[2] else 1
            if self.last_wall is None or (self.last_wall.h,self.last_wall.v,self.last_wall.owner) != (*s[4:6],owner):
                self.last_wall = LastWall(*s[4:6],owner)
            self.last_wall.advance(self.deadline-.24)
            if self.last_wall.table is not None:
                return solved_action(s,self.horizon,self.last_wall.table,self.last_wall.options)
            if owner == t and 0 < result <= self.horizon:
                return pawn_race(s,self.horizon)
        actions = pawns + walls
        if not actions:
            return own_cell
        self.tt, self.root_replies = {}, {}
        if len(self.hints) > 12000:
            self.hints.clear()
        best = actions[0]
        self.partial_depth = 0
        penalties = {a:min(85, 28*self.history.get((a,s[1],*s[2:]) if t==0 else (s[0],a,*s[2:]), 0)) if a<81 else 0 for a in actions}
        try:
            floors = {}
            for a in actions:
                self.clock()
                nxt = child(s,a)
                value, reply = reply_floor(nxt,self.horizon-1)
                floors[a] = value-penalties[a]
                self.root_replies[nxt] = reply
                if floors[a]>floors[best]:
                    best=a
            ranked = sorted(actions,key=floors.get,reverse=True)
            # The rich evaluator distinguishes quiet preparations that tie on
            # the two-ply distance floor. Preserve several on a separate quota.
            quiet = compact_actions(s,7)
            nominees = list(dict.fromkeys(ranked[:18]+list(quiet)))
            nominees.sort(key=lambda a:-evaluate(child(s,a))-penalties[a],reverse=True)
            chosen = set(pawns + tuple(a for a in ranked if a>=81)[:10] + tuple(nominees[:6]) + quiet)
            actions = list(dict.fromkeys([best]+list(pawns)+[a for a in ranked if a in chosen]))
            self.depth = 2
            for depth in range(2, 33):
                scores = {}
                incumbent = -INF
                for a in actions:
                    self.clock()
                    penalty = penalties[a]
                    cutoff = -incumbent-penalty if scores else INF
                    scores[a] = -self.search(child(s, a), depth-1, -INF, cutoff, 1) - penalty
                    if scores[a]>incumbent:
                        incumbent,best = scores[a],a
                        self.partial_depth=depth
                best = max(scores, key=scores.get)
                self.depth = depth
                if scores[best] >= MATE-500:
                    break
                ordered = sorted(actions, key=scores.get, reverse=True)
                actions = ordered
        except TimeoutError:
            pass
        return best


_ENGINE = RouteSearch()


def choose_action(observation):
    a = _ENGINE.choose(observation)
    if a < 81:
        dest = list(divmod(a, 9))
        if dest == observation['you']['position']:
            return {'type': 'pass'}
        return {'type': 'move', 'to': dest}
    orientation, anchor = divmod(a-81, 64)
    row, col = divmod(anchor, 8)
    return {'type':'wall', 'orientation':'V' if orientation else 'H', 'row':row, 'col':col}

