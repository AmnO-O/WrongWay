"""WrongWay/Quoridor single-file adversarial-search agent.

Standard-library only. Public entry point: choose_action(observation).
Uses iterative-deepening negamax (alpha-beta / principal variation search),
transposition table, fast bit-parallel goal BFS, and critical-wall pruning.
"""

from functools import lru_cache
from time import perf_counter

N = 9
FULL = (1 << 81) - 1
LEFT = sum(1 << (9*r) for r in range(9))
RIGHT = LEFT << 8
GOALS = (511, 511 << 72)
ALL_WALLS = tuple((typ, r*9+c) for typ in (0,1) for r in range(8) for c in range(8))
NEG = -10000000
WIN = 1000000


@lru_cache(maxsize=16384)
def edges(h, v):
    blocked_d = h | (h << 1)
    blocked_r = v | (v << 9)
    return (FULL & ~(GOALS[0] | (blocked_d << 9)),
            FULL & ~(GOALS[1] | blocked_d),
            FULL & ~(LEFT | (blocked_r << 1)),
            FULL & ~(RIGHT | blocked_r))


@lru_cache(maxsize=35000)
def layers(h, v, side):
    up, down, left, right = edges(h,v)
    front = visited = GOALS[side]
    seq = []
    while front:
        seq.append(front)
        front = (((front & up) >> 9) | ((front & down) << 9) |
                 ((front & left) >> 1) | ((front & right) << 1)) & ~visited
        visited |= front
    return tuple(seq)


def dist(seq, pos):
    bit = 1 << pos
    for i, mask in enumerate(seq):
        if mask & bit:
            return i
    return 100


def movements(s, p):
    # s=(p0,p1,w0,w1,h,v,side,turns_left)
    pos = s[p]; opponent = s[1-p]
    e = edges(s[4],s[5]); bit = 1 << pos; oppbit = 1 << opponent
    offsets=(-9,9,-1,1)
    result = []
    for direction, offset in enumerate(offsets):
        if not (e[direction] & bit):
            continue
        nextpos = pos + offset
        if nextpos != opponent:
            result.append(nextpos)
        elif e[direction] & oppbit:
            result.append(opponent + offset)
        else:
            sides = (2,3) if direction<2 else (0,1)
            for side in sides:
                if e[side] & oppbit:
                    result.append(opponent + offsets[side])
    return result


def board_with(s, typ, cell):
    h,v=s[4],s[5]
    bit=1<<cell
    if (h|v)&bit: return None
    if typ == 0:
        column=cell%9
        near = ((bit>>1) if column>0 else 0) | ((bit<<1) if column<7 else 0)
        if h & near: return None
        return h|bit,v
    else:
        row=cell//9
        near = ((bit>>9) if row>0 else 0) | ((bit<<9) if row<7 else 0)
        if v & near: return None
        return h,v|bit


def child(s,a):
    typ, pos = a
    p0,p1,w0,w1,h,v,turn,nleft=s
    if typ == 2:
        if turn==0: p0=pos
        else: p1=pos
    elif typ == 0:
        h |= 1<<pos
        if turn==0: w0-=1
        else: w1-=1
    elif typ == 1:
        v |= 1<<pos
        if turn==0: w0-=1
        else: w1-=1
    return (p0,p1,w0,w1,h,v,1-turn,nleft-1)


def dists(s):
    return (dist(layers(s[4],s[5],0),s[0]),dist(layers(s[4],s[5],1),s[1]))


def evaluation(s):
    if s[0] < 9: return WIN
    if s[1] >= 72: return -WIN
    if s[7]<=0: return 0
    d0,d1=dists(s)
    # If pawns face each other, a straight jump can be decisive.
    if abs(s[0]//9-s[1]//9)+abs(s[0]%9-s[1]%9) == 1:
        nexts0=movements(s,0)
        nexts1=movements(s,1)
        if nexts0: d0=min(d0,1+min(dist(layers(s[4],s[5],0),k) for k in nexts0))
        if nexts1: d1=min(d1,1+min(dist(layers(s[4],s[5],1),k) for k in nexts1))
    # Evaluate distance as tempo, with supply of walls as an option value.
    # A player with few walls needs its head-start more urgently.
    wall_value = 115 if min(d0,d1)>2 else 80
    score = 100*(d1-d0) + wall_value*(s[2]-s[3])
    # tempo: moving first is useful in a pure race.
    score += 17 if s[6]==0 else -17
    # Endgame: score a forced race when opponent cannot place walls.
    if s[2]==0 and s[3]==0:
        if d0<d1 or (d0==d1 and s[6]==0): score += 125
        if d1<d0 or (d1==d0 and s[6]==1): score -= 125
    return score


class Abort(Exception): pass


class Search:
    def __init__(self, deadline, root_legal, visited=None):
        self.deadline=deadline
        self.root_legal=root_legal
        self.tt={}
        self.nodes=0
        self.order={}
        self.visited=visited or {}

    def actions(self,s,depth,root=False):
        p=s[6]; q=1-p
        moves=movements(s,p)
        target=0 if p==0 else 8
        for pos in moves:
            if pos//9==target:
                return [(2,pos)]
        my_layer=layers(s[4],s[5],p)
        en_layer=layers(s[4],s[5],q)
        my_d=dist(my_layer,s[p]); en_d=dist(en_layer,s[q])
        arr=[]
        for pos in moves:
            d=dist(my_layer,pos)
            progress=my_d-d
            # Prefer moves along many potential routes and central alignment when tied.
            score=130*progress-2*abs(pos%9-4)
            # The opponent is close to the goal: move cautiously, search handles threats.
            arr.append((score, (2,pos)))
        if s[2+p] and s[7]>1:
            # At the root trust the authoritative list. In search, use the
            # static wall geometry and BFS path-existence check.
            candidates=self.root_legal if root else ALL_WALLS
            wall_candidates=[]
            for typ,loc in candidates:
                board=board_with(s,typ,loc)
                if board is None: continue
                h,v=board
                # Fast skip: a wall not on any shortest enemy path cannot
                # lengthen the enemy distance on this turn.
                en_new=dist(layers(h,v,q),s[q])
                gain_en=en_new-en_d
                if en_new>=100: continue
                if gain_en<=0: continue
                own_new=dist(layers(h,v,p),s[p])
                if own_new>=100: continue
                own_cost=own_new-my_d
                gain=gain_en-own_cost
                # Keep some zero-net defensive barriers if they block
                # a forced direct win or establish a close tactical blockade.
                if gain<1:
                    continue
                # Walls are valuable when their path-delay exceeds the turn spent.
                # Penalties prevent squandering them for neutral exchanges.
                limit_penalty = 0 if s[2+p]>=5 else (10 if s[2+p]>=3 else 26)
                score=100*gain - 13 - limit_penalty
                # Favor delaying enemy without hurting own route, and
                # prefer walls closer to enemy to prevent rerouting.
                score+=10*gain_en-8*own_cost
                er,ec=divmod(s[q],9); r,c=divmod(loc,9)
                score-=min(12,abs(r-er)+abs(c-ec))
                wall_candidates.append((score,(typ,loc)))
            wall_candidates.sort(key=lambda a:a[0],reverse=True)
            # Branching factor is the critical limit of Quoridor.
            maxw = 14 if root else (7 if depth>=3 else 6)
            if en_d<=2: maxw=18 if root else 9
            arr.extend(wall_candidates[:maxw])
        arr.sort(key=lambda x:x[0],reverse=True)
        best_prior=self.order.get(s)
        if best_prior is not None:
            for i,item in enumerate(arr):
                if item[1]==best_prior:
                    arr.insert(0,arr.pop(i));break
        actions=[a for _,a in arr] or [(3,0)]
        # Forcing check: never hand the opponent a one-move win when
        # a legal reply can stop it. This holds even if depth-2 times out.
        if root and any((m//9)==(8 if q==1 else 0) for m in movements(s,q)):
            safe=[]
            for action in actions:
                after=child(s,action)
                if not any((m//9)==(8 if q==1 else 0) for m in movements(after,q)):
                    safe.append(action)
            if safe: actions=safe
        return actions

    def search(self,s,depth,alpha,beta,ply):
        self.nodes+=1
        if self.nodes%32==0 and perf_counter()>self.deadline:
            raise Abort()
        if s[0]<9 or s[1]>=72 or s[7]<=0:
            val=evaluation(s)
            if abs(val)==WIN:
                return (val if s[6]==0 else -val) -ply
            return val if s[6]==0 else -val
        if depth<=0:
            val=evaluation(s)
            return val if s[6]==0 else -val
        entry=self.tt.get(s)
        if entry and entry[0]>=depth:
            dep,v,bound,act=entry
            if bound==0:return v
            if bound==1:alpha=max(alpha,v)
            else:beta=min(beta,v)
            if alpha>=beta:return v
        orig_alpha=alpha
        best=-WIN-1000; bestact=None
        acts=self.actions(s,depth)
        for i,a in enumerate(acts):
            cs=child(s,a)
            if i==0:
                v=-self.search(cs,depth-1,-beta,-alpha,ply+1)
            else:
                # PVS narrow-window probe; re-search only promising branches.
                v=-self.search(cs,depth-1,-alpha-1,-alpha,ply+1)
                if alpha<v<beta:
                    v=-self.search(cs,depth-1,-beta,-alpha,ply+1)
            if v>best:
                best=v;bestact=a
            if v>alpha:alpha=v
            if alpha>=beta:break
        self.order[s]=bestact
        self.tt[s]=(depth,best,2 if best>=beta else (1 if best<=orig_alpha else 0),bestact)
        return best

    def root(self,s,depth,principal=None):
        actions=self.actions(s,depth,root=True)
        if principal in actions: actions.remove(principal); actions.insert(0,principal)
        best=-WIN-1000;best_a=actions[0];alpha=-WIN-1000;beta=WIN+1000
        for i,a in enumerate(actions):
            if perf_counter()>self.deadline:raise Abort()
            cs=child(s,a)
            if i==0:
                v=-self.search(cs,depth-1,-beta,-alpha,1)
            else:
                v=-self.search(cs,depth-1,-alpha-1,-alpha,1)
                if alpha<v<beta:
                    v=-self.search(cs,depth-1,-beta,-alpha,1)
            # Avoid late-game repetition of pawn positions, but only as a
            # small tie-break, and never in preference to a forced win.
            tie_penalty=0
            if a[0]==2 and s[2]==0 and s[3]==0 and abs(v)<WIN-1000:
                tie_penalty=9*self.visited.get(a[1],0)
            adjusted=v-tie_penalty
            if adjusted>best:
                best,best_a=adjusted,a
            if best>alpha:alpha=best
        self.order[s]=best_a
        return best_a,best


@lru_cache(maxsize=3)
def _no_wall_tablebase(h, v):
    """Retrograde win/loss/draw table for fixed-wall pawn races.

    Solves the finite reachability game (unbounded turns, with possible draws)
    after both players have spent all walls.  Entry 1 is win for player to
    move, 2 is loss, 0 is unresolved/draw. `dtm` gives forcing distance.
    """
    from collections import deque
    count=81*81*2
    incoming=[[] for _ in range(count)]
    remaining=bytearray(count)
    status=bytearray(count)
    dtm=[0]*count
    max_distance=[0]*count
    initial=[]
    for p0 in range(9,81):
        for p1 in range(72):
            if p0==p1: continue
            start=(p0*81+p1)*2
            for p in (0,1):
                idx=start+p
                s=(p0,p1,0,0,h,v,p,500)
                next_moves=movements(s,p)
                remaining[idx]=len(next_moves)+1
                # Passing is always allowed by the Arena, even if pawn moves exist.
                incoming[start+1-p].append(idx)
                for cell in next_moves:
                    if (cell//9)==(0 if p==0 else 8):
                        if status[idx]==0:
                            status[idx]=1
                            dtm[idx]=1
                            initial.append(idx)
                        continue
                    nxt=(((cell*81+p1) if p==0 else (p0*81+cell))*2+1-p)
                    incoming[nxt].append(idx)
    q=deque(initial)
    while q:
        vtx=q.popleft()
        loser=status[vtx]==2
        for prev in incoming[vtx]:
            if status[prev]:continue
            if loser:
                status[prev]=1
                dtm[prev]=dtm[vtx]+1
                q.append(prev)
            else:
                remaining[prev]-=1
                step=dtm[vtx]+1
                if step>max_distance[prev]:max_distance[prev]=step
                if remaining[prev]==0:
                    status[prev]=2
                    dtm[prev]=max_distance[prev]
                    q.append(prev)
    return status,dtm


def _solved_endgame(s,legal_moves):
    status,dtm=_no_wall_tablebase(s[4],s[5])
    p=s[6]
    best=None
    best_key=(-1,-100000,-100000)
    for cell in legal_moves:
        pos=cell[0]*9+cell[1]
        nxt_p0=pos if p==0 else s[0]
        nxt_p1=pos if p==1 else s[1]
        index=(nxt_p0*81+nxt_p1)*2+1-p
        value=status[index]
        if value==2:   # Opponent to move is losing: forced win.
            key=(3,-dtm[index],0)
        elif value==0: # Unresolved: preserve draw, but advance toward goal.
            own=dist(layers(s[4],s[5],p),pos)
            key=(2,-own,-abs(pos%9-4))
        else:          # Opponent can force a win: prolong and complicate.
            own=dist(layers(s[4],s[5],p),pos)
            key=(1,dtm[index],-own)
        if key>best_key:
            best_key=key
            best=cell
    # Passing can preserve a theoretical draw in some zugzwang positions.
    pass_index=(s[0]*81+s[1])*2+1-p
    pass_status=status[pass_index]
    if pass_status==2:
        pass_key=(3,-dtm[pass_index],0)
    elif pass_status==0:
        pass_key=(2,-1000,-1000)  # draw only if every move loses
    else:
        pass_key=(1,dtm[pass_index],-1000)
    if pass_key>best_key:
        return {'type':'pass'}
    return {'type':'move','to':list(best)} if best is not None else {'type':'pass'}


_HISTORY=[]
_LAST_TURN=-1


def choose_action(observation):
    global _LAST_TURN
    moves=observation['legal_moves']
    me=observation['you']
    for cell in moves:
        if cell[0]==me['goal_row']:
            return {'type':'move','to':list(cell)}
    if not moves: return {'type':'pass'}
    pid=observation['player_id']
    players=[observation['you'],observation['opponent']]
    if pid==1:players.reverse()
    p0,p1=(a['position'][0]*9+a['position'][1] for a in players)
    walls=observation['walls']
    h=sum(1<<(r*9+c) for r,c in walls['horizontal'])
    v=sum(1<<(r*9+c) for r,c in walls['vertical'])
    s=(p0,p1,players[0]['walls_remaining'],players[1]['walls_remaining'],h,v,pid,
       observation['max_turns']-observation['turn'])
    legal=frozenset((0 if x['orientation']=='H' else 1, x['row']*9+x['col']) for x in observation['legal_walls'])
    dmap=observation['distances']
    default=min(moves,key=lambda x:dmap[x[0]][x[1]] if dmap[x[0]][x[1]]>=0 else 100)
    fallback=(2,default[0]*9+default[1])
    # Time is measured inside the agent. Reserve IPC and scheduler slack.
    clock=perf_counter()
    if s[2]==0 and s[3]==0 and len(moves)>0:
        return _solved_endgame(s,moves)
    budget=0.71
    if observation['turn']<3 and not walls['horizontal'] and not walls['vertical']:
        budget=0.36
    if observation['turn']<=_LAST_TURN:
        _HISTORY.clear()
    _LAST_TURN=observation['turn']
    _HISTORY.append((pid,s[pid]))
    if len(_HISTORY)>14:
        _HISTORY.pop(0)
    counts={}
    if s[2]==0 and s[3]==0:
        for side,loc in _HISTORY:
            if side==pid: counts[loc]=counts.get(loc,0)+1
    search=Search(clock+budget,legal,counts)
    best=fallback
    try:
        # Topological BFS checks and root full legal wall list are independent
        # of the arena's data structures. Search handles both starting sides.
        for depth in range(1,9):
            action,val=search.root(s,depth,best)
            best=action
            if abs(val)>WIN-1000: break
            if perf_counter()>clock+budget*0.89:break
    except Abort:
        pass
    typ,loc=best
    if typ==2:return {'type':'move','to':[loc//9,loc%9]}
    if typ==3:return {'type':'pass'}
    return {'type':'wall','orientation':'H' if typ==0 else 'V','row':loc//9,'col':loc%9}
