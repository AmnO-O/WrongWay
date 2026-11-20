"""WrongWay competitive core; standalone stdlib. Inlined in each submission."""
from time import perf_counter
from math import log, sqrt, tanh
from functools import lru_cache
from collections import deque
import random
import base64
import zlib
import json

SIZE=9
ROW=[511 << (r*9) for r in range(9)]
ALL=(1<<81)-1
R0_7=sum(ROW[:8]); R1_8=sum(ROW[1:])
COL=[sum(1<<(r*9+c) for r in range(9)) for c in range(9)]
C0_7=sum(COL[:8]); C1_8=sum(COL[1:])
WD=[0]*128; WR=[0]*128; CONF=[0]*128
NEAR=[[] for _ in range(128)]
for r in range(8):
    for c in range(8):
        t=r*8+c; v=64+t
        WD[t]=3<<(r*9+c)
        WR[v]=(1<<(r*9+c)) | (1<<((r+1)*9+c))
        CONF[t]=(1<<t)|(1<<v)|((1<<(t-1)) if c>0 else 0)|((1<<(t+1)) if c<7 else 0)
        CONF[v]=(1<<t)|(1<<v)|((1<<(v-8)) if r>0 else 0)|((1<<(v+8)) if r<7 else 0)
for w in range(128):
    t=w%64; r,c=divmod(t,8)
    NEAR[w]=[(w+delta) for delta in ((-2,-1,1,2) if w<64 else (-16,-8,8,16))
              if (w<64 and 0<=c+delta<8) or (w>=64 and 0<=r+delta//8<8)]
    NEAR[w].append((w+64)%128)

# state: (me-pawn-id0, opponent-pawn-id1, walls0, walls1, down_block, right_block, placed_wall_bits)
# player to act is passed separately; player id0 always the bot (even when playing second).

def masks(bd,br):
    return (R0_7&~bd, R1_8&~((bd<<9)&ALL), C0_7&~br, C1_8&~((br<<1)&ALL))

@lru_cache(maxsize=120000)
def _mask_cached(bd,br):
    return masks(bd,br)

def distance(p, goal, m):
    d,u,r,l=m
    f=seen=1<<p
    target=ROW[goal]
    n=0
    while not (f&target):
        f=((((f&d)<<9)|((f&u)>>9)|((f&r)<<1)|((f&l)>>1))&~seen)
        if not f: return 999
        seen |= f; n+=1
    return n

@lru_cache(maxsize=160000)
def dcalc(bd,br,p,goal):
    return distance(p,goal,_mask_cached(bd,br))

def pawn_moves(p,op,m):
    d,u,r,l=m
    out=[]
    if (u>>p)&1:
        x=p-9
        if x!=op:out.append(x)
        elif (u>>op)&1:out.append(op-9)
        else:
            if (l>>op)&1:out.append(op-1)
            if (r>>op)&1:out.append(op+1)
    if (d>>p)&1:
        x=p+9
        if x!=op:out.append(x)
        elif (d>>op)&1:out.append(op+9)
        else:
            if (l>>op)&1:out.append(op-1)
            if (r>>op)&1:out.append(op+1)
    if (l>>p)&1:
        x=p-1
        if x!=op:out.append(x)
        elif (l>>op)&1:out.append(op-1)
        else:
            if (u>>op)&1:out.append(op-9)
            if (d>>op)&1:out.append(op+9)
    if (r>>p)&1:
        x=p+1
        if x!=op:out.append(x)
        elif (r>>op)&1:out.append(op+1)
        else:
            if (u>>op)&1:out.append(op-9)
            if (d>>op)&1:out.append(op+9)
    return out

@lru_cache(maxsize=15000)
def critical(bd,br,pos,goal,tl):
    """Union of walls crossing edges on every possible shortest route's DAG."""
    m=_mask_cached(bd,br)
    d,u,r,l=m
    f=seen=1<<pos
    fl=[f]
    while not f&ROW[goal]:
        f=((((f&d)<<9)|((f&u)>>9)|((f&r)<<1)|((f&l)>>1))&~seen)
        if not f:return ()
        seen |= f;fl.append(f)
    D=len(fl)-1
    f=seen=ROW[goal]
    back=[f]
    for _ in range(D):
        f=((((f&d)<<9)|((f&u)>>9)|((f&r)<<1)|((f&l)>>1))&~seen)
        seen|=f;back.append(f)
    dm=rm=0
    for k in range(min(tl,D)):
        a=fl[k]&back[D-k]; b=fl[k+1]&back[D-k-1]
        dm|=(a&d&(b>>9))|(((a&u&(b<<9)))>>9)
        rm|=(a&r&(b>>1))|(((a&l&(b<<1)))>>1)
    out=set()
    while dm:
        lo=dm&-dm;dm^=lo
        p=lo.bit_length()-1;row,col=divmod(p,9)
        if row<=7:
            if col<=7:out.add(row*8+col)
            if col>=1:out.add(row*8+col-1)
    while rm:
        lo=rm&-rm;rm^=lo
        p=lo.bit_length()-1;row,col=divmod(p,9)
        if col<=7:
            if row<=7:out.add(64+row*8+col)
            if row>=1:out.add(64+(row-1)*8+col)
    return tuple(sorted(out))

def conflict_neighbors(w):
    return [k for k in range(128) if CONF[w]&(1<<k) and k!=w]

# Eval trained in the 24125015 baseline, preserved to give new search a competitive value estimate.
EVAL_W=(-27.528,94.729,85.834,47.713,280.907,73.887,-49.586,-6.522,-6.893,76.755,-11.768,35.182,-4.986,4.237,-44.217,71.311)
_BOOK=json.loads(zlib.decompress(base64.b85decode('c-oCrNsi+{4EsyYK4=#;Uu*Q=hn1u}HqyW}93N6LMTwN^>(O<@p|XDa!Q)T$@!+fe8A==vzGk1HnB&3M^)sZFJ2re&GSgKn%2nc6pU)%@N;2Y|PHqrSl^y`5>S9k&NP7q1OouB>UNCGX8;KIFlgU~}ZCA&@6?0M{Bm#1!0t0Ou*FSdUniaTo<vE4_cGcx}?}|XXbrth_rkCdbFu$czYWv1vsnHW5HeK1XRBqFOliAAPR&hWna5+LLauu|7$<|`9h}iW2x4c2u%p7VKQzA!pC#ra;VpU9fRE&7DZr4J3B>%96EHm~mrxBQKVE<IIY30OBWYg2>vBSb07<Lg36A7xr;X^BRwd~p!<CgiOXcp`})1V+e!!nQQHIE$S=`@H!NG+VcSS7n{J@md4wdQS5!r7G9&~=U}Pl8KvZjxV7puVic$)fLhZq~&Emyi=v8?%(B|LoPA5_;G3BU(DLPO`93DOXS!ZLz47k$i!|hpkmoL)oBM*Mq!3ePt@sr=}-U31*9IN-AvBg-YocZdBaJbG}cmK8iOIv(h=<4wEmDd0?${CQSFOk|)&yX}7Nh;KkD^CeKwu&_Hztz$)K;_4i+tSOio')).decode())
def _book_key(st,goals):return ",".join(str(x) for x in (*st,*goals))


def trained_eval(dme,dop,wme,wop,me,op):
    w=EVAL_W
    diff=dop-dme;wd=wme-wop
    sc=w[0]+w[1]*diff+w[2]*wd+w[3]*(min(wme,dop)-min(wop,dme))
    if wme==0:
        sc+=w[7]*diff
        if wop==0:sc+=w[4]*(1 if dme<=dop else -1)
        else:sc-=w[5]
    elif wop==0:sc+=w[5]
    if wop==0:sc+=w[8]*diff
    sc+=w[6]*diff*(wme+wop)/20.0
    sc+=w[9]*(dme+dop)/32.0+w[10]*wd*min(dme,dop)/8.0
    if me%9 in (0,8):sc+=w[11]
    if op%9 in (0,8):sc+=w[12]
    if abs(me//9-op//9)+abs(me%9-op%9)==1:sc+=w[13]
    if dme<=3:sc+=w[14]
    if dop<=3:sc+=w[15]
    return sc

def evaluate(st,s,goals):
    p0,p1,w0,w1,bd,br,used=st
    dm=dcalc(bd,br,p0,goals[0]); do=dcalc(bd,br,p1,goals[1])
    if s==1:return trained_eval(do,dm,w1,w0,p1,p0)
    return trained_eval(dm,do,w0,w1,p0,p1)

def terminal(st,goals):
    if st[0]//9==goals[0]:return 0
    if st[1]//9==goals[1]:return 1
    return -1

def apply(st,s,a):
    p0,p1,w0,w1,bd,br,used=st
    if a<81:
        return (a,p1,w0,w1,bd,br,used) if s==0 else (p0,a,w0,w1,bd,br,used)
    w=a-81
    return (p0,p1,w0-(s==0),w1-(s==1),bd|WD[w],br|WR[w],used|(1<<w))

def wall_legal(st,w,goals):
    if st[6]&CONF[w]:return False
    bd=st[4]|WD[w];br=st[5]|WR[w]
    return dcalc(bd,br,st[0],goals[0])<999 and dcalc(bd,br,st[1],goals[1])<999

def wall_profile(st,s,w,goals,distances=None):
    bd,br=st[4],st[5]
    p=st[s];o=st[1-s]
    if distances is None:
        ds=dcalc(bd,br,p,goals[s]);do=dcalc(bd,br,o,goals[1-s])
    else:ds,do=distances
    bd2=bd|WD[w];br2=br|WR[w]
    ns=dcalc(bd2,br2,p,goals[s]);no=dcalc(bd2,br2,o,goals[1-s])
    return no-do,ns-ds,no,ns

# Compact tactical action generation. Candidate board geometry exact and never invents legal walls.
def ranked_actions(st,s,goals,wall_k=7,root=False,allow=None):
    p,op=st[s],st[1-s];bd,br,used=st[4:7]
    m=_mask_cached(bd,br)
    dme=dcalc(bd,br,p,goals[s]);dop=dcalc(bd,br,op,goals[1-s])
    acts=[]
    # Action order matters for PVS and MCTS progressive widening.
    for cell in pawn_moves(p,op,m):
        nd=dcalc(bd,br,cell,goals[s]);progress=dme-nd
        if cell//9==goals[s]:score=20000.0
        else:
            score=125*progress
            if progress>=2:score+=35
            if cell%9 in (0,8) and p%9 not in (0,8):score-=13
            # Explicitly account for handing the jump tempo to the other side.
            if 0<=dop<=12 and any(dcalc(bd,br,c,goals[1-s])<=dop-2 for c in pawn_moves(op,cell,m)):
                score-=75
        acts.append((score,cell))
    if not st[2+s] or wall_k<=0:
        return sorted(acts,reverse=True)
    # Aggressive: all shortest path cuts. Defensive: preempt the opponent's strongest wall.
    threat=critical(bd,br,p,goals[s],7 if not root else 25)
    attack=critical(bd,br,op,goals[1-s],7 if not root else 25)
    candidates=set(attack)
    # Walls intersecting their future strong wall (prophylaxis).
    threats=[]
    for w in threat:
        if used&CONF[w]:continue
        if allow is not None and w not in allow:continue
        gain,harm,new_opp,new_self=wall_profile(st,1-s,w,goals,(dop,dme))
        if new_opp>=999 or new_self>=999:continue
        # from opponent perspective: 'gain' = distance inflicted on me.
        if gain>=2 and harm<=gain:
            threats.append((gain-0.7*harm,w))
    threats.sort(reverse=True)
    for _,w in threats[:(5 if root else 2)]:
        candidates.update(conflict_neighbors(w))
        candidates.add(w)
    # Allow fence construction even when not directly cutting current shortest path.
    if root:
        for w in range(128):
            if used>>w&1:
                candidates.update(NEAR[w])
    wc=[]
    for w in candidates:
        if used&CONF[w]:continue
        if allow is not None and w not in allow:continue
        gain,harm,new_op,new_me=wall_profile(st,s,w,goals,(dme,dop))
        if new_op>=999 or new_me>=999:continue
        is_def=any((w==t or (CONF[w]>>t)&1) for _,t in threats[:3])
        if gain<=0 and not is_def:continue
        if harm>gain+1:continue
        # Base value = one turn's race cost + wall scarcity; tuned eval has wall count implicitly.
        value=90*(gain-harm-1)-21
        if gain>=2:value+=12
        if gain>=4:value+=min(35,4*(gain-3))
        if is_def:value+=40
        if used:
            links=sum(1 for x in NEAR[w] if used>>x&1)
            value+=min(16,6*links)
        if st[2+(1-s)]==0 and dme<=dop and gain<=1:value-=170
        if dme<=3 and dme<=dop and gain<2:value-=90
        wc.append((value,81+w))
    # Keep a small non-redundant set: attack + mandatory best defense regardless of score.
    wc.sort(reverse=True)
    if wall_k and len(wc)>wall_k:
        defense=[(v,a) for v,a in wc if any((a-81==w or ((CONF[a-81]>>w)&1)) for _,w in threats[:3])]
        chosen=wc[:max(1,wall_k-2)]
        for pair in defense[:2]:
            if pair not in chosen:chosen.append(pair)
        wc=chosen[:wall_k]
    return sorted(acts+wc,reverse=True)

@lru_cache(maxsize=18000)
def vulnerability(st, side, goals):
    """One-turn corridor fragility: strongest legal wall an opponent could use against us."""
    if st[2+1-side]<=0:return 0.0
    bd,br=st[4],st[5];me=st[side];op=st[1-side]
    dm=dcalc(bd,br,me,goals[side]);do=dcalc(bd,br,op,goals[1-side])
    worst=0.0
    for w in critical(bd,br,me,goals[side],12):
        if st[6]&CONF[w]:continue
        # Opponent's wall value: harm to me, minus what it also does to opponent.
        gain,cost,new_me,new_opp=wall_profile(st,1-side,w,goals,(do,dm))
        if new_me>=999 or new_opp>=999:continue
        worst=max(worst, gain-0.75*cost)
    return worst

# Exact pawn-only endgame solver with legal pass, reused from the 24125015 derivative.
_RACE_CACHE={}
def race_table(st,goals):
    key=(st[6],goals[0],goals[1])
    cached=_RACE_CACHE.get(key)
    if cached is not None:return cached
    m=_mask_cached(st[4],st[5]);N=81*81*2
    state=bytearray(N);degree=bytearray(N);plies=[0]*N;longest=[0]*N
    preds=[[] for _ in range(N)];q=deque()
    for p0 in range(81):
        for p1 in range(81):
            if p0==p1:continue
            base=(p0*81+p1)*2
            for who in (0,1):
                ix=base+who
                cur=p0 if who==0 else p1;other=p1 if who==0 else p0
                if cur//9==goals[who]:state[ix]=1;q.append(ix);continue
                if other//9==goals[1-who]:state[ix]=2;q.append(ix);continue
                moves=pawn_moves(cur,other,m)
                degree[ix]=len(moves)+1 # pass is legal in WrongWay
                preds[base+1-who].append(ix)
                for dest in moves:
                    child=((dest*81+p1) if who==0 else (p0*81+dest))*2+1-who
                    preds[child].append(ix)
    while q:
        child=q.popleft();nd=plies[child]+1
        for parent in preds[child]:
            if state[parent]:continue
            if state[child]==2:
                state[parent]=1;plies[parent]=nd;q.append(parent)
            else:
                degree[parent]-=1
                if nd>longest[parent]:longest[parent]=nd
                if degree[parent]==0:
                    state[parent]=2;plies[parent]=longest[parent];q.append(parent)
    if len(_RACE_CACHE)>4:_RACE_CACHE.clear()
    _RACE_CACHE[key]=(state,plies)
    return state,plies

def race_action(st,s,goals,turns_left):
    if st[2]+st[3]>0 and st[2+(1-s)]>0:return None
    try:status,ply=race_table(st,goals)
    except Exception:return None
    base=(st[0]*81+st[1])*2+s
    # If other player has no walls and pawn-only play wins, avoid spending a wall.
    if st[2]+st[3]>0 and not (status[base]==1 and ply[base]<turns_left):return None
    m=_mask_cached(st[4],st[5]);moves=pawn_moves(st[s],st[1-s],m)
    good=[]
    for p in moves:
        child=apply(st,s,p)
        k=(child[0]*81+child[1])*2+1-s
        if status[k]==2:grade=3;delay=-ply[k]
        elif status[k]==0:grade=2;delay=0
        else:grade=1;delay=ply[k]
        if st[2]+st[3]>0 and grade<3:continue
        dd=dcalc(st[4],st[5],p,goals[s])
        good.append((grade,delay,-dd,p))
    if good:return max(good)[-1]
    return None

def parse(obs):
    you,opp=obs['you'],obs['opponent']
    p0=you['position'][0]*9+you['position'][1]
    p1=opp['position'][0]*9+opp['position'][1]
    bd=br=used=0
    for r,c in obs['walls']['horizontal']:
        w=r*8+c;bd|=WD[w];used|=1<<w
    for r,c in obs['walls']['vertical']:
        w=64+r*8+c;br|=WR[w];used|=1<<w
    return ((p0,p1,you['walls_remaining'],opp['walls_remaining'],bd,br,used),
            (you['goal_row'],opp['goal_row']))

def root_legal(obs):
    cells=set(x[0]*9+x[1] for x in obs.get('legal_moves',[]))
    lw=obs.get('legal_walls')
    walls=(set((0 if x['orientation']=='H' else 64)+x['row']*8+x['col'] for x in lw) if lw is not None else None)
    return cells,walls

def action_dict(action):
    if action is None:return {'type':'pass'}
    if action<81:return {'type':'move','to':[action//9,action%9]}
    w=action-81;h=w<64;idx=w if h else w-64
    return {'type':'wall','orientation':'H' if h else 'V','row':idx//8,'col':idx%8}

def safe_fallback(obs):
    moves=obs.get('legal_moves') or []
    if not moves:return {'type':'pass'}
    mat=obs.get('distances')
    if mat:
        best=min(moves,key=lambda c:mat[c[0]][c[1]] if mat[c[0]][c[1]]>=0 else 999)
    else:best=moves[0]
    return {'type':'move','to':list(best)}

# ===== Search engine B: progressive widening + implicit-minimax MCTS =====
TIME_BUDGET=0.77
LAST_INFO={}
_MCTS_RECENT=[]
_MCTS_TURN=-1

class TreeNode:
    __slots__=('st','side','n','q','mm','unseen','children','pprior','depth')
    def __init__(self,st,side,goals,depth=0,root=False,allow=None):
        self.st=st;self.side=side;self.n=0;self.q=0.
        e=evaluate(st,side,goals)
        self.mm=tanh(e/480.)
        self.unseen=ranked_actions(st,side,goals,16 if root else (6 if depth<3 else 3),root,allow)
        self.unseen.sort(reverse=True)
        self.children=[]
        self.pprior=0.
        self.depth=depth

class MCTSSearch:
    def __init__(self):
        self.goals=(0,8);self.root=None;self.iters=0
        self.deadline=0.;self.rand=random.Random(217)
    def rollout(self,st,side,turns_left):
        """Threat-aware stochastic tactical rollout; terminate on heuristic cutoff."""
        start_side=side
        for depth in range(5):
            win=terminal(st,self.goals)
            if win>=0:return (1 if win==start_side else -1)
            if turns_left<=0:return 0.
            acts=ranked_actions(st,side,self.goals,3 if depth<3 else 1)
            if not acts:break
            # Reward immediate counterplay from the trained value evaluator.
            scored=[]
            for prior,a in acts[:7]:
                after=apply(st,side,a)
                if terminal(after,self.goals)==side:sc=90000.
                else:
                    sc=prior*0.48+evaluate(after,side,self.goals)*0.52
                    if a>=81 and st[2+side]==1 and prior<150:sc-=70
                scored.append((sc,a))
            scored.sort(reverse=True)
            choice=scored[0][1]
            # Tiny stochasticity reduces deterministic rollout bias.
            if len(scored)>1 and self.rand.random()<0.18:
                alt=scored[1]
                if scored[0][0]-alt[0]<180:choice=alt[1]
            st=apply(st,side,choice)
            side=1-side;turns_left-=1
        winner=terminal(st,self.goals)
        if winner>=0:return 1. if winner==start_side else -1.
        # Smooth clipping, so one path-square improvement does not swamp all uncertainty.
        return tanh(evaluate(st,start_side,self.goals)/560.)

    def simulate(self,root,turns_left):
        node=root
        path=[node]
        depth=0
        seen={(node.st,node.side)}
        while True:
            win=terminal(node.st,self.goals)
            if win>=0:
                # Value of current node's side to move.
                v=1. if win==node.side else -1.
                break
            if depth>=16 or turns_left<=depth:
                v=tanh(evaluate(node.st,node.side,self.goals)/520.)
                break
            # Progressive widening postpones low-prior wall candidates without eliminating them.
            width=2+int(1.95*sqrt(node.n+1))
            if node.unseen and len(node.children)<width:
                prior,a=node.unseen.pop(0)
                child=TreeNode(apply(node.st,node.side,a),1-node.side,self.goals,depth+1)
                child.pprior=tanh(prior/220.)
                node.children.append((a,child))
                node=child;path.append(node);depth+=1
                v=self.rollout(node.st,node.side,turns_left-depth)
                break
            if not node.children:
                v=tanh(evaluate(node.st,node.side,self.goals)/520.)
                break
            c=sqrt(log(node.n+2))
            best=-1e9;selected=None
            for a,ch in node.children:
                if ch.n==0:
                    score=2.+0.45*ch.pprior
                else:
                    # UCT + progressive bias + implicit minimax value.
                    q=-ch.q/ch.n
                    hm=-ch.mm
                    score=(0.78*q+0.22*hm+1.10*c/sqrt(ch.n)
                           +0.36*ch.pprior/(1.+ch.n*0.16))
                if score>best:best=score;selected=ch
            if (selected.st,selected.side) in seen:
                v=tanh(evaluate(node.st,node.side,self.goals)/520.)
                break
            node=selected;path.append(node);depth+=1
            seen.add((node.st,node.side))
        # The v above is from the last selected node's point of view.
        for parent in reversed(path):
            if parent is not node:v=-v
            parent.n+=1;parent.q+=v
            if parent.children:
                # Implicit minimax backup (separate from rollout win probability).
                parent.mm=max(-ch.mm for _,ch in parent.children)
            node=parent

    def tactical_guard(self, st, action):
        """Shallow adversarial 3-ply tactical check after MCTS, with all pawn moves and top walls."""
        after=apply(st,0,action)
        if terminal(after,self.goals)==0:return 1.0
        replies=ranked_actions(after,1,self.goals,6)
        worst=1.0
        for _,b in replies:
            reply=apply(after,1,b)
            if terminal(reply,self.goals)==1:return -1.0
            answers=ranked_actions(reply,0,self.goals,3)
            if not answers:score=-1.
            else:
                score=-1.
                for _,c in answers[:6]:
                    nxt=apply(reply,0,c)
                    if terminal(nxt,self.goals)==0:score=1.0;break
                    val=tanh(evaluate(nxt,0,self.goals)/560.)
                    if val>score:score=val
            if score<worst:worst=score
            if worst<-.98:break
        return worst

    def decide(self,obs):
        global LAST_INFO,_MCTS_TURN
        start=perf_counter()
        st,goals=parse(obs);self.goals=goals
        turn=obs.get('turn',0)
        if turn<=1 or turn<_MCTS_TURN:_MCTS_RECENT.clear()
        _MCTS_TURN=turn
        legal,allowed=root_legal(obs)
        for cell in legal:
            if cell//9==goals[0]:
                _MCTS_RECENT.append(st[0]);LAST_INFO={'mode':'immediate_win'}
                return action_dict(cell)
        book_action=_BOOK.get(_book_key(st,goals))
        if book_action is not None and (book_action in legal if book_action<81 else (allowed is not None and book_action-81 in allowed)):
            _MCTS_RECENT.append(st[0]);LAST_INFO={'mode':'frontier_book'}
            return action_dict(book_action)
        if st[3]==0:
            action=race_action(st,0,goals,obs.get('max_turns',500)-turn)
            if action is not None:
                _MCTS_RECENT.append(st[0]);LAST_INFO={'mode':'exact_race_win'}
                return action_dict(action)
        self.deadline=start+TIME_BUDGET
        root=TreeNode(st,0,goals,root=True,allow=allowed)
        root.unseen=[(v,a) for v,a in root.unseen if (a in legal if a<81 else (allowed is None or a-81 in allowed))]
        if not root.unseen:return safe_fallback(obs)
        if len(root.unseen)==1:return action_dict(root.unseen[0][1])
        # Emergency one-ply certification: never ignore an immediate opponent winning move.
        safe=[]
        for value,a in root.unseen:
            child=apply(st,0,a)
            pm=pawn_moves(child[1],child[0],_mask_cached(child[4],child[5]))
            if not any(x//9==goals[1] for x in pm):safe.append((value,a))
        if safe:
            root.unseen=safe
        if not root.unseen:return safe_fallback(obs)
        dme=dcalc(st[4],st[5],st[0],goals[0])
        recent=list(reversed(_MCTS_RECENT[-5:]))
        # Bayesian-style strategic prior: mild anti-loop and opening preference.
        reranked=[]
        base_vuln=vulnerability(st,0,goals)
        for prior,a in root.unseen:
            if a<81:
                dd=dcalc(st[4],st[5],a,goals[0])
                if a in recent:prior-=125.
                if dd<dme and turn<8 and st[2]==st[3]==10:prior+=32.
                if dd>=dme and dme<=5:prior-=60.
            elif st[3]==0 and dme<=dcalc(st[4],st[5],st[1],goals[1]):
                prior-=65.
            new_vuln=vulnerability(apply(st,0,a),0,goals)
            prior+=min(150.,max(-150.,26.*(base_vuln-new_vuln)))
            reranked.append((prior,a))
        root.unseen=sorted(reranked,reverse=True)
        self.iters=0
        remaining=obs.get('max_turns',500)-turn
        while self.iters<1600 and perf_counter()<self.deadline-0.065:
            self.simulate(root,remaining)
            self.iters+=1
        if not root.children:
            best=root.unseen[0][1]
        else:
            # MCTS root policy: empirical quality plus implicit minimax, not just visit count.
            rated=[]
            for a,node in root.children:
                if node.n:
                    score=0.73*(-node.q/node.n)+0.27*(-node.mm)
                    score+=0.018*log(1+node.n)
                    if a<81 and a in recent:score-=0.12
                    if a<81 and dcalc(st[4],st[5],a,goals[0])<dme:score+=0.015
                    rated.append((score,a,node.n))
            if rated:
                rated.sort(reverse=True)
                # Tactical minimax filters tempting statistical branches which
                # lose to one counter-wall (M4 hybrid search).
                if perf_counter() < self.deadline-0.009:
                    finalists=rated[:5]
                    guards=[]
                    for score,a,n in finalists:
                        if perf_counter()>self.deadline-0.008:break
                        guard=self.tactical_guard(st,a)
                        guards.append((0.58*score+0.42*guard,a))
                    best=max(guards)[1] if guards else rated[0][1]
                else:best=rated[0][1]
            else:best=root.unseen[0][1]
        _MCTS_RECENT.append(st[0]);del _MCTS_RECENT[:-14]
        LAST_INFO={'iterations':self.iters,'root_children':len(root.children),'time':round(perf_counter()-start,4)}
        return action_dict(best)

_ENGINE=MCTSSearch()
def choose_action(observation):
    global LAST_INFO
    try:return _ENGINE.decide(observation)
    except Exception as exc:
        LAST_INFO={'error':repr(exc)}
        return safe_fallback(observation)

def reset():
    global _MCTS_TURN
    _MCTS_RECENT.clear();_MCTS_TURN=-1
