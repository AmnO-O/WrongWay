"""WrongWay competitive core; standalone stdlib. Inlined in each submission."""
from time import perf_counter
from math import log, sqrt, tanh
from functools import lru_cache
from collections import deque
import random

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

# <<STUDENT_VALUE_BEGIN>>
_SV_MEAN=[1.0,0.2666666805744171,0.20000000298023224,-0.06666667014360428,1.0,0.800000011920929,0.20000000298023224,0.10000000149011612,0.375,0.5,-0.4166666567325592,0.0,-0.125,0.2083333283662796,0.375,0.0,0.9166666865348816,0.8333333134651184,0.0,0.0,0.0,0.0,0.3333333432674408,0.6666666865348816,0.0,0.0,0.0,0.6666666865348816,-0.053333330899477005,-0.06666667014360428,0.23333334922790527,0.02500000037252903]
_SV_STD=[1.0,0.10274024307727814,0.14719602465629578,0.094280906021595,1.0,0.1414213329553604,0.1414213627576828,0.0707106813788414,0.2700308561325073,0.36799004673957825,0.2357022613286972,1.0,0.6208193302154541,0.1178511306643486,0.1530931144952774,1.0,0.117851123213768,0.117851123213768,1.0,1.0,1.0,1.0,0.471404492855072,0.4714045226573944,1.0,1.0,1.0,0.4714045226573944,0.07542472332715988,0.094280906021595,0.117851123213768,0.010801234282553196]
_SV_W1=[[-0.0013234913349151611,0.08882572501897812,-0.15150022506713867,-0.13610190153121948,-0.06808631122112274,0.04139893501996994,0.002502533607184887,0.14616942405700684,-0.00968285370618105,0.04077230393886566,-0.059429265558719635,-0.03474818170070648,-0.16287831962108612,-0.11107100546360016,-0.07287143915891647,0.006548434495925903,0.07589107751846313,0.10006502270698547,-0.11984418332576752,-0.07697968184947968,0.06420831382274628,0.14679323136806488,-0.042385708540678024,0.13828912377357483,-0.02849346399307251,0.018705472350120544,0.1600670963525772,-0.1699955314397812,-0.11729266494512558,-0.05075875669717789,-0.07491257786750793,0.14673016965389252],[-0.11458306014537811,-0.08710978180170059,-0.11799197643995285,-0.1599203199148178,-0.10319171100854874,0.15759873390197754,0.07323917746543884,0.08003696799278259,0.004340118262916803,-0.08511912077665329,0.035549748688936234,-0.16505546867847443,-0.13315202295780182,-0.09677551686763763,0.10553698986768723,0.10364793241024017,-0.08375150710344315,-0.0006050649099051952,0.11305941641330719,0.1757395714521408,0.07015952467918396,0.023881271481513977,0.12429981678724289,-0.109438456594944,0.03294128179550171,-0.13705594837665558,-0.12252147495746613,-0.0856781005859375,0.08562850952148438,0.07673442363739014,-0.09936219453811646,0.05836234241724014],[0.09704546630382538,-0.02831057272851467,0.0007786082569509745,0.04696449637413025,0.10966812074184418,0.1757444441318512,-0.14223279058933258,-0.07078779488801956,0.07547159492969513,0.14049720764160156,0.15983685851097107,0.15598009526729584,0.04117251932621002,-0.15972644090652466,0.010263234376907349,-0.11059244722127914,-0.15875405073165894,0.16306549310684204,0.13441388309001923,-0.17633968591690063,0.033087655901908875,-0.02977980673313141,-0.02308984100818634,-0.07492703199386597,0.0679805725812912,-0.10470545291900635,0.064804807305336,0.09540190547704697,0.13255390524864197,0.07210326939821243,-0.18095584213733673,-0.1206710934638977],[0.0882672518491745,0.030997473746538162,-0.14390282332897186,-0.10779359936714172,0.16630254685878754,0.113113172352314,-0.07107694447040558,-0.038489870727062225,-0.16239500045776367,-0.009179539047181606,-0.13912540674209595,-0.1363578885793686,-0.003738188184797764,0.03254427760839462,-0.07239540666341782,0.10489533841609955,-0.1015733927488327,0.15439975261688232,0.12114505469799042,-0.1490727663040161,-0.04399694502353668,0.007976621389389038,0.01978977955877781,0.04792902618646622,0.06937217712402344,0.010588958859443665,-0.08625443279743195,0.0776466503739357,-0.17557498812675476,-0.11077886074781418,-0.05025462061166763,-0.09211242198944092],[-0.06184238940477371,-0.150892436504364,-0.043605536222457886,0.031784698367118835,-0.11516396701335907,-0.01507451944053173,0.13254821300506592,-0.012170226313173771,0.010915468446910381,-0.02125277742743492,0.02977384626865387,0.11240158975124359,0.17345350980758667,0.11826551705598831,0.16783417761325836,-0.012784779071807861,-0.1527998447418213,-0.08980825543403625,0.12036816775798798,-0.0011459589004516602,-0.08786620944738388,-0.1354660540819168,-0.1714392900466919,-0.14319851994514465,-0.035856813192367554,0.0969453901052475,0.09557275474071503,-0.17649154365062714,0.1042676791548729,-0.1443319022655487,-0.043374866247177124,-0.0776805579662323],[-0.03404988348484039,-0.0287049300968647,-0.1646326631307602,-0.15863783657550812,-0.027661919593811035,-0.003716028993949294,-0.07430307567119598,0.07259377092123032,-0.15310733020305634,-0.01793227344751358,0.14945870637893677,-0.07210579514503479,0.1656319946050644,0.07002248615026474,-0.15353171527385712,0.11184613406658173,-0.014396976679563522,-0.08491649478673935,0.1413600593805313,-0.14285239577293396,0.018969014286994934,-0.03701150417327881,0.12023630738258362,0.05534832924604416,0.08494214713573456,0.06243027746677399,-0.04251031577587128,-0.043179240077733994,-0.15168052911758423,0.08978328853845596,0.13435475528240204,0.11495300382375717],[-0.12469443678855896,0.0019521864596754313,-0.11861112713813782,-0.09131304174661636,-0.10300874710083008,0.06641228497028351,-0.11134328693151474,-0.009856507182121277,0.0014775216113775969,0.11995911598205566,-0.12762930989265442,-0.12135936319828033,-0.10865453630685806,0.11773219704627991,-0.06951534748077393,0.1491091400384903,0.057915933430194855,0.028377387672662735,-0.0013159364461898804,-0.03494548797607422,0.022179529070854187,-0.040366023778915405,0.0047507453709840775,0.016547612845897675,-0.1382756233215332,-0.09265422075986862,0.14274589717388153,-0.1374627947807312,-0.006693929433822632,0.1808740794658661,0.06986614316701889,0.010964232496917248],[-0.15319643914699554,0.08157043159008026,-0.13191546499729156,-0.04417973756790161,-0.05931146442890167,-0.020177558064460754,-0.004067212343215942,0.1398058980703354,0.02806943841278553,0.15233677625656128,0.11413733661174774,-0.1117606908082962,0.08528591692447662,-0.13096359372138977,-0.08092325180768967,0.05199404060840607,0.06437110900878906,0.1386236846446991,-0.05690722167491913,0.00028298795223236084,0.09100879728794098,-0.17095935344696045,0.1338069587945938,-0.14017976820468903,0.002436429262161255,-0.030055001378059387,-0.09310350567102432,0.029365599155426025,0.15218080580234528,-0.04567442834377289,-0.11095212399959564,-0.07137972861528397]]
_SV_B1=[-0.1692068874835968,0.07457990944385529,-0.07889493554830551,-0.11196807026863098,-0.09583885222673416,0.10764091461896896,0.08763085305690765,0.14168082177639008]
_SV_W2=[[0.13425137102603912,-0.12376450002193451,-0.10480547696352005,0.11043746024370193,0.2966417670249939,0.10213522613048553,-0.16139239072799683,-0.1722036749124527],[-0.3342737853527069,0.0763845145702362,-0.19840797781944275,-0.3152196407318115,0.31002262234687805,-0.22960153222084045,-0.04022076725959778,0.101290762424469],[0.017272965982556343,-0.23312823474407196,-0.28578487038612366,0.28779858350753784,0.063580721616745,0.29932647943496704,-0.11259233951568604,0.10414105653762817],[-0.08084923028945923,-0.015722930431365967,-0.2153296321630478,0.11957207322120667,0.1117815375328064,-0.00729331374168396,-0.07951492071151733,-0.21794083714485168]]
_SV_B2=[0.25049516558647156,-0.26319366693496704,0.1508389115333557,-0.11888356506824493]
_SV_WO=[-0.24724386632442474,0.08982253074645996,-0.2657374441623688,0.11520242691040039]
_SV_BO=0.09219510108232498
VALUE_BLEND=0.25

def _student_value_features(st,side,goals):
    p,op=st[side],st[1-side];wme,wop=st[2+side],st[2+(1-side)]
    bd,br,used=st[4],st[5],st[6]
    dme=dcalc(bd,br,p,goals[side]);dop=dcalc(bd,br,op,goals[1-side])
    pr,pc=divmod(p,9);rr,rc=divmod(op,9);rot=goals[side]==0
    cpr=8-pr if rot else pr;crr=8-rr if rot else rr
    m=_mask_cached(bd,br);own=pawn_moves(p,op,m);opp=pawn_moves(op,p,m)
    oj=any(abs(q//9-pr)+abs(q%9-pc)>1 for q in own)
    rj=any(abs(q//9-rr)+abs(q%9-rc)>1 for q in opp)
    diff=dop-dme;wd=wme-wop
    return [1.,dme/20.,dop/20.,diff/20.,wme/10.,wop/10.,wd/10.,used.bit_count()/20.,
            cpr/8.,crr/8.,(pc-4)/4.,(rc-4)/4.,(cpr-crr)/8.,abs(pc-rc)/8.,
            (abs(pr-rr)+abs(pc-rc))/16.,float(abs(pr-rr)+abs(pc-rc)==1),
            len(own)/4.,len(opp)/4.,float(oj),float(rj),float(pc in (0,8)),
            float(rc in (0,8)),float(dme<=3),float(dop<=3),
            float(wme==0 and wop==0),float(wop==0),float(wme==0),float(dme<=dop),
            diff*(wme+wop)/400.,(min(wme,dop)-min(wop,dme))/20.,
            (dme+dop)/40.,wd*min(dme,dop)/200.]

@lru_cache(maxsize=30000)
def _student_value(st,side,goals):
    raw=_student_value_features(st,side,goals)
    z=[(v-m)/s for v,m,s in zip(raw,_SV_MEAN,_SV_STD)]
    h1=[]
    for row,b in zip(_SV_W1,_SV_B1):
        v=b+sum(a*q for a,q in zip(row,z));h1.append(v if v>0. else 0.)
    h2=[]
    for row,b in zip(_SV_W2,_SV_B2):
        v=b+sum(a*q for a,q in zip(row,h1));h2.append(v if v>0. else 0.)
    return tanh(_SV_BO+sum(a*q for a,q in zip(_SV_WO,h2)))

def _blended_value(st,side,goals,scale):
    hand=tanh(evaluate(st,side,goals)/scale)
    neural=_student_value(st,side,goals)
    return (1.-VALUE_BLEND)*hand+VALUE_BLEND*neural
# <<STUDENT_VALUE_END>>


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
        self.mm=_blended_value(st,side,goals,480.)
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
        sv=_blended_value(st,side,self.goals,560.)
        return sv if side==start_side else -sv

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
                v=_blended_value(node.st,node.side,self.goals,520.)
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
                v=_blended_value(node.st,node.side,self.goals,520.)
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
                v=_blended_value(node.st,node.side,self.goals,520.)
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
