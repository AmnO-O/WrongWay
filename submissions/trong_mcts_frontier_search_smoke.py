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

# <<FRONTIER_SEARCH_STUDENT_BEGIN>>
_FS_MEAN=[1.0,0.2750000059604645,0.2750000059604645,0.0,0.899999737739563,1.0,0.049999985843896866,0.0,0.3125,0.6875,0.0,0.25,-0.47869306802749634,0.21875,0.5,0.28125,0.015625,0.0546875,0.0,0.0,0.0,0.1875,0.0,0.015625,0.02734375,0.01171875,0.015625,0.22968749701976776,0.22343751788139343,0.23828125,0.263671875,0.0,0.28125,0.0,0.6875,0.6249999403953552];_FS_STD=[1.0,0.125,0.125,1.0,1.0,1.0,1.0,1.0,0.3125,0.3125,1.0,1.0,0.4073803722858429,0.4133986532688141,0.5,0.4496092200279236,0.15229366719722748,0.11749958992004395,1.0,1.0,1.0,0.3590351641178131,1.0,0.15229366719722748,0.05167483165860176,0.0364350751042366,0.05182226374745369,0.16623562574386597,0.16582387685775757,0.18647997081279755,0.2077210694551468,1.0,0.4496092200279236,1.0,0.4635123908519745,0.3307189643383026];_FS_W=[[-0.0012478081043809652,0.09540070593357086,-0.13118071854114532,-0.12265649437904358,-0.0593816377222538,0.044692881405353546,-0.0020905649289488792,0.13214822113513947,-0.020784109830856323,0.05009552463889122,-0.050368838012218475,-0.032760895788669586,-0.15322647988796234,-0.1043965145945549,-0.06270144134759903,0.00017523625865578651,0.07188884913921356,0.1060004010796547,-0.11299017071723938,-0.07257712632417679,0.060536183416843414,0.1443907469511032,-0.03430002182722092,0.13071826100349426,-0.020863458514213562,0.011637000367045403,0.1569128781557083,-0.16060811281204224,-0.11092046648263931,-0.04819268733263016,-0.07096292078495026,0.1440000981092453,-0.11402861773967743,-0.07672213017940521,-0.11748635768890381,-0.16207730770111084],[-0.09729006886482239,0.14926505088806152,0.08036845177412033,0.08077874779701233,0.01290908083319664,-0.08544723689556122,0.028932396322488785,-0.15561576187610626,-0.12642642855644226,-0.07992291450500488,0.1051563024520874,0.097720205783844,-0.06791406869888306,-0.012012472376227379,0.11259237676858902,0.15968649089336395,0.06014828011393547,0.016516735777258873,0.11174771189689636,-0.09813371300697327,0.031057339161634445,-0.13521631062030792,-0.1155143454670906,-0.0920959860086441,0.08141134679317474,0.07302458584308624,-0.10471439361572266,0.05634992942214012,0.09749404340982437,-0.01503732055425644,0.012362223118543625,0.038617439568042755,0.09739375859498978,0.16003231704235077,-0.1224374920129776,-0.05507954955101013],[0.0655016303062439,0.14409396052360535,0.15103694796562195,0.14705942571163177,0.03337432071566582,-0.1449304223060608,0.01534533966332674,-0.10426754504442215,-0.16132807731628418,0.1540844738483429,0.12672661244869232,-0.16625463962554932,0.03719565272331238,-0.022076768800616264,-0.03342672064900398,-0.08229275792837143,0.07009332627058029,-0.09271742403507233,0.061098553240299225,0.08428466320037842,0.11931192874908447,0.06831859052181244,-0.16495585441589355,-0.10211548954248428,0.07721921056509018,0.028884276747703552,-0.13601510226726532,-0.10196969658136368,0.150791734457016,0.10630306601524353,-0.07867065817117691,-0.041947461664676666,-0.16476629674434662,-0.002995684277266264,-0.13150987029075623,-0.13455931842327118],[-0.00918327085673809,0.031026892364025116,-0.06225232034921646,0.09889626502990723,-0.10251451283693314,0.15122832357883453,0.11413422226905823,-0.14054712653160095,-0.047483429312705994,0.013523153960704803,0.02431684359908104,0.03952903300523758,0.05947425961494446,0.01596827059984207,-0.08732473850250244,0.08486727625131607,-0.15388993918895721,-0.09279952198266983,-0.041721634566783905,-0.08118554949760437,-0.05830555409193039,-0.13061869144439697,-0.035452522337436676,0.041610922664403915,-0.1145765632390976,-0.002568317810073495,0.11330899596214294,-0.011130772531032562,0.010633900761604309,-0.008379209786653519,0.039724599570035934,0.1059732437133789,0.16387680172920227,0.10584264993667603,0.15225064754486084,-0.018038518726825714],[-0.1497202217578888,-0.08501049876213074,0.10748656094074249,-0.0010804084595292807,-0.0835445448756218,-0.12771859765052795,-0.1560247242450714,-0.14066800475120544,-0.027808483690023422,0.08540333807468414,0.09010684490203857,-0.16073861718177795,0.09796776622533798,-0.13641344010829926,-0.029239606112241745,-0.06158393248915672,-0.03809935227036476,-0.038719333708286285,-0.14955830574035645,-0.14390629529953003,-0.026079904288053513,-0.003840273478999734,-0.07571247220039368,0.05678636580705643,-0.14401397109031677,-0.005263239145278931,0.15256601572036743,-0.0619865357875824,0.15649592876434326,0.06635426729917526,-0.14441481232643127,0.10544955730438232,-0.013237573206424713,-0.0744011253118515,0.1392708420753479,-0.1286872774362564],[0.01788414642214775,-0.04088996350765228,0.11302356421947479,0.046524085104465485,0.07857202738523483,0.05885981768369675,-0.04020289331674576,-0.035050906240940094,-0.13135169446468353,0.08431215584278107,0.13232965767383575,0.11403745412826538,-0.11157622188329697,0.01341891661286354,-0.12347543984651566,-0.09773073345422745,-0.09112226963043213,0.06294309347867966,-0.09931884706020355,-0.0036361957900226116,0.0070113530382514,0.11342222988605499,-0.12598665058612823,-0.1084233894944191,-0.1025817021727562,0.11066588759422302,-0.05391724035143852,0.13459257781505585,0.054278887808322906,0.015118192881345749,-0.007229328155517578,-0.03294692188501358,0.014927663840353489,-0.038057439029216766,-0.007152510806918144,0.015279894694685936],[-0.1303674876689911,-0.09335607290267944,0.128581240773201,-0.135257750749588,-0.012612192891538143,0.16487310826778412,0.06016137823462486,0.004718839190900326,-0.13843411207199097,0.07656212151050568,-0.11871344596147537,-0.04731070250272751,-0.061919182538986206,-0.030680429190397263,0.00782228633761406,0.14346705377101898,0.014806129038333893,0.14328303933143616,0.10195207595825195,-0.10536897927522659,0.07475066184997559,-0.12381549179553986,-0.07063750922679901,0.0430201031267643,0.061031196266412735,0.13103677332401276,-0.04765065386891365,0.006265978328883648,0.09180308878421783,-0.15518277883529663,0.12649594247341156,-0.13782037794589996,0.008296233601868153,-0.028336118906736374,-0.08177947998046875,0.02802770957350731],[0.13781975209712982,-0.04273862764239311,-0.09296770393848419,-0.061639800667762756,-0.1627606451511383,0.07523231208324432,-0.07979905605316162,-0.11122336983680725,-0.10199818760156631,0.10180729627609253,0.08826225996017456,0.12792028486728668,0.06645454466342926,-0.04966563731431961,-0.04058836027979851,0.04323538392782211,0.1430070996284485,0.05131518468260765,-0.07885754853487015,-0.07834622263908386,-0.15757814049720764,0.04200524836778641,-0.09353040158748627,-0.1425946056842804,0.1521495133638382,-0.11423879116773605,-0.01295642089098692,0.041747983545064926,-0.0006920178420841694,-0.11814954876899719,-0.14072103798389435,0.13284705579280853,0.021136846393346786,0.13827072083950043,-0.061859775334596634,0.04309826344251633]];_FS_B=[-0.03211400657892227,-0.0014131132047623396,-0.09550493955612183,0.050381895154714584,0.046709656715393066,-0.00943333562463522,-0.043484535068273544,-0.09673468768596649]
_FS_WP=[0.2504999339580536,-0.2691962420940399,0.1508118212223053,-0.1248876079916954,-0.16503983736038208,0.057522378861904144,-0.1896132528781891,0.08746350556612015];_FS_BP=0.07267837971448898;_FS_WQ=[-0.268501877784729,0.05886610597372055,0.14459577202796936,0.13416093587875366,-0.04973897337913513,-0.29583901166915894,-0.06040029972791672,0.11679214984178543];_FS_BQ=-0.13499554991722107
_FS_POLICY_BLEND=0.1;_FS_Q_BLEND=0.1
def _fs_features(st,side,goals,action,heuristic_score=0.):
    p,op=st[side],st[1-side];wme,wop=st[2+side],st[2+(1-side)];bd,br,used=st[4],st[5],st[6]
    dme=dcalc(bd,br,p,goals[side]);dop=dcalc(bd,br,op,goals[1-side]);pr,pc=divmod(p,9);rr,rc=divmod(op,9);rot=goals[side]==0
    cpr=8-pr if rot else pr;crr=8-rr if rot else rr
    f=[1.,dme/20.,dop/20.,(dop-dme)/20.,wme/10.,wop/10.,used.bit_count()/20.,float(abs(pr-rr)+abs(pc-rc)==1),cpr/8.,crr/8.,(pc-4)/4.,(rc-4)/4.,max(-3.,min(3.,heuristic_score/220.)),float(action<81),float(81<=action<145),float(action>=145)]
    x=[0.]*20
    if action<81:
        nr,nc=divmod(action,9);nd=dcalc(bd,br,action,goals[side]);mo=pawn_moves(op,action,_mask_cached(bd,br));gj=any(dcalc(bd,br,q,goals[1-side])<=dop-2 for q in mo)
        x[0]=max(-2.,min(2.,dme-nd))/2.;x[1]=nd/20.;x[2]=float(abs(nr-pr)+abs(nc-pc)>1);x[3]=float(nr==goals[side]);x[4]=float(nc in (0,8));x[5]=1.-abs(nc-4)/4.;x[6]=float(gj);x[7]=((8-nr if rot else nr)-cpr)/2.
    else:
        wall=action-81;gain,harm,no,nm=wall_profile(st,side,wall,goals,(dme,dop));slot=wall&63;wr,wc=divmod(slot,8);links=sum(1 for q in NEAR[wall] if used>>q&1)
        x[8]=min(gain,8)/8.;x[9]=min(harm,8)/8.;x[10]=max(-8,min(8,gain-harm))/8.;x[11]=min(no,20)/20.;x[12]=min(nm,20)/20.;x[13]=(abs(wr+.5-rr)+abs(wc+.5-rc))/16.;x[14]=(abs(wr+.5-pr)+abs(wc+.5-pc))/16.;x[15]=min(links,4)/4.;x[16]=float(wall>=64);x[17]=float(gain>=2);x[18]=float(harm==0);x[19]=(wme-1)/10.
    return f+x
def _fs_eval(st,side,goals,action,heur):
    z=[(v-m)/s for v,m,s in zip(_fs_features(st,side,goals,action,heur),_FS_MEAN,_FS_STD)];h=[]
    for row,b in zip(_FS_W,_FS_B):
        v=b+sum(a*q for a,q in zip(row,z));h.append(v if v>0 else 0.)
    return _FS_BP+sum(a*q for a,q in zip(_FS_WP,h)),tanh(_FS_BQ+sum(a*q for a,q in zip(_FS_WQ,h)))
def _fs_rank(st,side,goals,ranked):
    if len(ranked)<2:return ranked,{a:_fs_eval(st,side,goals,a,h)[1] for h,a in ranked}
    vals=[];qmap={}
    for h,a in ranked:
        p,q=_fs_eval(st,side,goals,a,h);vals.append(p);qmap[a]=q
    mu=sum(vals)/len(vals);sd=sqrt(sum((v-mu)**2 for v in vals)/len(vals)) or 1.;out=[]
    for (h,a),v in zip(ranked,vals):out.append((_FS_POLICY_BLEND*(v-mu)/sd+(1.-_FS_POLICY_BLEND)*max(-3.,min(3.,h/220.)),h,a))
    out.sort(reverse=True);return [(h,a) for _,h,a in out],qmap
# <<FRONTIER_SEARCH_STUDENT_END>>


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
        root.unseen,student_q=_fs_rank(st,0,goals,root.unseen)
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
                    if a in student_q:score=(1.-_FS_Q_BLEND)*score+_FS_Q_BLEND*student_q[a]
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
