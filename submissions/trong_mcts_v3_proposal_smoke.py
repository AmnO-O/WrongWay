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

# <<STUDENT_POLICY_BEGIN>>
# Tiny state-action policy distilled offline from champion.pt. Runtime is
# standard-library-only; the teacher model and PyTorch are not required.
_SP_MEAN = [1.0,0.6515870094299316,0.31071409583091736,-0.3408728539943695,0.742857038974762,0.40317463874816895,0.4269842207431793,0.0,0.3025793731212616,0.579365074634552,-0.2976190447807312,0.2123015820980072,-0.3521645665168762,0.1428571492433548,0.5555555820465088,0.30158731341362,0.007936508394777775,0.085317462682724,0.0,0.0,0.0,0.0992063507437706,0.0,0.0,0.0644841268658638,0.0456349216401577,0.01884920708835125,0.2952381372451782,0.5837299823760986,0.2197420597076416,0.3030754029750824,0.01785714365541935,0.30158731341362,0.1349206417798996,0.6190476417541504,0.546032190322876]
_SP_STD = [1.0,0.2528359293937683,0.10130246728658676,0.2606007158756256,0.18491896986961365,0.35477176308631897,0.2687899172306061,1.0,0.2778858244419098,0.2609713077545166,0.17169292271137238,0.2250826060771942,0.39655619859695435,0.34992748498916626,0.4969038963317871,0.4589471220970154,0.1664775311946869,0.23696722090244293,1.0,1.0,1.0,0.25603699684143066,1.0,0.14085903763771057,0.10295026749372482,0.08712100982666016,0.08635517954826355,0.16225458681583405,0.3348672389984131,0.15703850984573364,0.17413827776908875,0.06438487023115158,0.4589471220970154,0.3416388928890228,0.48562091588974,0.28049013018608093]
_SP_W1 = [[-0.0012478078715503216,0.09051431715488434,-0.14877474308013916,-0.13226403295993805,-0.06647568196058273,0.041998934000730515,-0.0007443641079589725,0.13214819133281708,-0.017001502215862274,0.04282842576503754,-0.04305568337440491,-0.021689563989639282,-0.17120084166526794,-0.1222827285528183,-0.05749604478478432,0.01772654987871647,0.05396456643939018,0.0881071537733078,-0.11299015581607819,-0.0725771114230156,0.06053617596626282,0.12672413885593414,-0.03430001437664032,0.12925414741039276,-0.02843812294304371,0.028171300888061523,0.1416698694229126,-0.14276506006717682,-0.09301456063985825,-0.030212197452783585,-0.053036581724882126,0.15419302880764008,-0.09647728502750397,-0.06754472106695175,-0.10460694879293442,-0.1441899538040161],[-0.0972900539636612,0.13219255208969116,0.06883874535560608,0.0915638729929924,0.01969733089208603,-0.07451973855495453,0.01725424826145172,-0.15561573207378387,-0.12220782786607742,-0.08107034862041473,0.10745882987976074,0.0892472043633461,-0.06495572626590729,0.004952824674546719,0.10821681469678879,0.1547665148973465,0.07582979649305344,0.03322761133313179,0.11174769699573517,-0.09813369810581207,0.031057335436344147,-0.11831815540790558,-0.11551433056592941,-0.08958350121974945,0.08528638631105423,0.0668715164065361,-0.08830644935369492,0.04172901064157486,0.08025547116994858,-0.031984973698854446,0.002249556127935648,0.03588828071951866,0.09247378259897232,0.16133137047290802,-0.1382046490907669,-0.06000925973057747],[0.0655016154050827,0.12684869766235352,0.13492190837860107,0.15530286729335785,0.0427415557205677,-0.13479505479335785,0.00525402557104826,-0.10426753014326096,-0.15964870154857635,0.1490439921617508,0.13364389538764954,-0.16441626846790314,0.01937628909945488,-0.03992696851491928,-0.015574519522488117,-0.06446899473667145,0.05233564227819443,-0.11066959798336029,0.06109854578971863,0.08428464829921722,0.11931191384792328,0.050768736749887466,-0.16495582461357117,-0.10191154479980469,0.09403372555971146,0.045168135315179825,-0.1290372759103775,-0.08408449590206146,0.16874033212661743,0.12388960272073746,-0.06079787388443947,-0.03005857579410076,-0.14694251120090485,0.001816362957470119,-0.11391578614711761,-0.1168254092335701],[-0.009183268994092941,0.028589120134711266,-0.06360457092523575,0.1017993837594986,-0.09726959466934204,0.15485119819641113,0.11036954075098038,-0.14054709672927856,-0.044081080704927444,0.010201524943113327,0.01635577715933323,0.03958979249000549,0.07489601522684097,0.0218851026147604,-0.07065176218748093,0.06761043518781662,-0.1479731649160385,-0.08688267320394516,-0.04172162711620331,-0.08118553459644318,-0.05830554664134979,-0.12470182031393051,-0.03545251488685608,0.03562605381011963,-0.09826474636793137,0.002693622140213847,0.12788967788219452,-0.016462227329611778,-0.00499454652890563,-0.025271529331803322,0.022501826286315918,0.1102069765329361,0.14661993086338043,0.11650238186120987,0.1465214639902115,-0.02305561676621437],[-0.1497201919555664,-0.09032060950994492,0.11024594306945801,0.009857065044343472,-0.07202216982841492,-0.11673847585916519,-0.16691091656684875,-0.14066797494888306,-0.03958616778254509,0.09490904957056046,0.09512465447187424,-0.16324764490127563,0.11560923606157303,-0.11885761469602585,-0.045952245593070984,-0.07941629737615585,-0.02057475596666336,-0.020925374701619148,-0.14955827593803406,-0.14390626549720764,-0.026079900562763214,0.01383955031633377,-0.07571245729923248,0.07177652418613434,-0.14365513622760773,-0.004837643820792437,0.15247267484664917,-0.07927947491407394,0.1386340856552124,0.04872903227806091,-0.1618555188179016,0.11120329797267914,-0.031069954857230186,-0.0654141753911972,0.12131374329328537,-0.14571651816368103],[0.017884142696857452,-0.04554366320371628,0.12894533574581146,0.05698022246360779,0.09032338112592697,0.06916975975036621,-0.0503648966550827,-0.0350508987903595,-0.13970138132572174,0.09371304512023926,0.13353955745697021,0.10304331034421921,-0.1287226527929306,-0.0002441436517983675,-0.10691685974597931,-0.10146276652812958,-0.09607495367527008,0.047450676560401917,-0.09931883215904236,-0.0036361953243613243,0.007011352106928825,0.09835245460271835,-0.12598662078380585,-0.10587910562753677,-0.09885918349027634,0.12660861015319824,-0.07044443488121033,0.15097978711128235,0.05775464326143265,0.021472513675689697,0.008084905333817005,-0.04241429641842842,0.011195614002645016,-0.04827674850821495,-0.010828557424247265,0.0312051884829998],[-0.1303674578666687,-0.09480394423007965,0.12544359266757965,-0.14555610716342926,-0.00540213193744421,0.1660715937614441,0.055667441338300705,0.004718838259577751,-0.15240797400474548,0.08900944143533707,-0.11056630313396454,-0.038788460195064545,-0.04466841742396355,-0.013347115367650986,-0.008363417349755764,0.1256270855665207,0.03163190558552742,0.16071033477783203,0.10195206105709076,-0.1053689643740654,0.07475064694881439,-0.1066756471991539,-0.07063749432563782,0.05118018016219139,0.050390951335430145,0.12145128846168518,-0.05180859565734863,-0.011431565508246422,0.07429426163434982,-0.17210938036441803,0.10893498361110687,-0.14917750656604767,-0.009543688967823982,-0.027406252920627594,-0.09878969192504883,0.01117230486124754],[0.13781972229480743,-0.045369796454906464,-0.08765127509832382,-0.060013968497514725,-0.16489183902740479,0.07574265450239182,-0.08047794550657272,-0.11122335493564606,-0.09547945857048035,0.09742861986160278,0.08207757771015167,0.11812631785869598,0.07241955399513245,-0.04372931644320488,-0.05845532566308975,0.0377047173678875,0.14893309772014618,0.05725005641579628,-0.07885753363370895,-0.07834620773792267,-0.15757811069488525,0.04773139953613281,-0.09353038668632507,-0.15344491600990295,0.1356467604637146,-0.11788807064294815,-0.017216799780726433,0.03579480201005936,-0.00662578921765089,-0.12392297387123108,-0.14668409526348114,0.12195216864347458,0.015606187283992767,0.13195212185382843,-0.06764373928308487,0.03716867044568062],[-0.03811268508434296,0.0002035955258179456,-0.1107025295495987,0.04542626067996025,0.0555429644882679,-0.01457054540514946,-0.028649060055613518,-0.10273827612400055,0.10679494589567184,-0.11680448800325394,0.07586575299501419,-0.04657286778092384,-0.07048369944095612,0.025201544165611267,-0.07908414304256439,0.030905570834875107,0.04143952950835228,-0.11529954522848129,0.02774975448846817,0.07098816335201263,0.06597180664539337,-0.025779062882065773,-0.13663122057914734,-0.01698649860918522,0.06748872250318527,-0.07228098064661026,0.07319346815347672,0.10277412831783295,-0.09161160886287689,-0.006830325350165367,0.060348447412252426,0.021745435893535614,0.0064266882836818695,0.02914458140730858,-0.11900864541530609,0.018239974975585938],[0.11541162431240082,0.16195563971996307,0.09612402319908142,0.012771042995154858,0.06975173205137253,-0.09052841365337372,-0.1291527897119522,-0.14332012832164764,0.15575721859931946,0.10796922445297241,-0.10381553322076797,0.0765095204114914,0.13774925470352173,0.1785387247800827,0.13383623957633972,0.11723361164331436,-0.02632889710366726,-0.04652085155248642,0.13684143126010895,0.09339658915996552,-0.10029646754264832,0.16163572669029236,0.08052639663219452,0.08876009285449982,-0.1161021813750267,0.03649154305458069,-0.0703384056687355,0.11828605830669403,-0.04194098338484764,0.053198955953121185,0.0176960788667202,0.05912797898054123,-0.0685298815369606,0.07489706575870514,-0.1283067911863327,0.025807414203882217],[-0.11276528239250183,-0.17270471155643463,-0.12509578466415405,0.14075808227062225,0.09840210527181625,0.16504167020320892,0.12499075382947922,-0.14884084463119507,-0.10262974351644516,-0.026784498244524002,-0.11913938820362091,0.10434365272521973,-0.1377524733543396,-0.0922686830163002,-0.15177202224731445,-0.08279329538345337,0.1257421225309372,0.12498737126588821,0.11930625140666962,0.1286878138780594,0.1481976956129074,-0.053875844925642014,0.07333365082740784,0.1375236064195633,0.06381330639123917,0.17560100555419922,0.08098101615905762,0.11470864713191986,-0.04650750383734703,0.09133048355579376,0.030312778428196907,-0.027882149443030357,-0.08212067186832428,-0.09064844995737076,-0.11886729300022125,0.12233532965183258],[0.11848850548267365,-0.008245572447776794,-0.08812987059354782,0.12656047940254211,0.09668590873479843,0.008789271116256714,-0.06897435337305069,0.15317459404468536,0.0741608738899231,-0.1254722774028778,0.15155074000358582,0.12688051164150238,-0.04876898601651192,0.10555429011583328,-0.10590004920959473,-0.03791634365916252,0.1534372866153717,0.018903294578194618,-0.11786966770887375,-0.0557054728269577,-0.0452408492565155,-0.020568907260894775,0.015950091183185577,0.15192435681819916,-0.0013468366814777255,-0.10922253131866455,0.009511951357126236,0.0681924894452095,0.0707046315073967,-0.16411840915679932,-0.04174773767590523,-0.13563726842403412,-0.08291153609752655,0.05948459729552269,-0.129921555519104,0.05053751915693283]]
_SP_B1 = [0.12951399385929108,-0.0005825015250593424,-0.122970350086689,-0.07161588966846466,0.027167564257979393,-0.11735400557518005,0.07281041890382767,-0.13945278525352478,-0.16887132823467255,-0.15148918330669403,-0.04450416564941406,0.12385203689336777]
_SP_W2 = [-0.26152753829956055,0.23313090205192566,-0.10392233729362488,0.07282014936208725,0.015321210958063602,-0.2639244496822357,0.23317737877368927,0.1674027293920517,0.2793838083744049,0.1493188738822937,-0.18085652589797974,0.2521304786205292]
_SP_B2 = 0.024928605183959007
_SP_BLEND = 0.1

def _student_features(st, side, goals, action, heuristic_score=0.0):
    p,op=st[side],st[1-side];wme,wop=st[2+side],st[2+(1-side)]
    bd,br,used=st[4],st[5],st[6]
    dme=dcalc(bd,br,p,goals[side]);dop=dcalc(bd,br,op,goals[1-side])
    pr,pc=divmod(p,9);orow,oc=divmod(op,9);rot=goals[side]==0
    cpr=8-pr if rot else pr;cor=8-orow if rot else orow
    f=[1.,dme/20.,dop/20.,(dop-dme)/20.,wme/10.,wop/10.,used.bit_count()/20.,
       float(abs(pr-orow)+abs(pc-oc)==1),cpr/8.,cor/8.,(pc-4)/4.,(oc-4)/4.,
       max(-3.,min(3.,heuristic_score/220.)),float(action<81),
       float(81<=action<145),float(action>=145)]
    x=[0.]*20
    if action<81:
        nr,nc=divmod(action,9);nd=dcalc(bd,br,action,goals[side])
        mo=pawn_moves(op,action,_mask_cached(bd,br))
        gj=any(dcalc(bd,br,q,goals[1-side])<=dop-2 for q in mo)
        x[0]=max(-2.,min(2.,dme-nd))/2.;x[1]=nd/20.
        x[2]=float(abs(nr-pr)+abs(nc-pc)>1);x[3]=float(nr==goals[side])
        x[4]=float(nc in (0,8));x[5]=1.-abs(nc-4)/4.;x[6]=float(gj)
        x[7]=((8-nr if rot else nr)-cpr)/2.
    else:
        wall=action-81;gain,harm,no,nm=wall_profile(st,side,wall,goals,(dme,dop))
        slot=wall&63;wr,wc=divmod(slot,8)
        links=sum(1 for q in NEAR[wall] if used>>q&1)
        x[8]=min(gain,8)/8.;x[9]=min(harm,8)/8.
        x[10]=max(-8,min(8,gain-harm))/8.;x[11]=min(no,20)/20.;x[12]=min(nm,20)/20.
        x[13]=(abs(wr+.5-orow)+abs(wc+.5-oc))/16.
        x[14]=(abs(wr+.5-pr)+abs(wc+.5-pc))/16.;x[15]=min(links,4)/4.
        x[16]=float(wall>=64);x[17]=float(gain>=2);x[18]=float(harm==0);x[19]=(wme-1)/10.
    return f+x

def _student_logit(st,side,goals,action,heuristic_score):
    raw=_student_features(st,side,goals,action,heuristic_score)
    z=[(v-m)/s for v,m,s in zip(raw,_SP_MEAN,_SP_STD)]
    h=[]
    for row,b in zip(_SP_W1,_SP_B1):
        v=b+sum(a*q for a,q in zip(row,z));h.append(v if v>0. else 0.)
    return _SP_B2+sum(a*q for a,q in zip(_SP_W2,h))

def _student_order(st,side,goals,ranked):
    if len(ranked)<2:return ranked
    vals=[_student_logit(st,side,goals,a,h) for h,a in ranked]
    mu=sum(vals)/len(vals);var=sum((v-mu)*(v-mu) for v in vals)/len(vals)
    sd=sqrt(var) if var>1e-8 else 1.
    out=[]
    for (heur,a),v in zip(ranked,vals):
        nz=(v-mu)/sd;hz=max(-3.,min(3.,heur/220.))
        # Keep the ORIGINAL heuristic score. The student changes only action
        # order for progressive widening; pprior, rollout and tactical scoring
        # remain on the engine's proven scale.
        out.append((_SP_BLEND*nz+(1.-_SP_BLEND)*hz,heur,a))
    out.sort(reverse=True)
    return [(heur,a) for _,heur,a in out]

def _student_proposal_score(st,side,goals,action):
    wall=action-81;bd,br=st[4],st[5];p,op=st[side],st[1-side]
    dme=dcalc(bd,br,p,goals[side]);dop=dcalc(bd,br,op,goals[1-side])
    gain,harm,no,nm=wall_profile(st,side,wall,goals,(dme,dop))
    if no>=999 or nm>=999:return None
    value=90.*(gain-harm-1)-21.
    if gain>=2:value+=12.
    if gain>=4:value+=min(35.,4.*(gain-3))
    if st[6]:
        links=sum(1 for q in NEAR[wall] if st[6]>>q&1)
        value+=min(16.,6.*links)
    if st[2+(1-side)]==0 and dme<=dop and gain<=1:value-=170.
    if dme<=3 and dme<=dop and gain<2:value-=90.
    return value

def _student_add_proposals(st,side,goals,ranked,allowed,k):
    """Insert top-k novel neural walls; never reorder/replace old candidates."""
    if k<=0 or st[2+side]<=0:return ranked
    existing=set(a for _,a in ranked)
    walls=(allowed if allowed is not None else range(128))
    novel=[]
    for wall in walls:
        action=81+wall
        if action in existing or st[6]&CONF[wall]:continue
        heur=_student_proposal_score(st,side,goals,action)
        if heur is None:continue
        # Do not bypass the root's immediate-loss safety filter.
        child=apply(st,side,action)
        pm=pawn_moves(child[1-side],child[side],_mask_cached(child[4],child[5]))
        if any(q//9==goals[1-side] for q in pm):continue
        neural=_student_logit(st,side,goals,action,heur)
        novel.append((neural,heur,action))
    novel.sort(reverse=True)
    additions=[(heur,action) for _,heur,action in novel[:k]]
    # Existing relative order is untouched. Put proposals after the two safest
    # established candidates so each gets searched early without taking over.
    cut=min(2,len(ranked))
    return ranked[:cut]+additions+ranked[cut:]
# <<STUDENT_POLICY_END>>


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
        root.unseen=_student_add_proposals(st,0,goals,root.unseen,allowed,2)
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
