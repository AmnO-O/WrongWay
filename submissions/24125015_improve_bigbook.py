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

import base64
import json
import zlib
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

_BOOK=json.loads(zlib.decompress(base64.b85decode('c-pm{S$6C=5@h#M-}=Bj^w#?H-rKH&BmhQ)6rrcgs*}T$2!a@VG&ldh|EuLIeR;?K&;Pam{hw05{+GV=_w^_3%l+^F`1tid{kc8UzkCQyfBY3(YU9b=)}M!z^#b>mTrczI=}Uj_Hun1bHU9kh_Wbp8{nW;9$MdoDlCyp_dHu~r?@QB=wRGQVipj?wy~{rN;CstaKW-t#FlLncI^uX^=(*}QO4frVmymi)`h`+_j;Z%l^^TNU@;>yMHCm3@rOJD+G1Hg+-sV^SdX~$&oFo48Ea#Yge0lwfJ~!vf=ku(3$=D{o+^u7V?7K_O{bs5R8-rVhbz@jfu_yiYizThWJH6r<)30Otko6lH@E3DUImgh$vH6kB_ha0wahv{1CB~1Jw&moScOlI+i2WM3#*#|mfP6gR;zLQk_VBp4Jm<Z0)i?L?0(XtwTg}I~`t)_+=4<Pk_HRyZ(>hc=($0~`-sLY_kC?p{N)HC#v=JXHbSR;Qm})7kwL3>IHhLVRyPUOPJ!|Y%KV0q7TZlbWm#=N~VTe%Oz6ZIBbkv{c_9%EmFfpZnJUoT8(VwUO_*C?E9rcfgr^XuE&$>z5tW&Io3SCRh4tm%1(Y{3A>b0YJdxnLt+VvLnRn=sGPflB$T8r7X`gks#&mnts^ipyxkKXBY&XRXp!c_H0uR1nfBe<sR+@;F-c#1iP5Ss*R)*kC<1r5R$rRK6ET+p5b{aaeZhaOJu<Ja3N_Pjm*$?M1S<AT}r>+<@NW0W*{_Ihncapz9?vOT}PUl*gidVjwzqOa!w6;W4vaT*~dlZNg#0V#qSV@uqp^ZB+tuL(3}pjUOzeY;ISb3&B5cHJnSSF=EOr@F!d=mK$O^ue)p-JkQI?Pi4ZpyX%OOH64?<LJ<Fm(w$&;@i=O;<Mv;J@C!&$FJwrL@3&r&>hmoM83w?g6XN?+%uD+Nz~NBsN;g@#I)#ANy~3fmAQ|e^;@Z@BE8LWN}Cj&TF38%7D7+b*xKt_bk(K~ZtH;C>-CTXQH>$XgwV;=ccW{a&VdA0suKJfr}wT)eCo4&s&q}~OQJ03*wxx&3=+4RQ|^*?-TtU%R7XH<>&H=d$ho9n3np%*(Iq4~w9+xHw8dn+#&1$;I#W6@lFXVUhMzW~MLnTw(?dBfrgu@lt0UKS05##N2fbD;b2>G_mKTc?fg1m-`E!GoH~jq<_`~RxsHn#$q}EFbW>{wZ@kgH!_%U}PTqh>i@q%P8IKChTDQpRm6p;=eeSz+SmO1-V0Oh`3XZI^xSno>DgoFE~9UR>%Y^F5$huJ+7F8?&WXW~cmtElFrqm{Dj87o6K+iCce3O_57&azc>6k^s5519PfKlOK*UUA6$&aEh3@&JQf(~}%`vH~S>DmForZpdBVnX!lZB_4KP=O1P_KGsy#GTc8*?-;PG(r}%hbf@+vqGzx9C2f83*|ER6<~r8M&7z+@^KZ84$@cBhnMj$_)0Vqd5U#S3s^%tdL4Uazo;fx;5#@IiOw(AX+lZ1Arkj5;&05;s1o7C!nquJG%g9T*{~t|Q>P5Or*TKiK*amZGUl1@-Xf2qr{n5N76=l==d^zH$<>I-VMTSn`w#xe9P<}LT`5@AvK3p!TNo9r(HuPacpsvHG>s@gWY+}hRIz^LC?4d-R7F-v_MV;^u*Sj%k8R_LTW?62G&M|V-tR=KHFRxAiY~I=-oscFMC(qk9)+C#u_(#(|mOG50hYk97^B$wS%|MlYck=nFol%5V<D5THK6v-C%<OG)M`LN#bssj%<1`!P9_zJHI@;`N%tje<CB*Y4+|5Qw$X0@`fitsFa#F|Zilpsw_uJ7IL3lmz&G3sLo@VJb{s$V;j1(-@<3$fLbeqU$x>BZ%jEvgi47@q}M#g<ulwVJJtcUCC(0?`SW9+ucY>x=j*)J)#&mxDiX|?10Ryxl~+{0YaTzd3H#Yt=*Or94@c<Yo%4R7NUUx@$3<Zad0(f@q<w)VUs4fVtHiP>PM#PI3#i<2+4INo6d9wZU^oPC$&F2hJC^YhvBQvKc)OhO6i1tFRe(uZX^ix>u4$BzPzT9^<CC-inIAwo`!?T@iF`KDp8b&2_WI(aGPB6T3&W*L9A<K=(qMoBzt(x_W$RBT{b!l(xc<IMYlly_>iCw$=?%w&4%7F7E<c}5!0r$ZD<#l%K@sz?j)HW!Gp6ETqXE_zja?iBofa?ibjU(fEDPtasivi#^kovTkK+e?l511C4Ho<{EB4xUMtLI7KmRJOJzT|St4!3pL_q14m#1+@_MP(yz<^EG{RCSLw*<}>$HFTHinTuwHo>ThN)qveXSNIU0CDXufGgeZSC^KuHgVrns$LwEhz%#X7eEL(VJ#=o2TF*=8_ocim>x$DVxpL=ax@~GjjR5X(&aGD|-yiDcz!_>Pu7TeT2IWte<Bghw(oWuM(qxs$}1`C<GKb-k`()}3x?`A#+ub0;S<3*3y#fwh=+f`3!tus;b=W`#qp>PfV$CJ0@kY;ZQ79IM4DN6WPzAZ6`cW0kvV>%}_FH=lvsBam$a1I~5UatEXa+Ig0U;1G3rN||&wFEbfky}P-q~+xDS4sCcvqSpoEK?~=XE!}$qEZd=rFw{0CQ7DHEQ^DD<Yai_%*p8Iy~@&wrpSCE=8wlG8|1_nM7KR=sTdimdg^c@Jdyv3-$)APcqokdaXb23@7l6fVLbNZyJo5i#KVW*g`FI($KLy{BLg1$XWw;t6#kR%I@|<%*ZeNoq%t5!nCW^K@sKS##D=Yz!<2ikM4{b$8Ge6>Yr<-^1#@=#xz1IUDIOAGR(TLjHgUy(=sMTy7v4=tT@zWjUDrjj<co;69`i)gy>1t$v!feZ-%Zi{Jj1J>#FsyrF>*~WRNq=8CD8SkFN6)fv!qQV0U*aVNB|J$PZ*xMilJtU_&qm?^}(1+y1Us$4XH<6NfHEv+!Dj(+)8HfRGcOEv?w|Ic;#a6V>Uuwk{uE?+AM8dlEoCrA+!<0d%mJBOY)FcXpQ_9Q6NpKxkmo*MXUuR(6gV|vd5=yO8rPeTrzO~`4QQjD2s>BYx?#YTK5)1Ai(I5yVaINBC6Et<<<N0V$G!>NQS0Fq||k-rgJ)NUJjbm^I^Ls`@@l$J^g{L(6k-z2@#i(<x&-00$Q)sMrfPMi%;|=X>)UTx*?j2yg;22d6CsWU(z#(n#PgHt;_Mt&({~T9ye1OCfaa1AG+Y(u_7-HDOnZ$c9x3J`79tuIEeaauR~c1VQ;B}?(kfbd-Ykl>YA4#RioXNQ>xeNk~+eWl@E}x$?~O(=A}>3>#~1!SiNpQjk;u5!T9<5QIIOE@@XyXtIu(q2$Y)c<^uP4xYoK>y2-ify;?w%*<4+nPfg3kr~wl8hlbE?a?g*ozKMar7U{Z?bsJ&7ObSlMf~F8tAVU9i2Z?L>MnZ*6CmS;klop}OX>}}fOPrn;XPPO;>?96}txAp*4vd6=R6Qa*Y6Ly6gJMg~hgC133$CHQI<^E1beJRobUYH$Np=kI9!*N3jy>l(>&}qpaawf8>lgId!^VMdK&1tX)XBmiu_<%PAqcC!0H{R;_!eIsN1dCd3o8p!fA{3jb!z0V%DzJ8qDhE2a}K?`uun7VJXZWN<cLY~CVBPE5v%clFV^_)`Ah^+gQC-It^<M-aYhZP(Ao{Zcs}(DiS;nTM<VMMwO+9l-)mhA4Koj)BQbXv$M+gIM3M}eUA%o${?}`Fj1&Jt6x=hf&(FJi@4&m~W4^E&+?!^@i&3THwU^m+yi7FRnU1<3e>*~fPoMIj$%qr`@bQ73M6DLu5;re4y=EC79b}SDjUBPdrdIt4Y0jr_THP2o@WlFZ#~;X=NiPn0&?ZM&D)Pc)_UZQtOhzP{R)qmTHS{=9k`DvaEQM670W~;+JvkXwL3c+YL26DzXko+i2|OAmw_kX$Ol}wL7C8I%)=Lw1OfpH63zL`ow?V#_GC;Bv%g}*)y{x;sO+9-oNC`vxLfwlBcqBa+H%V{IafAoGL{pupzlZZ=GN8z9AcABvfV>~4qhW2zEA3kGSLYFNq$^r1xFm5@wEJ>*b>Rt4J2H2AyuaM=1a?Y~k{_3CB`F8)Mz=`U!QYa2%P~O(0aoUu$jp`hu8S=vTJOs*MDWeNyZ>~Wh5IMQFMYcqn+j2V-3D?10fSuEN-k28nXmsh$sKL9G+@yIc{)-f){u}EMWe7n<Vtm)_06PDu@hpHNYODS#VWz11MzANes79B4E0;<@B#KRk#L-;1qr7WbR0w{cUIEP^$W)IaG)-9Udd*uT<E-}71zj~g(u%FmDiqc=FeEj+XFv=As<#O5?Ym!BdwIAGNlq?u)WfimK6jfTe1>pTjPjC@<&<147;P1SEK5)W!!1*on$`XuTJ<YFhtf%Jdr8=h72U&hjJPS8p}n#ujV=AW39;T7aogE_WjuWlJD&W;!^rFN&Dxr;^wt{Ysau3`aty7i({gROYBPJWi49snU{JL3uq-N8!Z!=H#yCEr$d@`_ezEp2^x7^th_X7CGkPn!AWxIdg<c|5fXj0jwF_%p*)}O;6J9@9&hG9<=bu>Faa1p7^6D)QncZz;j*GLezb}!wnKVl13l=+cMU<Af0CNgPN`pT^gX|J*W~Y*su<7YnX}<(o+<R3DHsR{%K&Q+mSB-0WQrX5C=*5tU3`6^g0}#Y%pHt5UF%x_Np@bQbV<t~ebm6(Sl;)k@wR%h!3+z#-m53uv9g}dX!B$f;GU85T0L39;W@w3Cx7G0KH3WZ?91LgnBVxakKW5~eAxq_K0dA;>bwIqKy=AW*N36bbt<%(8dxjSm=U-s9cqJHZ6WbFl&N#<W~~XfUmNPY<BI|Q(pNdoJ0MRynim+NLnnG{$M?L>=|Q<0&goLe{e7>qZ)1(*&|A8Ff8a;mK7KtPMw;Q2%nE<oy~TKL{rdO=+kb3FK@ep}WbPwBS7#64<F(1{w#k3u=-yAxA9=d>Vc&Fh?~lFb>+VNQegr2`wiez%7`|@Rq5~8Q&(EhmAaYxz-w(_$Myzz4UVot(Z?iK`@;!GqwOh&6ImU2T-*I^*_HSdHr~8S^d%G_WF0Wfb5qCvtRSz<k99FlcfB||`Jyc999S2Vtf{ZK5AGFRosBPkpIQ$dO@u=aoPyx9kJFwxoV0TjTkfe2SS|tI=%*v~ht)v5j305wHx$Qu4ZM3;$(aMA}HJEzd<E%)CB0TLk;wzvzirRZn@YsgBl%09X+{6EhoC$fPS^@v^!UXhJz+5n-mb^~_{<`Hjg>AKkAMQjkL5?>Gd`@S_$5yHI&}mG%v#C8h;*Wmp{=>zM-9GkkW2LiY-Ncv&dRUSv06zm8EbW91m`NhacCOl*{&b|vjqUo^B9l4U9~G{b+(TIn_<v+1aM-%T%uO$3gEwq3?!YJBtnQt6FIJXXOJI7R__X?uX-VzFt=hxw>f^a&UOgtarE+%laNf^1Qbp<h#1FZs^ApnFdaK8%;SasleXWPL`gt_C-z}JVx&}$WCt>PzS7S?&3-U1GZ*i44`aU1J(d0gm49Rbu`NH55bvV1kgf7t7eN1eBZcU`<+{<4Iq%ch7=}c;@NUB)Z(_7?~!XDiS(n}A<)_FW0MZoow*OCKKEjeDBRoH%;t<VXj7$meSCYX2m076xtqPtId#P=?uuDs)VhN&al_X=b=9XJcP&dcdYHa8t|k0XcMRLhj3?K{nP9TRLPPmRQROendMdD$_X^iTQ5p}Lt+|JI25t&jL%)BlB&c(ZzTCovr5L%Wj*hU3}OcPBBG0ZX_!iM?#V9d~?D9m%^)b&h6P&g7jpNimDG4@!dbA+mS6FVxdFH$Ka<ciQm0L}dmd>t0dMh2+!5G_9gObMwOTT)APU@KRaUG{R%M>oUP*vlL)=npj9(R-9enIC9z?ED@T!1D~Vs(2*$IkXgF5mlo`<6BY&cz`|ZSvW1dAGwds<wJ=I2Q6I7^>Nehx0ZRt3I#Xbm`}9y5e?GBjz`QBIycEY}Hyo&QkMz;fHxbM09q~(m4CT=%j@@u|hogNQ7-?&AtW<-&ttKc=j=fSj+tTxMrR7G*P{OZ0(qyRxHj|rpr8JiQ4&GlU4^j&qYyF4(tVH#$yFs|-pr$a2Y`JRTl33(~V1$??kdYUyVj+9WSxYBJ<cx3frKH&}Q4swrdWbX4yU;_F`(?i~QIMq=XZd8Ju#@!NBQnRx(EM2D?$M&f+`^m9@NDj88vj&^pHmo_Al=03(k4mH^GQ)JM>j8k&;11B0=dHna!;?V8L;m;6IYnwyeH=nA9xe~Nm=O`De$8RSn3}*-+5w<|K|G5D@b7%Qr-gPj(uU^d028yUvAex3mwNrVmnW}{89GV=3~2$Z0m7e*1+&s#CDzd-BzaF9@|W&EGfC#P00r%h)IUSkWvj)uv|)S2$D-hY?icEM%UP21gKwD!c59UEuy@LNbtzYgmjbJMI4lG;%|w@Jeb`b<8Km99czA_vl$t>+uxm-ewrTm{?6f|zXs=(aAAV(ve%sV@4$eN1U#)#4un52Es}IivW)qVn56Hh0Zo=X9ul)t2G!vm(3=2fM=MyaeJLp34!a*7JjP%`6%$D|IbYF_p^!*PCg-t8w5ZX<y&Mc2Cy9KWZof_ZcJhchYgzh*R1Vym*nW~Ljc42{6DerBiK7q(pjWSu6pB!+R2;;gBe^33q-%jd*erl+RMH&;xZp2AJpUMC)_i3=H45zS0&J?1E23T*4Y|-j0=O%po}8H(4p%voCIa|N1+TQ#C9)nglm!v>C4kQHDF|1!Gor3_kSK?3Kz9Q?fdq*DW`*pRtUb+@{+V_f@bvlIJL+i=C2<Cc))p;rLc_OFoNkdm1Og{hI^|ZZJ|5Bz6zZX+Gmhl3F0?*Y=ef=ey%o<}%$;aRz+9o&PdkRi4%R{Ab{q(g*rU`}cfbK2bjt}3TcN*^UrEJzE}1Tv7M~DTMivkdskl}$zoDziV02_bguB#r<GdY)IAz#6v07(Lj&$J;J9>){%0i@buE_Dcxd9%?1ws?3z~D$RHvs3=5f@ll3-ZZZG%CXOoqOL(Xyt@9gs_eHaE3mx68x1t3SpzS!jF{Uju6K`AE6uxVF!OkUJu#Es+9+wlde&XV_oI(B-1wYT8+Ai=~!ZZmjfk1sBIAIjbDvv64})yB^#Hb_|rU?mfur`t?#1Gu*vX$tDkYZpnA#p^*R!rQ4<X!DpCn;Io9zEFVtPP>cmQD$#V*Pe<YewPDpGUB_sOI^U+1O0;B{<BmpMN-3%Lf-b9^G+bupGm!{v;Vo;jv-aIZa^=LX*bwel*$GYSCnZ|tUSd*5+O?z=s4-yXMbZ3Ork{Wa1T170Igrtrmd`(!ka=}A;dWSFS5Id7w32`B#2xwp}Atug_pf|xU&sYLciuo@8&cUM@1rbWD{7$wr0#lH0M6G{*I;00yVdYMy!hTG`$}A(r2zYT@fQz_Ma=4P-3<jaK;FaAacLcAHww`;g&(`fnJ=XA;Q^>M8Da4GNmbBm-boJ8}yuwfO1etxsbBn#rDuBZ^8HZ>A8|TBXy}-tpPd7@(5bdc8)-1U&!VD*@Im{&VSr!(8(bok8IBXoc2N7W0?GCsnBxg9r;HG(MYN~BmE{b+uM^ZavsdkyWg;NXg#HyTjNTd`Y5Jp)dGd_QQUS6qaQnv4B>(SoCsn}b#p8cxB4`+?>!}BWGFXFtFHK#k%-<(cNdEHfGH5#WgStx5<d5&oUFz)<vnDS|iv=jeO%xj8;zc;hnU!PKr9m!a2aUzSq6gIYXU{keBrJLz4D+Pz_+Z#nPJXqeJw9S%aww)Rz4j49E5-nXBo&waE1${_ypMHmcJmE&UU)pqNVDv@C>$0;6&hf|;SCT~C3<t^PLP)oOJfL1Mk9;yDXt=l%+S)eBnLyODJlI}fO9)fCVup&o!;}c_w5>&IWzt%@<so#N2ISk)NW}(%a@9hB8<*RVE=EW+EF#(VP$!z1j6*MVCU*$W92!lRK&oYl3naIu5$_W?Mmy~z7#F~0f;-X}1g?%GT9e7mpUQNKga{<wC1DnlosH87z6KYF2-QIpNxn<!fE&P3s;n{wY`Q%@*p_4%7O)lpqXIob^jv4Ck;W-x9x{H4&d(GTm$OujDN~|c3W0LbX1q!((WJb428tG7euyMhvlq4U#fXHWg|#=LOX*CR0Y(wCC9JRI++<=g?jfxP-imP=Cj<(nr1WFM=7N%!JWr^1X?bk+DlHLwm?|Ea93^-f7V}6eLxQ<unCmU2m0jSulV=djJEE3f0Mg=&E&0q%M(k`|t=7)mq<#zPUk5|41db!Uh`78=q;vBQ8pDPyR3%igrIMk5+nK41T%uxu<B_T4wUrwt^*lTeauv?+2X$`jnJSTJmeGQUA`xM>wzf1AA}8s0BqI35V7zWz?PBToNQ%dEfZRsqGGCJM6mdT#Vln0{ErIh~J+p&k#(YCdOAr<zW)UKx8zP&P;1}_Jo$ndwb$z2^<vTJ#9Rd=Z?gy8ejWo_5tH(-wF!Ah;n7FiRN$aRgT!)UOk7(7O#>8g=^?s7$9b@M8?8)&-gcM=gA}ufoB7ZjQh-DC6=ALR&7dh~w@bTuRLQexQ0MFhCaNn}<BqkHETp9SFw+bcZVLg`KoZ<wd7!GN*OvDJJf0XJ3zl!O}=`_P`n(5{g84W4S;{^O<H<$6fpQS#zyq?q<fr(3V$8EI|w?+aZ!H4&rrAkr{Z6YuGsV-@V5MnMCF8J9}C1UIlgNuZ5#w2ZyMLnE<4Fgrx2yb}@1fhX~bjzh%p1C3r<{IZEfkiN8F$(M^odMZ@GmF<)?7!Q^{<MqR6C##xYr%`Tf!Z;h!YTSnJWb}dNF}J3aKFAoE1D~>^U)V)qLkH4TODJ`GZJ^+B8!Rg6tvM%^262BE2Stp&;{cEIhgZL2GA;F+U{MRZ<wyU4xq$nH+z)`ANe9u(BTWy*Yvr$cA*j@OdzwhYVgmtyPFw}#1D%MCfx#GA9waKd|VlZQi>X;;BnU$4La)@E$UQlC33mPuStxMHg`b(rWNVjY3o>}zHw8<ZmuzTjWvjmPTPX`WRUT<8@EX#Pf>CN)K4m1DxJxKW^X}(E74$}*E7)odZ7{6fn^dQMz-!DvVT$YBC+d$I=gWmJD!sT$rC>%9FA|%pzJl|Q=8P1Gs((;lrQOnWEy~sGL;Lc+=L{j-GCgODi*B|-wU{)6ZhCsiKcW5|Kpy)Il`0-OXWV&?FIg{z@aKldZ_jX!;ZJG0#f_P6rE|%#UCnn88Ob1m|B*5vMz4NDgtC_W+KC?qT9`EGtkt58UNx1kR6j1HUf9}(XvFO?g_xyyzrn;ML*9!anllD{FbQ0Do>!FP>n>-EbW3R9q~kU%On^oF+1`Z8L^03pzh+z7^C^)5x|hU6(O48;bM+OGzCII9@#^yPU~z+B;|bxE%-2FILAPDcoJb@xDy~Au^%A8miLCcrFj+-&{8Yz&e?gc=yPj{xSQ+FPDD4~-B59Xe+@X`mauBq+;j!kQJ-2%ugBCy<E(36Vl*LfjG0dsKw}BV^rKXT7~x=IpSU!F0&+IZxPTh$z@;^^8U|G}5N`+cW2r02;*cKr0L_FaHKk=UiQmTW8B(p`Dg;83P!(be8B$G$B@%(hyeLxLBx4NmQ%MWu@L<S;O|tY0Hed6m>2HvqIQV$m4f4}5Ui4+aD+}@;`>o%AAIBR!%z=@}3_eRrj{qQ@T6~2Y0Eq1>cCzH>BufoTET-)h;|;+$ggnM$<FM%)OuYACMOFGRtS%YU*1;y5t%IXtR+!98P^66rBGpdP)R)Ja&ORdcmVq*&pc9w8qI4i{haXXUkqu}HIX;mJZUR;s8Ck0MD+U@Df-lj3Q6ZW0Jwa<{wr#Sdn*Z~W+NLp(j$4FE@~LQPt7u7<(|%WNgO)CkYx)I)QnuScqaX_`Z;8Gla|O$p6<ZU16s*bb493+BK$;9)^&y5E#pk#a5=CH)+nVpgU!|VdKy@?USI|+uS}7gY7;$h%OnWs=uif?hUWeF7irb|FJ>DucV$C#vq~ndD$9Xe*jx^J`ak%Rpr+tAroVLty2W0N*oM{e}LRbnL#(b#+Z7R4=8S(s~12`QBTv)Y^eDP*@r~z55y{-5z-7j2{a3R<*4e((`$if?=F|gG_ZyG{~kRfvwQRS&(lS)?M%~`taJd4Z7$C<|plO~QS>lQ*MN<lrz)Bt}oXHJ#?_6datrV!<PIs6=|4l0naa>UPv;;<+}91PI<D_E-GiuJ(?+GnhfAg$J|ax};T<|W|lyD76{yg~a+*Mr(DyE$Whg|yI&^+gPHx>y7wAq|vAU1J^zT~zQ_AsU-)g^iAWU}N|r16q@lx8f3jT8Sk>7#7pI?bb-D*n&13HXR&tFy(;i;5wizfa*jn*+iCFw?hUl0hC$AhoI2Ove>4MR&A#1QAQ@n2piGlLH1t7$j0KaG!|KO7i}AXiiZQspef+x5F5S%J^K3K&o_W+1fSb2;!5`johx#7fv6ku2+%t=HNe7(LeswKU{lu#8egtEJF2ZcPp<jvW>%-CW;K>LA$0v|U|=$fNDE0lmO?+(S#`Q^JzRL$!$UW-Iz2I~W49o9v$iE%qYC95;;7-cK;b8Av0R?W!2=h@ET5RwV8Q_@R;yH!xmT$8cg9+V3F|RfOIcEkaUJoAU5#;IacpE~u-F&6HDgjnG69nCIb7DLzn~iVnW>0Y0zgS}L|1}h*kF~<Cfu>E8bNkWDUyad+#xwT!PmAbjq4?kCNDYpgpuOVr^LiS>FBqmvYkl`X-VS!1WIs1bdMz6Q}<VY2vZ)kr$Q^u^q=;F`Z^P+iPmfY*N|w|#|F#_B+@CN46?V74l5dyO;NukaXuI78vo4MBy$(X_(WBt=_0I!b<}>@_+T6>rYreBA}5*dVGa#oQYCHU9}=hnhjjR7oK35Fjzm*{AY|I3WUF}wAzG+8lI}y3Q!ZlZ`<RR-atMxfU>RSC2HB1joE_EKm2_<m!(gJFl$4Y9qM}8LGdx<t{s9tOX@QZ-HFP{8LutaNEw1OVx7fqGGm!OoCDjI;56t7q)9g=QfWa;_wUu>Krw4lA(JKfPTM_t?Re+&<IiRQB#FfJa296EC<#3p+ecLcmu}na&N_LY4yQuG^{z!+DY)jUtq9Zl5734hD^4a;8K+si}H^GZvXpeImsf}ybh~;$Sq&$sOS&xYbBHc;=W6L<xEM>1^;jOF)*U?Mkq7c=Q-&&7?z)Cz5>m4*A0t6Kg?xB#}i(tI5HqAmn;<4`GvQJt1>ji<|(#|!=79+_y9aB3fG76+m8rAxZf}=v$CsLene(MsELZc)JN-vTD1i|{;jp$E1;|#A>%mu@r|1!J^*zhtq4kGdKjwQU>4_cUChgZo#?C&@fg!M(M#%ut3yVN7`LwZ!#vO`QL!^DUI09a`!_)va?pO`^vV*(yQ?ClMQV$*RT5CSATm}EA_brT4nNUKHVP~T|?1grO;VVVw*4g^sWoO#M`E}PPTK=oA37&}y|wQk1Uh>6Or@?pe8Wsb?*v9b~Tgh;~v6fKiu*OYuDHv{4x%lZn5O1jRxIEBF=_E8g+$YY&l$Ki~(jT?(8L(ds0VN+(LqOxIzF-sGP4c(|_-8UkrVq(F5;oPtN3<KJL7U?r4ooex;FXBP^vS{3BRQH<D!cfsEAqPj`V%BTOcQTtJj^e?)vuIA?ubstwiR;4#$>S}L&SG@o-<-v|8YlfUB}OXVL&8CoG!+W5Ow<IBd_cz+Y9gS9C~E*g#(x^okGq4J>LJTzYj+@NNS$m=;tu45T#Xzoe#Z#`f?#1;qQ;yR<n0VP#P9<DRs1NSGn!T_<~X3;-=e%=MHxg6U_&Y3wepb-r09>9acfwq8d5J}m;s)HOxz&%xJlf6a_n3~$9AA@9Tt^yw=|GBqDNeb_yvTjBpXMgS5L`Gfw=@ovd$?m2^13m5ooBi_=vN1b%Kd*Q%2ZwR_IB|DJqA87)OGGgA)(Pf({iilmI7H_H3tXR>^jAZ!bk^mJ!|KWQ2f#!QFzR%IbQOxm(n304rq|44v1#)zsATkl#GVjAW{4XlFubje)WlXlSkY5(7nw!#`!}%n?P$RIJl)-e0j4w6|*UsVxS|js?0Kx-ABZ#Sn3+J+4Tx0*IrX-+gT!T4ox4@ZK3CTeqpLGlr!^VGQu_PoNAhe%}Rww|DeB;f}Y?7}==MZk;hK$c=M}upq*o!%W1*we`kXU4W-;C4{4YC*c?C0L(R^^uTN;P{J1FkWa50i%SjS=9Ii{?H6)ZK?FdU*yi|njT{t400C)oD)>dkg6-XGLrQ_5belaLB>wg?f*ZkTt0Q!{6O87yPuE^daOXEA4N)HWP18jawgB@V(qd0Lp}e!-GbeWIKRdS@PaynqyZx(D;2lDbsL}I-adVBVA+HG)YuYBqbnQ?&E%{f4nP*7NQ{vU(RxzmG5mF<-5ZM#FaajS59KQ5oP7|px0W$qoL?e$Ds0@)W-FvhXVF+UF^qh<ft>0PwaSXDPq%?GDY^1+rl>xxk)h6MpNl6k=d(g{6Til869>o~VrCTvZ`vJb)jM)BOjM2*u&<@r!?NB(`oKxf2J*lrM&=j4VzVPOw0IA$B^aiV7@2wweUm~C<j(fCZgY7kNy#2u{ckpysm3@aiKV3Xs+0ZZn2AYIgCOZVJ;HZq=N)eW{){d#V657U}ek8OJvvkwr{E=aBu7`&;9678T#_CLH_h#5=OK8guk<kyO7%3OdX((wM?Mg>RgA!pT_{$HZ>xd=+gxPvN9e$ujvrx2*M*`u}eLWi;gY{QDk?FavFNhY=LP(n(eP${!!pXzx^cg<oZ~}o;5J_?Xj;Le;7U&G(P_A}nK0oh`2*U89N;0%-G?VqDN-89)Bd%Yuu80kjdKQ;I?~91JqNO`%lYoO9^{|6BNzN5uJ+2?$15F9eUT`-o@>*(e;IKxco3}_GGtlsELFGwmHqvsl8sS7=f$2aczQ;@n`8-S))y~q)&3zAfc#X&~o;jU)a$vc<hj91?l2J*cP-he-0rN}*j0VGp_W{C+%9}diHFa3wIzcR9k9W*u9#0>752lK0nR_>izz@Zz-KH{B&OmBAvQCr82V~N+BiARtFPm_Ss#TiBt#dk~dmG&>S6R12*lp)OkWI}PyqdufUl0V{X%5_%)j0z~4c8IAJ@df2Fp6a~CqQMJE}UK7tXA>&=_@jFr$yEJ+Tm@~PyQ-(g%Z7@8NC=d>JVB#d4Se9bD<xl7ztP@K{?X9or<iol;`FtaKG~a!3J9he#8i1-leXPw16{&X&KUJE#_S)v5s&{>XwK{epz4&`~s10Z&-0Ulgm(r#M1A4$q%#=M`$GzC%A6=2(8HVFcOJGNi&f(X$(xhy>V~!OA&@~*IFL=eeQ#SqTXX#Hr{2#ph!O9K9Cc-=|O*3R<x|d+Z=GF6Lp=qIu>26lbHInr|fK719^g2ZP0$)FxSp{c>w0gchmdOGXO=cJeC^4POsFkZKZWzY)0XAZDsW&0dY_8WF7j>a5z^*?tz0oRoOs_;yMBwA(n#_oBJzq0U-wo@N0iTu|R3i4UE{WxvBM1Y!A(c$~*ZI0%F-t(3UTeZGxrR5aL!Z0Z3;0eYveK`7vKo;D;tAx93YLq4#2LH*eHEi)Au<<ZLaVW(GA5j16^|rZ)&JMgp5OH*KU#8k6J>S$%hw<friyMRgK`Ge*;``O`6QBXdY3oi0&m0L`+oRuDQx;`T(t(W`{eI!qD}B;i(C=ToA-p`?2mIi1?@+KWNmDKZ%)|5qnaa3bge0x*{ghB+luQ$MRveDMj*sIF%4ZF|Gu9wT~;+mRcUvJ2Q)SCv9ELZiJNju-}{AyV`YsdP({W7d+<YiYx>EqqtMBFr2n_cqQi$UD!vV}JO>E35i05)yWAZWG%WFA(Bz$1jTYyEvd^P+thl{r2cqt#_6zkv-&=kSEfDR4a=rR5OCFB2?vQWev$9l~!^ICZORoXVX?;I8yy_keHDFBYRkk2@8#gOChr?5<!v%#3LUN$yornz>l*rLqQ*b?3NxTVL_4t+=4#c8^X<Yg9u|K-|B~V-YJa8;Fck_%W+ml?k|u9OZu-23<<7;6b<F;5~;<KCjI13f>Yk=EgOJJ&|0#MJSq9cZCf}%rlo(>y02aX7o>;PYamfb>21f0%aRPs3BHuUHP-1WkV%PFKXAATa3-=-uq6)SMuJKUjI5kF#6j;fOJ-le2$Ll$%4|EM$)BmiK|C^RXTO6HqV<3*UNdn&fu~+N06LAjw}ddtYz*)dR_YrEfbXR$HxcqJ52Y5ERHM|Q5Z{8z8@9Gvys^;{fvD*cf5IB2)}QDT^hFM{=yKcY2HKsa7KtcC<W{Ekq}0MtHn&m>{CdOBfY6T?0=c4iX*)X)gom$-ia^{pdN))5nV0^}x8rzYJbY0{<ojTMq&|#}<ki10Rz@iyMik+}_eu%LGtYXS-N_!Mgp{HhW8B-NgtB!e{kutwS)S;vbc4##@B}ab>De7HpxcP6WRMW9?#wqY?XXQ4t)Yf;hYT2mqHK@>EoZR{0Vbb6@K*n}$IOrFy>BtFa5J*&x(YaRH*Urf9Spx6>dIhLD@#|7vux<BF?@xAJ=hwdb?Ds~m=?B1d{9YUY*~Q5mZli>?|WZtvvmx1SDBbI0-sMn8y*}Ij^)LBf2M)Q$ZP?E!C`c@4^bPQ_gJ_lEKa~YIkq$*Kxu`F%?6(WFDIQ(*4X-)8d?ha6iE?EnMs`ztv6`ln!%0zs+cvtVR|0I`%78P&*PH9kyk}x2KTSeH1lF;xF<&>1!F$H9T8Bd6d+@jQ&df&D{bu?7t6=pP6QEb^LRJ@&TbTK5*87BOEQM`N&I*fPTLAt*A`X^0^x3LMn48R$QL10s}nLQGyU=o1C>D{jh&CS`WWb74weoe+<%wjc_4|8TMDd$k^?$=MFSGL_JO+=t;>DK--?$fzZjlNVP7}S`(kD_uFm`J8ptY&w`yN5sF}#^40{oEPsY1hjXmaF>P(<E`eH|_;Ub|M0ge%l0|^Q<1-TmPbKj!Qgh9_iCr<pcJ@arZfCtz{zwhaxVVqUZtAowm#55)V*CwpWx4sUEaX@s`b|@M&;bna=VF2sy2i3%-zFXUzuo+74`5}~^3=x%Xp>&MkUWe)h_)MaT2-Ce3iSgG+dT|etbpA;&^%hA_#L=WtEXGo)gqCb`={r8SNx^qd;(6?XJ&6|yFQ-6#Rv<NCx8rr2;gvJ+mc&cuYu}Q1()QRXm1`i=W6cqsd6tWV?NjG5J|)2%6xMHhk2`->d)C?9e6rtg)26mvuzN>#g0?+;%uRb^qRXf48IB@WyW)Lt9b4$fkxHRAbuio$1uCO!$1N>*P{$rb&1^-dEnGI%wXqd&V#-!=@WL5<A)E4>{84r5gO1jaWFr%MkY{|$9EfQFId%pyf3dLMx}Oi|ae$>bR;vm9nLZFy68;XyyI%vN;|(k5jgexFaITdCH5V(zIV%NVw@<i95TVd6AuZ%?7q-^MyhS<pA^`&*Z$$#dbbdn3SYDYn>i#Joz|&~m0iz;74m{Wh3@40ACPpwkj7~gYAsEWK{@~2F@RI((CUJ|_O-vXi^@IZ8C7zhDWYpE1ln$87kn8|w+@!o{^@sx-R14a`hJ!@Nuu$azEJjBj$ycbMKeG5JToY&HM?l+G6o#icR3|tSuEt1Lpn1UQp>`YC7?4V=F;D`k^!4R9#KmYfyCvh9xUsZy!z)xrkw_o6sn5~#N(p=~!hTMy9dxI=c@k?Q$|-MN)L_3L)`o-ANEe;kz`JL>_+YxQx*&Jnymy%{0K9tC>cU*PIeiDyh0GLCwQyJve|n4QA{eF@2YiM+j(Ab}8f{g~`HLeS^+Ul9(kOB6fOJ?>m2gA28!Gg2`jDybl<ELBB_%E~N+ef$cR|jNJZL@G`A7vhnj%mt38mssTta|lu_>UPnSo}%j(cXW2*OAnQoiKVJ5)k+IshaM_23=_eo{YMNr_z!yTcr=?Q+=ll0;)75@Rqd7jGp6d;I3H@VA*1I|2(N9xUH50t;~Z8|6?U*iCne(q=93Qd#k;yWK61`PkiVBM!ZF5O((#!tU8aOJ~%Rm2qi}nm7E>LZWt~0{gBD5`j7vg@UBi9%yg+$%eg<gnh?&fRPAfV5$5b>`@bTYfO(!Kb6twZx}KZ{zP*F!)eG^bQ5t26R>1GIY!C{O54G(12)XICu6?`m21o*1^csFsZ)=G4V<KMw2C>hz`9gY^77j%K3ZuT>EFq2YdRqj$7r90e<0un@_iwvcE0rhtSML})FA!(Ao_z#f(JSqZQckRhrLL{5i&I-o!;&4CuIs0$D69ya~Uf*q=6W4eUzen(25YN+~Mmky*+ofRg9}yR}`&E&L|n3n{`Ft|7DqVSXs%{VOw=%Gla}{mST$-7zFq#CrYLlan93PPLwGNH`62#HA#lmj6i25=-HPCDx?=+GLn+I>NxKgV1vXOohWF*Lu%SmTFGCn4^F`|NswNE$;eG=%0_E=0XDQq1Z9flGyoWY&0V@EpQ7?$JhKpC0^?Gf@wUEK?n2Wf3ihkDTa39)s`HglZ7?@eXc?#u996Y%Rl7tODnQ>*SQ}&A4cbwj3eNjpUWwK7%ks)AvSH9&cfR3XUda~xs=V^5rP;Ypp3&31ti=F7O}!N@ME#B3_@HEYq^EgNi2>dYi#!?mr@P%m9|z4mrc*K+NqcBG2|rqHaM<Eb1$e}c&WT&>YaJbTl{8N{u<<_`ZidH^$_iAZG6(mJxaHddqMzbwKz|%;Gbp)wasSQK>Y2p(rhw?juo^jjb1vXpUA_KU1!Z?a{;jt((Unzf{2@Broms_XJ8rVoBHl>HYS@o6HIUZYCsKzc8@euC2}b<tYVeyQ!Pudu)4$0SBNnAa?D#;J)b4dlH{7{^IFgQvUJ@)9rE|ZBCU4X~6q<lN0b@hx;8^;;Q|AqtYXqc}<-19f4GQz3$tD_HF?(RMLKxQjtvLp?S`qj;!e}pd&}7%6(+4!!#0v}Lz!U`&B<$AR_72f4H%E0OIM47mY9SM21gXCyL<nwDx&=@dK1VBCYQ*AaiIiJk@sRRd<MwnBY3?9-pK<#z{0FFQk-y{|$zF6n9q#78|Bi#@g6c9jKM3a=$OM)P>&9#_dBe)cFSnQqzvQmWz{DOu{R+CjQ%_BD0a$`bFqC_==zz2iX06mcIkiCe(O+J`f$=_jhW*gPes5d$O%MCMkI}PE2d|84(>(;Ih#q<Wv@z1N<_0hAYXUdUVgP0cr>D)1&SsI%S>sX1-EtG>{O<s-(GKJ27WtYi-csJI!wQ4<TThL@Zugk{)&b;?`#r`hGyB(8|3Y{BAK3jnMe&JV_F!(CB{wH}IYTsrx4+~tF7$Fg`DZ~dL#JW28i%w$(aU!6DX`fHkp{Y^o$Uq)v*~RZvRX6>y+)6eV$gO+-6wPd6pKRAOQLb1n_31NRD`TA)>nsZ7r6rIEC1!Y`RmRaT7Yr)(V~x|=yB3uO^-{S#pj(V&+JLq$1;E7^VXDY0oyNU!u<y8B+03xQ)V5~Ol=>7{tDj&Urw}Y9=AhVk8qnryk&sxy#9)h3Sz-TI|0{T)Jk-C1bv`h7&GTnLMj;lh*oVde=bTsf%<<}bb5%T`1eJp{R}YG^KQPzkU!^M2WKY{V8r`A&XSB#RCA5}Er|RX0lTykfo5}nP+Jo_lgq8?<VT{D^I{>O7i}@$mz4y-bn+?=S_x0vZ@UlDQ?QQg0lL{Z`u)sQ^f#))v-6&Hl7_1n2k+=FW2uY50#zOxbCpqeE78c=YG&xOD<nH8<JbWWClKS`yPhs!^*?BPIxvcpMD|S3(Miu<oZd>%0f_U{O}k*yqf}rd=qQ+uG*l|>%>-SsvNt2ayr;MCIj@J{wRIm_g4dLPQwk1_0j09E*eUr%lItG4j<5z^!E3D~<^2shjSL<9QgLN5q)~o+*32b{-bZS5B+9M*65bsUwRlv!N^8OFCY8)Tz|uEwi8JS?kJ{^5f_xB=5;L=OdmR~mtT24R%Z7E9Z-<};t27t^7~%;OtOefU;-)VA?PJ~;`hahKF>kueT<C<Em~SH&jA1T|DpINV>Ab-`gfr53aUK4u+3BhL@-Mrc?ro<Q0wrn{&l)KMu!KBVpb!T~jTDL;l@Bo*b-Rc=z&KJ{Yl%r(-mst+$!h|$qHhJ5aa_(+W=(Q4b0&`pJ?cFY7_4TT#d>g|h?{|gy%pcv^_P~_A7ll$VZ&A`KN<$USAUtT>c_OU+gHMe|Dv#eX}$2rh5c9M&ND>f_rlP4PzfIpu4+qnsSU~d1d{lj<j!1eEMk^I0`v4H`jIPdTcY$%H73WClA{1FX{8$Tlmua+p+ab{X?3Yiu28<^;tk&OifRlbG<<`DA9l$N0A8f*0_T-w)*2;!NVote;c{RsLO8u48DcDzwpB}F75<!F7>|P$5OxF=QUSO1!5gx{E^o*J%&-!{8XT?eoxyuE02&rUC*Ku{b#&smZ{E<-KK@MX@swF`XGSu`R-gAxUy_R>hPCt=YW-@&b5!dc{1<;L$a`NoF#b}I%N#s2-(|6jA2RBO3Z%x$T3^W7mL*RtPwNe<HI9S<n)^-n9OJ&ssCR?HggkOR+Dce}2z4dW3tAldi6kTODdkzjxEN5tz;+~b3(V^{>=;Y9O{Dk(o}?#+A1FhP$R~>{8HJ;+DiU{%s?ESLJ>j8@Yi2u3)_|#n8pas2izQkpo5SHvRyB#}u&N+XF3{o*{=OS^z)nVi5c;XH8sOw&4&3PfdGBb^Z%tj}&u!Hl{L|Tpxm;huBYF0dTKKO?!n|SkdRPyUH2BPup1Yk+V_zAtxv*B=^`?E^2+ljhPK8^XI9=%WS0dCJ*e1h1uObxKxK5Dqc2{G{rdEs&!?zrEJK;<(L@4w}1cY7NM5r-nSOqQl{$ylw(7E*;dy@Y%Jl1)~<9`Fl>V3wr(g}U4Mgj--uLX%diS^J)l3+fxxfI95@+9(>E)Wz+8!|V|B*;hcAEYz*2uC2oD0gpNrIO(+9{6@&<3T{&==ws*gCBLn*bg|!oo)9uR0R-IqN!P*+0?ii3=ag37T)_6f#bz+uvrYx2pr3=2^?2^pw$~#M*bThJ?ShX^tfaJF&MyG09e{6ob+YE@%RHDW4xa)k@Tq8Ko;!+`UW&XFpCZ;Oz_URy(?BbW5ydqsk9HE|3*4b%5`Z^=nm|EU;AwtWC{@Dd)R+y^XM`;Y5NT|aFox~r&h500wL;2kKkDE{2Bgy@`;se5g<6)m=#&Pd{4_*kwh{;KK#bzY<l!z&@^&z!O4g8wBeU^uYrUCqa>8}i=e4I0Xl~ecxktW2gez@=)mz_KcE8-D?{HbzFOG8bNP@B{6$};X$?|a@SM}Cb3+{lVQSA}1Jho$P6IDFt$<-Pcy#-UoLn*(qw<DQBRF?5;q`F!EjDrs@;Jj1L8@9W8455^2{QDS+RhNykr5^US3v>-+qW59Hj@$XEqo%Rs|RneS(uU#eaYaI1tXs(gxF$5Z}f3WSFz}Zj87Ma*qS1~*T;$c&K0^0E63=d87vkGKpj47H3T#w41DwKCEs@HQwj~EwPZ-6r}<;6A?*BawsBb_G%;L8&zd^GqW&~>aAm^>)MyO5r4A0s|8eS|ER4^7^!JDl9Yj*F%qI3a)>WjVq)`D7x1>}JzLdl_qDHAupgs~~s9b5snQ9u?%UcH#V{pLa0nHSRoh4iM88%y|39?pNQ$jIh?LaVIjAx7%7IjAp9ALF8Bg?-0gDn{9(z_x&vu3Hjj=!=6hp~FbGkRaBq4to@(v3D-4gJ-PwwXo_-k6RF1<ty@BLjI<#_h4E*^QPJa<dyPFxoO+1^t7!tW8>C46`xF<uKU_eH?mQa?)E%kmJj-ltcO~^wt)Ts83tdnzMZ-X%*1Ju9pwmXL9~b^UdV5+q&)ydm45ra3Rqw;y2r80<MCFE=&dlcoddc&Qg(yhcv*K^b`O@L#t$i9dL69{bepXelM^{3jh5=9z;L6Ir3Fb3cyj8MLzhEthkzM%#_G%f&T%T>m)`<f5J!sV0iNJl&iSl1Ni#M41GNHCVt)cpGO+#Xc8H%aXP+?B`roQ(X2&douMQ{cMbHmRk1YV-Xg#_Q~wqVxR9cQEhj<X4^|e?FS<7YO#&O3Ek%X{)+`4OtTS6I7aRl#+`BjAr}GZ|1re$Nvz1egdrb_kJ;ExNK!U8YOy4gHni=UCetff%$s0^9P4lxup4B4$oz?YxRIe>r;$RI)6nEzESkgc3V{nJiL6EyDpA>LglLyck9J*DB#v3}}UkKc0H|g&0NQ&RFw}p5Sg7htYcJz2oG|!_sytjlh9z6{g5Vi8&srrTi*s8zjX$M!=O7uK4W>=SI%mK(UjF<T88SRdy(TEvXIpF*PrcOM1VUgIR$(<4O=y`AT=wA{{AZ-Xd)7lKv%_#GiHq?F-A`g_H*LYl*bG&GjTi`_<Vwwa&ad+hXoi*m8B7IgyDmxq7SDb#&UZ1h>+I&`?53JE>52exKL~F%(BjEYeSHqa%+A#l;?hV&YT*QaY8PPP|v}F0D_N)`+)wvNOhMN7T68^5F-Mkk-P&3gN(#C`{+BACXVQ}0(l(c6ek<A)1-fF6S8mwP~+!CXcI&5Om1E>hG4V{||s930Npd*Uh7&M@(OC{Z;*(-xuU-E#o0k}V0D@-)FZoQQefi9`WUPymVPj5pjS)Si}XIpy3f=p}!S{WC^E7GS|ZX!{JVqWvaTbf(46cIl_CHEQzlPtFy23Sq7yP-WKE&`aQ?41tI;h#Vy_Yww2bmdmU;0-58&Vj02<N998uJ$g&R)^2YO5b_6vU=>M8jX+Xrj#Be+SP>kWDcmfOW(S-89-b%<^>sMc?t^G)>@0_a{Q9Jhu8(uYRyJrdcpp>UE$gK_K6S&k#nL7Wl!N)(cOVbo15BQ_u-X9_=)|<L3ESC=!*G*EbI-&qh<&vknS^<e3aa$$u0ve67DN!zkO5{r1J!RuP)UGJ3zq@x=s3reg^F-%y_>li0GuVPCji%*q(5<XIc3;m;s1{w<9YbAu0oWoydksv;!o<=bnK0!;v`#ev*|3$q&AZ<_^uW@`eM2K9Afm6ba@FU=r00Pce@BAEG}OE&iwQPdjC&uW!dAaN-NBetE<{KJTqcqZq5YUYy3XzUJVS%FTEcoVA<%ytk_5KbO{tV?)nU?5!KU{$I=QyV2Llxojy}cf4coMsGU)*X@#`%l(!3c(b;t5+=wxW0W4&c!i=K#nC%;Oe0fI=-qnNa5k4ESTJ}$=(krjddbc#p$C^OPVbhWWt=VJe^hX<YV-hQ8io*T%~I`pG}Y>(&A<c8`sAn%v?Q}QhdUU2=5u!n_2C*CrI;b;k7u@aDsT4RCdBpFe;afdbU~JXhd5wnnUY`M@^k-f3Z3dn|FiVpCdx_~m0{-D^i=c4Pit(-I`<Y1w2puyxAalFRv1Ew=;T?caDIRd?yY(eUfNNU?mp<&N}Vo^v+Voao<?+!#6@*nk*lqQWnzx~PWxjwL+EH=;ZGLn>k$ymZk((KF8sA)5=jwvoRWhI<$Uf=dB5~$YD4mlvsKUY*q$L)j}kp1p2iI}o;n!OkB1%ssYi*PU3+WCI3DXm``8SL|M#OZ%fyiVLfC%cp!S|Op<fL++mqG&5x&8s?2;Io|9ayx;%lq&1<1sLQ1JZ0avs{8=JFXEF~s-<zx~2S3^9HoJ&`U;ss1Hh<kSSyO2=;cn{?S~@J+f5GD6D|AJ4d_NA%>(dV5hV*ffT8uP=)Mk3Lvc<J&k!ZRe;<RsFryJWbkYiA(^!TQ7L3b`qQ@-de?gV6kqR$EZi+>tocXt>&#|T()M}Hm1hGNk&9MD1exhr8$DVV@!PHuiRdpbBhmNKYuvp`;X1~dHNH}s>P>c0-W_ve=tPBwfox-If5Am(`r;q^xV{L4|dY0zwV8ogJ5*emRx}GzF4b>`M~{fjRrm=KD{>ZNl!)Q+Q8?i^4}Wxl;tscUiVjvPF!I5g@;wQpU+GAvO07gMwz3REPGZSIxhn@_vm1>2BRKV&#Fv}3-@?-Bn6Tm&n{uI`$ic7YnmsFTt%=|ywTXxN-DMQ8#+SH(Vz#gOywo=W%C^4EqY=k=3kQtbQnY6h-?Gyd})I99DPR^<1mRvwl%#twclcb?1*)QSv%$L{rSgCF`a-Y3*r3N@Zzm|Vi;DzL?lS=5)?NtUiCdumMk+6ku}dVa2wzo$}alrY4JuMvGw8O=-qAXZ|6d4k0t2PES<xJv2S&Z_h3`MoEzH2b@Gd&d(0TjCYO%MxmDG`IJKx6B6Qp;D+!b%WOsY{z&Xa$EC(6NrCBKd3BX!u%;t>Iw{1(jU(lnwwcM>_kjUjirpNmTqQ}S42B9xEaLBQXZf8?hKPo{B5f(x<SltiW`fS0ps;eKhHU1xNqXpU)qao}Q-S|efb~_dv7|+#siiEWr)JZFHxiUUkZP@Wl_<#Q&cW(lr')).decode())

def _book_key(me, op, w0, w1, bd, br, used, g0, g1):
    return f"{me},{op},{w0},{w1},{bd},{br},{used},{g0},{g1}"

def _decode_book_action(act, obs):
    if act < 81:
        target = [act // 9, act % 9]
        legal_moves = obs.get("legal_moves") or []
        for mv in legal_moves:
            if mv[0] == target[0] and mv[1] == target[1]:
                return {"type": "move", "to": target}
        return None
    w_idx = act - 81
    if 0 <= w_idx < 128:
        orient = "V" if w_idx >= 64 else "H"
        rc = w_idx - 64 if w_idx >= 64 else w_idx
        r, c = divmod(rc, 8)
        legal_walls = obs.get("legal_walls")
        if legal_walls is not None:
            for w in legal_walls:
                if w.get("orientation") == orient and w.get("row") == r and w.get("col") == c:
                    return {"type": "wall", "orientation": orient, "row": r, "col": c}
            return None
        return {"type": "wall", "orientation": orient, "row": r, "col": c}
    return None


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

        # 1. Immediate 1-ply winning move check
        for mv in obs.get("legal_moves") or []:
            if mv[0] == gM:
                _note_pos(obs, me)
                LAST_INFO = {"mode": "immediate_win"}
                return {"type": "move", "to": [int(mv[0]), int(mv[1])]}

        # 2. Frontier Big Book lookup (Teacher PUCT opening book)
        book_k = _book_key(me, op, self.barr[0], self.barr[1], self.bD, self.bR, self.W, gM, gO)
        book_act = _BOOK.get(book_k)
        if book_act is not None:
            act_dict = _decode_book_action(book_act, obs)
            if act_dict is not None:
                _note_pos(obs, me)
                LAST_INFO = {"mode": "frontier_bigbook", "action": book_act}
                return act_dict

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