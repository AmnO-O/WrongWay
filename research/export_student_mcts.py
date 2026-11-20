"""Embed a trained student policy into a standalone MCTS submission.

Example:
  python research/export_student_mcts.py --student data/policy_student.json \
      --base submissions/trong_mcts_v1.py --out submissions/trong_mcts_v2.py
"""

from __future__ import annotations

import argparse
import json
import py_compile
from pathlib import Path


TEMPLATE = r'''

# <<STUDENT_POLICY_BEGIN>>
# Tiny state-action policy distilled offline from champion.pt. Runtime is
# standard-library-only; the teacher model and PyTorch are not required.
_SP_MEAN = {mean}
_SP_STD = {std}
_SP_W1 = {w1}
_SP_B1 = {b1}
_SP_W2 = {w2}
_SP_B2 = {b2}
_SP_P1_MEAN = {p1_mean}
_SP_P1_STD = {p1_std}
_SP_P1_W1 = {p1_w1}
_SP_P1_B1 = {p1_b1}
_SP_P1_W2 = {p1_w2}
_SP_P1_B2 = {p1_b2}
_SP_BLEND = {blend}
_SP_PROPOSAL_POOL = 24
_SP_P1_PROPOSAL_POOL = 30

def _student_features(st, side, goals, action, heuristic_score=0.0,
                      distances=None, wall_stats=None):
    p,op=st[side],st[1-side];wme,wop=st[2+side],st[2+(1-side)]
    bd,br,used=st[4],st[5],st[6]
    if distances is None:dme=dcalc(bd,br,p,goals[side]);dop=dcalc(bd,br,op,goals[1-side])
    else:dme,dop=distances
    pr,pc=divmod(p,9);orow,oc=divmod(op,9);rot=goals[side]==0
    cpr=8-pr if rot else pr;cor=8-orow if rot else orow
    cpc=8-pc if rot else pc;coc=8-oc if rot else oc
    f=[1.,dme/20.,dop/20.,(dop-dme)/20.,wme/10.,wop/10.,used.bit_count()/20.,
       float(abs(pr-orow)+abs(pc-oc)==1),cpr/8.,cor/8.,(cpc-4)/4.,(coc-4)/4.,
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
        wall=action-81
        if wall_stats is None:gain,harm,no,nm=wall_profile(st,side,wall,goals,(dme,dop))
        else:gain,harm,no,nm=wall_stats
        slot=wall&63;wr,wc=divmod(slot,8)
        links=sum(1 for q in NEAR[wall] if used>>q&1)
        x[8]=min(gain,8)/8.;x[9]=min(harm,8)/8.
        x[10]=max(-8,min(8,gain-harm))/8.;x[11]=min(no,20)/20.;x[12]=min(nm,20)/20.
        x[13]=(abs(wr+.5-orow)+abs(wc+.5-oc))/16.
        x[14]=(abs(wr+.5-pr)+abs(wc+.5-pc))/16.;x[15]=min(links,4)/4.
        x[16]=float(wall>=64);x[17]=float(gain>=2);x[18]=float(harm==0);x[19]=(wme-1)/10.
    return f+x

def _student_logit(st,side,goals,action,heuristic_score,distances=None,wall_stats=None):
    raw=_student_features(st,side,goals,action,heuristic_score,distances,wall_stats)
    if goals[side]==8:mean,std,w1,b1,w2,b2=_SP_P1_MEAN,_SP_P1_STD,_SP_P1_W1,_SP_P1_B1,_SP_P1_W2,_SP_P1_B2
    else:mean,std,w1,b1,w2,b2=_SP_MEAN,_SP_STD,_SP_W1,_SP_B1,_SP_W2,_SP_B2
    z=[(v-m)/s for v,m,s in zip(raw,mean,std)]
    h=[]
    for row,b in zip(w1,b1):
        v=b+sum(a*q for a,q in zip(row,z));h.append(v if v>0. else 0.)
    return b2+sum(a*q for a,q in zip(w2,h))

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

def _student_proposal_score(st,side,goals,action,distances=None,wall_stats=None):
    wall=action-81;bd,br=st[4],st[5];p,op=st[side],st[1-side]
    if distances is None:dme=dcalc(bd,br,p,goals[side]);dop=dcalc(bd,br,op,goals[1-side])
    else:dme,dop=distances
    if wall_stats is None:gain,harm,no,nm=wall_profile(st,side,wall,goals,(dme,dop))
    else:gain,harm,no,nm=wall_stats
    if no>=999 or nm>=999:return None
    value=90.*(gain-harm-1)-21.
    # P1 starts a tempo behind.  In the played-game corpus it kept 1.37 more
    # walls while losing the distance race, so a clean tempo wall must not be
    # cancelled by the generic wall-scarcity term.
    if goals[side]==8 and dme>=dop and gain>=1 and harm==0 and st[2+side]>=4:
        value+=95.+20.*min(2,dme-dop)
    if gain>=2:value+=12.
    if gain>=4:value+=min(35.,4.*(gain-3))
    if st[6]:
        links=sum(1 for q in NEAR[wall] if st[6]>>q&1)
        value+=min(16.,6.*links)
    if st[2+(1-side)]==0 and dme<=dop and gain<=1:value-=170.
    if dme<=3 and dme<=dop and gain<2:value-=90.
    return value

def _student_prefilter_walls(st,side,goals,walls):
    """Cheap geometry/path filter before wall_profile's two flood fills."""
    p,op=st[side],st[1-side];pr,pc=divmod(p,9);rr,rc=divmod(op,9);used=st[6]
    path=set(critical(st[4],st[5],p,goals[side],20))
    path.update(critical(st[4],st[5],op,goals[1-side],20))
    tactical=set(path)
    for wall in path:tactical.update(NEAR[wall])
    keep=[];fallback=[];strategic=[]
    for wall in walls:
        slot=wall&63;wr,wc=divmod(slot,8)
        # Twice-Manhattan distance from the wall-slot centre to either pawn.
        dist=min(abs(2*wr+1-2*pr)+abs(2*wc+1-2*pc),
                 abs(2*wr+1-2*rr)+abs(2*wc+1-2*rc))
        linked=used and any(used>>q&1 for q in NEAR[wall])
        if dist<=6 or wall in tactical or linked:
            tier=0 if wall in path else (1 if wall in tactical else (2 if dist<=6 else 3))
            keep.append((tier,dist,wall))
        else:fallback.append((dist,wall))
        # The Frontier teacher often builds a horizontal fence one or two
        # tempi before it intersects the current shortest path.  Reserve a
        # small P1-only quota for this class instead of scanning every wall.
        if goals[side]==8 and not (wall&64) and 1<=wr<=3:
            strategic.append((abs(wr-2)+abs(wc-rc),wall))
    # Sparse/endgame positions can have tiny critical sets. Preserve a modest
    # minimum pool without returning to an all-legal-wall neural scan.
    if len(keep)<16:
        fallback.sort()
        keep.extend((4,dist,wall) for dist,wall in fallback[:16-len(keep)])
    keep.sort()
    pool=_SP_P1_PROPOSAL_POOL if goals[side]==8 else _SP_PROPOSAL_POOL
    chosen=[wall for _,_,wall in keep[:pool]]
    if goals[side]==8:
        strategic.sort()
        # Six slots are enough to include teacher-like future fences while
        # keeping root initialisation bounded at fast time controls.
        extra=[]
        for _,wall in strategic:
            if wall not in chosen:
                extra.append(wall)
                if len(extra)>=6:break
        chosen=chosen[:max(0,pool-len(extra))]+extra
    return chosen

def _student_add_proposals(st,side,goals,ranked,allowed,k):
    """Insert top-k novel neural walls; never reorder/replace old candidates."""
    if k<=0 or st[2+side]<=0:return ranked
    existing=set(a for _,a in ranked)
    walls=_student_prefilter_walls(st,side,goals,
            allowed if allowed is not None else range(128))
    p,op=st[side],st[1-side];bd,br=st[4],st[5]
    distances=(dcalc(bd,br,p,goals[side]),dcalc(bd,br,op,goals[1-side]))
    novel=[]
    for wall in walls:
        action=81+wall
        if action in existing or st[6]&CONF[wall]:continue
        # Do not bypass the root's immediate-loss safety filter.
        child=apply(st,side,action)
        pm=pawn_moves(child[1-side],child[side],_mask_cached(child[4],child[5]))
        if any(q//9==goals[1-side] for q in pm):continue
        profile=wall_profile(st,side,wall,goals,distances)
        heur=_student_proposal_score(st,side,goals,action,distances,profile)
        if heur is None:continue
        neural=_student_logit(st,side,goals,action,heur,distances,profile)
        novel.append((neural,heur,action))
    novel.sort(reverse=True)
    # Existing relative order is untouched. Put proposals after the two safest
    # established candidates so each gets searched early without taking over.
    # Floor their UCT prior near the insertion boundary; otherwise a deliberately
    # novel low-heuristic wall is opened early and then immediately starved.
    cut=min(2,len(ranked))
    floor=((ranked[cut][0] if cut<len(ranked) else ranked[-1][0])-10.) if ranked else -10.
    additions=[(max(heur,floor),action) for _,heur,action in novel[:k]]
    return ranked[:cut]+additions+ranked[cut:]
# <<STUDENT_POLICY_END>>
'''


def compact(value):
    return json.dumps(value, separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--p1-student", default=None,
                    help="optional P1-specialist weights; --student remains the P0 model")
    ap.add_argument("--base", default="submissions/trong_mcts_v1.py")
    ap.add_argument("--out", default="submissions/trong_mcts_v2.py")
    ap.add_argument("--blend", type=float, default=0.10,
                    help="student share in reranking; remainder is original heuristic")
    ap.add_argument("--mode", choices=("proposal", "root-order"), default="proposal")
    ap.add_argument("--proposals", type=int, default=2,
                    help="maximum novel root walls inserted in proposal mode")
    ap.add_argument("--allow-small", action="store_true",
                    help="allow export from fewer than 1000 states (smoke tests only)")
    args = ap.parse_args()
    payload = json.loads(Path(args.student).read_text(encoding="utf-8"))
    p1_payload = json.loads(Path(args.p1_student).read_text(encoding="utf-8")) if args.p1_student else payload
    if payload["n_features"] != 36:
        raise SystemExit("student feature count mismatch")
    if (payload.get("states", 0) < 1000 or p1_payload.get("states", 0) < 1000) and not args.allow_small:
        raise SystemExit("refusing to export a student trained on fewer than 1000 states; "
                         "pass --allow-small only for a smoke test")
    block = TEMPLATE.format(
        mean=compact(payload["mean"]), std=compact(payload["std"]),
        w1=compact(payload["w1"]), b1=compact(payload["b1"]),
        w2=compact(payload["w2"]), b2=repr(payload["b2"]), blend=repr(args.blend),
        p1_mean=compact(p1_payload["mean"]), p1_std=compact(p1_payload["std"]),
        p1_w1=compact(p1_payload["w1"]), p1_b1=compact(p1_payload["b1"]),
        p1_w2=compact(p1_payload["w2"]), p1_b2=repr(p1_payload["b2"]),
    )
    source = Path(args.base).read_text(encoding="utf-8")
    anchor = "EVAL_W=(-27.528,94.729,85.834,47.713,280.907,73.887,-49.586,-6.522,-6.893,76.755,-11.768,35.182,-4.986,4.237,-44.217,71.311)"
    if anchor not in source:
        raise SystemExit("base EVAL_W anchor not found")
    source = source.replace(anchor, anchor + block, 1)
    # Apply the student only after all root safety/strategic adjustments.
    order_anchor = "root.unseen=sorted(reranked,reverse=True)"
    if source.count(order_anchor) != 1:
        raise SystemExit("root ordering anchor changed")
    if args.mode == "proposal":
        # If the Frontier visit student is present, let it rank only the
        # established heuristic set. Insert novel walls afterwards so their
        # protected slots and prior floor survive progressive widening.
        fs_anchor = "root.unseen,student_q=_fs_rank(st,0,goals,root.unseen,fs_base_h)"
        insertion_anchor = fs_anchor if source.count(fs_anchor) == 1 else order_anchor
        injected = (insertion_anchor + "\n        root.unseen=_student_add_proposals("
                    "st,0,goals,root.unseen,allowed,%d)" % args.proposals)
    else:
        insertion_anchor = order_anchor
        injected = insertion_anchor + "\n        root.unseen=_student_order(st,0,goals,root.unseen)"
    source = source.replace(insertion_anchor, injected, 1)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(source, encoding="utf-8")
    py_compile.compile(str(out), doraise=True)
    print(f"wrote standalone student agent: {out}")


if __name__ == "__main__":
    main()
