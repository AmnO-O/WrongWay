"""Embed a Frontier visit/Q student into root MCTS ordering and scoring."""
from __future__ import annotations
import argparse,json,py_compile
from pathlib import Path

TEMPLATE=r'''

# <<FRONTIER_SEARCH_STUDENT_BEGIN>>
_FS_MEAN={mean};_FS_STD={std};_FS_W={w};_FS_B={b}
_FS_WP={wp};_FS_BP={bp};_FS_WQ={wq};_FS_BQ={bq}
_FS_P1_MEAN={p1_mean};_FS_P1_STD={p1_std};_FS_P1_W={p1_w};_FS_P1_B={p1_b}
_FS_P1_WP={p1_wp};_FS_P1_BP={p1_bp};_FS_P1_WQ={p1_wq};_FS_P1_BQ={p1_bq}
_FS_POLICY_BLEND={pblend};_FS_Q_BLEND={qblend}
_FS_P1_POLICY_BLEND={p1_pblend};_FS_P1_Q_BLEND={p1_qblend}
def _fs_features(st,side,goals,action,heuristic_score=0.):
    p,op=st[side],st[1-side];wme,wop=st[2+side],st[2+(1-side)];bd,br,used=st[4],st[5],st[6]
    dme=dcalc(bd,br,p,goals[side]);dop=dcalc(bd,br,op,goals[1-side]);pr,pc=divmod(p,9);rr,rc=divmod(op,9);rot=goals[side]==0
    cpr=8-pr if rot else pr;crr=8-rr if rot else rr;cpc=8-pc if rot else pc;crc=8-rc if rot else rc
    f=[1.,dme/20.,dop/20.,(dop-dme)/20.,wme/10.,wop/10.,used.bit_count()/20.,float(abs(pr-rr)+abs(pc-rc)==1),cpr/8.,crr/8.,(cpc-4)/4.,(crc-4)/4.,max(-3.,min(3.,heuristic_score/220.)),float(action<81),float(81<=action<145),float(action>=145)]
    x=[0.]*20
    if action<81:
        nr,nc=divmod(action,9);nd=dcalc(bd,br,action,goals[side]);mo=pawn_moves(op,action,_mask_cached(bd,br));gj=any(dcalc(bd,br,q,goals[1-side])<=dop-2 for q in mo)
        x[0]=max(-2.,min(2.,dme-nd))/2.;x[1]=nd/20.;x[2]=float(abs(nr-pr)+abs(nc-pc)>1);x[3]=float(nr==goals[side]);x[4]=float(nc in (0,8));x[5]=1.-abs(nc-4)/4.;x[6]=float(gj);x[7]=((8-nr if rot else nr)-cpr)/2.
    else:
        wall=action-81;gain,harm,no,nm=wall_profile(st,side,wall,goals,(dme,dop));slot=wall&63;wr,wc=divmod(slot,8);links=sum(1 for q in NEAR[wall] if used>>q&1)
        x[8]=min(gain,8)/8.;x[9]=min(harm,8)/8.;x[10]=max(-8,min(8,gain-harm))/8.;x[11]=min(no,20)/20.;x[12]=min(nm,20)/20.;x[13]=(abs(wr+.5-rr)+abs(wc+.5-rc))/16.;x[14]=(abs(wr+.5-pr)+abs(wc+.5-pc))/16.;x[15]=min(links,4)/4.;x[16]=float(wall>=64);x[17]=float(gain>=2);x[18]=float(harm==0);x[19]=(wme-1)/10.
    return f+x
def _fs_eval(st,side,goals,action,heur):
    if goals[side]==8:
        mean,std,w,bias,wp,bp,wq,bq=_FS_P1_MEAN,_FS_P1_STD,_FS_P1_W,_FS_P1_B,_FS_P1_WP,_FS_P1_BP,_FS_P1_WQ,_FS_P1_BQ
    else:
        mean,std,w,bias,wp,bp,wq,bq=_FS_MEAN,_FS_STD,_FS_W,_FS_B,_FS_WP,_FS_BP,_FS_WQ,_FS_BQ
    z=[(v-m)/s for v,m,s in zip(_fs_features(st,side,goals,action,heur),mean,std)];h=[]
    for row,b in zip(w,bias):
        v=b+sum(a*q for a,q in zip(row,z));h.append(v if v>0 else 0.)
    return bp+sum(a*q for a,q in zip(wp,h)),tanh(bq+sum(a*q for a,q in zip(wq,h)))
def _fs_rank(st,side,goals,ranked,feature_scores=None):
    if feature_scores is None:feature_scores={{}}
    if len(ranked)<2:return ranked,{{a:_fs_eval(st,side,goals,a,feature_scores.get(a,h))[1] for h,a in ranked}}
    vals=[];qmap={{}}
    for h,a in ranked:
        p,q=_fs_eval(st,side,goals,a,feature_scores.get(a,h));vals.append(p);qmap[a]=q
    mu=sum(vals)/len(vals);sd=sqrt(sum((v-mu)**2 for v in vals)/len(vals)) or 1.;out=[]
    blend=_FS_P1_POLICY_BLEND if goals[side]==8 else _FS_POLICY_BLEND
    for (h,a),v in zip(ranked,vals):
        combined=blend*(v-mu)/sd+(1.-blend)*max(-3.,min(3.,h/220.))
        # Return the blended score on the engine's heuristic scale.  This score
        # controls both progressive widening order and child.pprior in UCT.
        out.append((combined,220.*combined,a))
    out.sort(reverse=True);return [(score,a) for _,score,a in out],qmap
# <<FRONTIER_SEARCH_STUDENT_END>>
'''
def c(x):return json.dumps(x,separators=(",",":"))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--student',required=True);ap.add_argument('--p1-student',default=None,help='optional P1-specialist weights; --student remains the P0 model');ap.add_argument('--base',default='submissions/trong_mcts_v1.py');ap.add_argument('--out',default='submissions/trong_mcts_frontier_search.py');ap.add_argument('--policy-blend',type=float,default=.25);ap.add_argument('--q-blend',type=float,default=.15);ap.add_argument('--p1-policy-blend',type=float,default=.45);ap.add_argument('--p1-q-blend',type=float,default=.08);ap.add_argument('--allow-small',action='store_true');a=ap.parse_args()
    p=json.loads(Path(a.student).read_text(encoding='utf-8'))
    p1=json.loads(Path(a.p1_student).read_text(encoding='utf-8')) if a.p1_student else p
    if (p.get('states',0)<1000 or p1.get('states',0)<1000) and not a.allow_small:raise SystemExit('fewer than 1000 search states')
    block=TEMPLATE.format(mean=c(p['mean']),std=c(p['std']),w=c(p['w']),b=c(p['b']),wp=c(p['wp']),bp=repr(p['bp']),wq=c(p['wq']),bq=repr(p['bq']),p1_mean=c(p1['mean']),p1_std=c(p1['std']),p1_w=c(p1['w']),p1_b=c(p1['b']),p1_wp=c(p1['wp']),p1_bp=repr(p1['bp']),p1_wq=c(p1['wq']),p1_bq=repr(p1['bq']),pblend=repr(a.policy_blend),qblend=repr(a.q_blend),p1_pblend=repr(a.p1_policy_blend),p1_qblend=repr(a.p1_q_blend))
    src=Path(a.base).read_text(encoding='utf-8');anchor="EVAL_W=(-27.528,94.729,85.834,47.713,280.907,73.887,-49.586,-6.522,-6.893,76.755,-11.768,35.182,-4.986,4.237,-44.217,71.311)";src=src.replace(anchor,anchor+block,1)
    # P1-specific runtime corrections inferred from played games.  Keep P0's
    # established behaviour unchanged.
    wall_value="value=90*(gain-harm-1)-21"
    wall_bonus=(wall_value+"\n        if goals[s]==8 and dme>=dop and gain>=1 and harm==0 and st[2+s]>=4:\n"
                "            value+=95+20*min(2,dme-dop)")
    if wall_value not in src:raise SystemExit('ranked_actions wall-value anchor not found')
    src=src.replace(wall_value,wall_bonus,1)
    base_anchor="dme=dcalc(st[4],st[5],st[0],goals[0])"
    src=src.replace(base_anchor,"fs_base_h={a:h for h,a in root.unseen}\n        "+base_anchor,1)
    old=base_anchor+"\n        recent=list(reversed(_MCTS_RECENT[-5:]))"
    new=(base_anchor+"\n        dop=dcalc(st[4],st[5],st[1],goals[1])\n"
         "        recent=list(reversed(_MCTS_RECENT[-12:]))")
    if old not in src:raise SystemExit('root recent-history anchor not found')
    src=src.replace(old,new,1)
    old="if a in recent:prior-=125."
    new=("if a in recent:prior-=90.+25.*recent.count(a)\n"
         "                if goals[0]==8 and turn>=8 and dme>=dop and dd>=dme:prior-=55.")
    if old not in src:raise SystemExit('anti-loop prior anchor not found')
    src=src.replace(old,new,1)
    order="root.unseen=sorted(reranked,reverse=True)";src=src.replace(order,order+"\n        root.unseen,student_q=_fs_rank(st,0,goals,root.unseen,fs_base_h)",1)
    score="if a<81 and dcalc(st[4],st[5],a,goals[0])<dme:score+=0.015";src=src.replace(score,score+"\n                    if a in student_q:\n                        qb=_FS_P1_Q_BLEND if goals[0]==8 else _FS_Q_BLEND\n                        score=(1.-qb)*score+qb*student_q[a]",1)
    src=src.replace("if a<81 and a in recent:score-=0.12",
                    "if a<81 and a in recent:score-=0.08+0.04*recent.count(a)",1)
    out=Path(a.out);out.write_text(src,encoding='utf-8');py_compile.compile(str(out),doraise=True);print('wrote',out)
if __name__=='__main__':main()
