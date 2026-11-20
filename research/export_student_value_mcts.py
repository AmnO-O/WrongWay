"""Embed a distilled champion value model into standalone MCTS."""

from __future__ import annotations

import argparse
import json
import py_compile
from pathlib import Path


TEMPLATE = r'''

# <<STUDENT_VALUE_BEGIN>>
_SV_MEAN={mean}
_SV_STD={std}
_SV_W1={w1}
_SV_B1={b1}
_SV_W2={w2}
_SV_B2={b2}
_SV_WO={wo}
_SV_BO={bo}
VALUE_BLEND={blend}
VALUE_DEEP_MIN_BUDGET={deep_min_budget}

def _student_value_features(st,side,goals):
    p,op=st[side],st[1-side];wme,wop=st[2+side],st[2+(1-side)]
    bd,br,used=st[4],st[5],st[6]
    dme=dcalc(bd,br,p,goals[side]);dop=dcalc(bd,br,op,goals[1-side])
    pr,pc=divmod(p,9);rr,rc=divmod(op,9);rot=goals[side]==0
    cpr=8-pr if rot else pr;crr=8-rr if rot else rr;cpc=8-pc if rot else pc;crc=8-rc if rot else rc
    m=_mask_cached(bd,br);own=pawn_moves(p,op,m);opp=pawn_moves(op,p,m)
    oj=any(abs(q//9-pr)+abs(q%9-pc)>1 for q in own)
    rj=any(abs(q//9-rr)+abs(q%9-rc)>1 for q in opp)
    diff=dop-dme;wd=wme-wop
    return [1.,dme/20.,dop/20.,diff/20.,wme/10.,wop/10.,wd/10.,used.bit_count()/20.,
            cpr/8.,crr/8.,(cpc-4)/4.,(crc-4)/4.,(cpr-crr)/8.,abs(pc-rc)/8.,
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

def _budgeted_value(st,side,goals,scale):
    # At fast time controls, keep the neural call only at TreeNode creation.
    # Rollout/cutoff calls are much more frequent and otherwise halve sims.
    if TIME_BUDGET<VALUE_DEEP_MIN_BUDGET:
        return tanh(evaluate(st,side,goals)/scale)
    return _blended_value(st,side,goals,scale)
# <<STUDENT_VALUE_END>>
'''


def compact(x):
    return json.dumps(x, separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--base", default="submissions/trong_mcts_v1.py")
    ap.add_argument("--out", default="submissions/trong_mcts_value_v1.py")
    ap.add_argument("--blend", type=float, default=0.25)
    ap.add_argument("--deep-min-budget", type=float, default=0.4,
                    help="minimum TIME_BUDGET for value MLP in rollout/cutoffs")
    ap.add_argument("--allow-small", action="store_true")
    args = ap.parse_args()
    if not 0.0 <= args.blend <= 1.0:
        raise SystemExit("--blend must be in [0,1]")
    p = json.loads(Path(args.student).read_text(encoding="utf-8"))
    if p.get("n_features") != 32:
        raise SystemExit("value feature count mismatch")
    if p.get("states", 0) < 1000 and not args.allow_small:
        raise SystemExit("refusing value export from fewer than 1000 states")
    block = TEMPLATE.format(
        mean=compact(p["mean"]), std=compact(p["std"]),
        w1=compact(p["w1"]), b1=compact(p["b1"]),
        w2=compact(p["w2"]), b2=compact(p["b2"]),
        wo=compact(p["wo"]), bo=repr(p["bo"]), blend=repr(args.blend),
        deep_min_budget=repr(args.deep_min_budget),
    )
    source = Path(args.base).read_text(encoding="utf-8")
    anchor = "EVAL_W=(-27.528,94.729,85.834,47.713,280.907,73.887,-49.586,-6.522,-6.893,76.755,-11.768,35.182,-4.986,4.237,-44.217,71.311)"
    if source.count(anchor) != 1:
        raise SystemExit("EVAL_W anchor changed")
    source = source.replace(anchor, anchor + block, 1)
    tree_old = "e=evaluate(st,side,goals)\n        self.mm=tanh(e/480.)"
    tree_new = "self.mm=_blended_value(st,side,goals,480.)"
    if source.count(tree_old) != 1:
        raise SystemExit("TreeNode value anchor changed")
    source = source.replace(tree_old, tree_new, 1)
    rollout_old = "return tanh(evaluate(st,start_side,self.goals)/560.)"
    rollout_new = ("sv=_budgeted_value(st,side,self.goals,560.)\n"
                   "        return sv if side==start_side else -sv")
    if source.count(rollout_old) != 1:
        raise SystemExit("rollout value anchor changed")
    source = source.replace(rollout_old, rollout_new, 1)
    cutoff = "tanh(evaluate(node.st,node.side,self.goals)/520.)"
    if source.count(cutoff) != 3:
        raise SystemExit("simulate cutoff anchors changed")
    source = source.replace(cutoff, "_budgeted_value(node.st,node.side,self.goals,520.)")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(source, encoding="utf-8")
    py_compile.compile(str(out), doraise=True)
    print(f"wrote standalone value student agent: {out}")


if __name__ == "__main__":
    main()
