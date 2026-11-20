"""Train a dual policy/Q state-action student from Frontier MCTS records."""

from __future__ import annotations

import argparse
import copy
import glob
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
from policy_distill_common import action_features, canonical_action, load_agent, proposal_wall_score


class Student(nn.Module):
    def __init__(self, n_features, hidden):
        super().__init__(); self.fc = nn.Linear(n_features, hidden)
        self.policy = nn.Linear(hidden, 1); self.q = nn.Linear(hidden, 1)

    def forward(self, x):
        h = F.relu(self.fc(x))
        return self.policy(h).squeeze(-1), torch.tanh(self.q(h)).squeeze(-1)


def rotate_record(r,agent):
    st=tuple(r['st']);used=bd=br=0
    for wall in range(128):
        if st[6]>>wall&1:
            rw=(64 if wall>=64 else 0)+(63-(wall&63));used|=1<<rw;bd|=agent.WD[rw];br|=agent.WR[rw]
    out=dict(r);out['st']=[80-st[0],80-st[1],st[2],st[3],bd,br,used];out['goals']=[8-r['goals'][0],8-r['goals'][1]]
    out['actions']=[dict(x,action=canonical_action(x['action'],True)) for x in r['actions']]
    out['key']=json.dumps([out['st'],out['goals']],separators=(',',':'));return out

def load_records(paths, agent, max_actions, seed, augment_color=False):
    groups = []; games = []; rng = random.Random(seed); best = {}
    for source_id, path in enumerate(paths):
      with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r=json.loads(line);key=r.get('key') or json.dumps([r['st'],r['goals']],separators=(',',':'))
            old=best.get(key)
            if old is None or r.get('simulations',0)>old[0].get('simulations',0):best[key]=(r,source_id)
            if augment_color:
                rr=rotate_record(r,agent);rk=rr['key'];old=best.get(rk)
                if old is None or rr.get('simulations',0)>old[0].get('simulations',0):best[rk]=(rr,source_id)
    for r,source_id in best.values():
            st = tuple(r["st"]); goals = tuple(r["goals"])
            stats = r["actions"]
            visited = sorted(stats, key=lambda x: (x["visits"], x["q"]), reverse=True)
            prior = sorted(stats, key=lambda x: x["prior"], reverse=True)
            chosen = []
            for item in visited[:max_actions // 2] + prior[:max_actions // 4]:
                if item["action"] not in {x["action"] for x in chosen}:
                    chosen.append(item)
            rest = [x for x in stats if x["action"] not in {z["action"] for z in chosen}]
            rng.shuffle(rest); chosen.extend(rest[:max(0, max_actions - len(chosen))])
            ranked = agent.ranked_actions(st, 0, goals, 16, True, None)
            hs = {a: v for v, a in ranked}
            feats=[]; visits=[]; qs=[]; priors=[]
            for item in chosen:
                a=item["action"]
                h=hs.get(a)
                if h is None:
                    h=proposal_wall_score(agent,st,0,goals,a) if a>=81 else 0.0
                if h is None: h=0.0
                feats.append(action_features(agent,st,0,goals,a,h))
                visits.append(item["visits"]); qs.append(item["q"]); priors.append(item.get("prior",0.0))
            if sum(visits)>0 and len(feats)>1:
                groups.append((np.asarray(feats,np.float32),np.asarray(visits,np.float32),
                               np.asarray(qs,np.float32),np.asarray(priors,np.float32)))
                games.append(source_id * 10000000 + int(r.get("game",len(games))))
    return groups, np.asarray(games,np.int64)


def batch(groups, ids, mean, std, device):
    width=max(len(groups[i][0]) for i in ids); d=groups[0][0].shape[1]
    x=np.zeros((len(ids),width,d),np.float32); v=np.zeros((len(ids),width),np.float32)
    q=np.zeros((len(ids),width),np.float32); pr=np.zeros((len(ids),width),np.float32)
    mask=np.zeros((len(ids),width),bool)
    for row,i in enumerate(ids):
        xx,vv,qq,pp=groups[i]; n=len(xx); x[row,:n]=(xx-mean)/std
        v[row,:n]=vv; q[row,:n]=qq; pr[row,:n]=pp; mask[row,:n]=True
    return tuple(torch.from_numpy(a).to(device) for a in (x,v,q,pr,mask))


def arr(t): return t.detach().cpu().numpy().astype(float).tolist()


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",required=True,nargs='+',help='one or more files/globs')
    ap.add_argument("--agent",default="submissions/trong_mcts_v1.py")
    ap.add_argument("--out",default="data/frontier_search_student_001.json")
    ap.add_argument("--hidden",type=int,default=32);ap.add_argument("--epochs",type=int,default=30)
    ap.add_argument("--batch-states",type=int,default=128);ap.add_argument("--max-actions",type=int,default=32)
    ap.add_argument("--q-weight",type=float,default=.5);ap.add_argument("--lr",type=float,default=.003)
    ap.add_argument("--min-q-visits",type=int,default=2)
    ap.add_argument("--visit-temperature",type=float,default=1.0)
    ap.add_argument("--init-policy-student",default=None,help="optional policy_student.json to warm-start fc/policy weights")
    ap.add_argument("--prior-target-blend",type=float,default=0.0,help="blend raw teacher prior into visit target")
    ap.add_argument("--augment-color",action="store_true",help="add exact 180-degree color-symmetric records")
    ap.add_argument("--seed",type=int,default=0);ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=ap.parse_args();random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    files=[]
    for pattern in a.data:files.extend(sorted(glob.glob(pattern)))
    if not files:raise SystemExit('no --data files matched')
    agent=load_agent(ROOT/a.agent);groups,games=load_records(files,agent,a.max_actions,a.seed,a.augment_color)
    unique=np.unique(games);np.random.shuffle(unique)
    if len(unique)>=2:
        vg=set(unique[:max(1,len(unique)//5)].tolist());va=[i for i,g in enumerate(games) if g in vg];tr=[i for i,g in enumerate(games) if g not in vg]
    else:
        ids=np.random.permutation(len(groups));nva=max(1,len(groups)//5);va=ids[:nva].tolist();tr=ids[nva:].tolist()
    if not tr:raise SystemExit('need at least two usable search records')
    rows=np.concatenate([groups[i][0] for i in tr]);mean=rows.mean(0);std=rows.std(0);std[std<1e-3]=1.
    device=torch.device(a.device);model=Student(rows.shape[1],a.hidden).to(device)
    if a.init_policy_student:
        ps=json.loads(Path(a.init_policy_student).read_text(encoding="utf-8"))
        mean=np.asarray(ps["mean"],np.float32);std=np.asarray(ps["std"],np.float32)
        w1=torch.tensor(ps["w1"],dtype=torch.float32,device=device)
        b1=torch.tensor(ps["b1"],dtype=torch.float32,device=device)
        w2=torch.tensor(ps["w2"],dtype=torch.float32,device=device)
        b2=float(ps["b2"])
        with torch.no_grad():
            k=min(a.hidden,w1.shape[0])
            model.fc.weight[:k].copy_(w1[:k]);model.fc.bias[:k].copy_(b1[:k])
            model.policy.weight.zero_();model.policy.weight[0,:k].copy_(w2[:k])
            model.policy.bias.fill_(b2)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5)
    best_score=-1e9;best_state=None;best_metrics=None;best_epoch=0
    for epoch in range(1,a.epochs+1):
        random.shuffle(tr);model.train();total=0.
        for start in range(0,len(tr),a.batch_states):
            ids=tr[start:start+a.batch_states];x,v,q,pr,m=batch(groups,ids,mean,std,device)
            pl,pq=model(x);pl=pl.masked_fill(~m,-1e9);vt=v.pow(1./a.visit_temperature);v_target=vt/vt.sum(1,keepdim=True).clamp_min(1.)
            if a.prior_target_blend>0.:
                pr_target=pr/pr.sum(1,keepdim=True).clamp_min(1e-8)
                target=(1.-a.prior_target_blend)*v_target+a.prior_target_blend*pr_target
            else:
                target=v_target
            lp=-(target*torch.log_softmax(pl,1)).sum(1).mean()
            qm=(v>=a.min_q_visits)&m;lq=((pq-q).square()*v.clamp_min(1.)*qm).sum()/((v.clamp_min(1.)*qm).sum().clamp_min(1.))
            loss=lp+a.q_weight*lq;opt.zero_grad();loss.backward();opt.step();total+=float(loss.detach())*len(ids)
        if epoch==1 or epoch%2==0 or epoch==a.epochs:
            model.eval();hits=hits3=tot=0;qpred=[];qtrue=[]
            with torch.inference_mode():
                for start in range(0,len(va),256):
                    ids=va[start:start+256];x,v,q,pr,m=batch(groups,ids,mean,std,device);pl,pq=model(x)
                    pl=pl.masked_fill(~m,-1e9);truth=v.argmax(1);order=pl.argsort(1,descending=True);hits+=int((order[:,0]==truth).sum());hits3+=int((order[:,:3]==truth[:,None]).any(1).sum());tot+=len(ids)
                    qm=(v>=a.min_q_visits)&m;qpred.extend(pq[qm].cpu().tolist());qtrue.extend(q[qm].cpu().tolist())
            qmae=float(np.mean(np.abs(np.asarray(qpred)-np.asarray(qtrue)))) if qtrue else 0.;qcorr=float(np.corrcoef(qpred,qtrue)[0,1]) if len(qtrue)>2 and np.std(qpred)>0 and np.std(qtrue)>0 else 0.
            top1=hits/max(1,tot);top3=hits3/max(1,tot)
            score=top1+.25*top3+(.15*qcorr-.15*qmae if a.q_weight>0 else 0.)
            if score>best_score:
                best_score=score;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch
                best_metrics={"top1":top1,"top3":top3,"q_mae":qmae,"q_corr":qcorr,"epoch":epoch}
            print(f"epoch {epoch:02d} loss={total/len(tr):.4f} val_top1={top1:.3f} top3={top3:.3f} q_mae={qmae:.4f} q_corr={qcorr:.3f}")
    if best_state is not None:model.load_state_dict(best_state)
    payload={"n_features":int(rows.shape[1]),"hidden":a.hidden,"mean":mean.tolist(),"std":std.tolist(),
             "w":arr(model.fc.weight),"b":arr(model.fc.bias),"wp":arr(model.policy.weight[0]),
             "bp":float(model.policy.bias[0].detach()),"wq":arr(model.q.weight[0]),
             "bq":float(model.q.bias[0].detach()),"states":len(groups),"games":int(len(unique)),
             "sources":files,"min_q_visits":a.min_q_visits,"visit_temperature":a.visit_temperature,
             "augment_color":a.augment_color,
             "validation":best_metrics,"best_epoch":best_epoch}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(payload,separators=(",",":")),encoding="utf-8")
    print(f"wrote {out}: {len(groups)} states")

if __name__=="__main__":main()
