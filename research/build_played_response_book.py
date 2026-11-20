"""Search the first P1 state outside the current book in each played game."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'research'))
from frontier_teacher import FrontierTeacher,state_key
from policy_distill_common import load_agent
from collect_played_states import read_game,to_observation

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--games',default='played_games/*.json')
    ap.add_argument('--player-file',default='trong_mcts_frontier_combined_v4_fixed.py')
    ap.add_argument('--base-book',required=True);ap.add_argument('--model',default='../nn_frontier/champion.pt')
    ap.add_argument('--agent',default='submissions/trong_mcts_v1.py');ap.add_argument('--simulations',type=int,default=256)
    ap.add_argument('--threads',type=int,default=4);ap.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    ap.add_argument('--out',default='data/played_p1_response_book.json');args=ap.parse_args()
    agent=load_agent(ROOT/args.agent);book=json.loads((ROOT/args.base_book).read_text(encoding='utf-8'))['entries']
    teacher=FrontierTeacher(agent,str(ROOT/args.model),device=args.device,threads=args.threads);states={}
    for game_id,path in enumerate(sorted(ROOT.glob(args.games))):
        g=read_game(path);ps=[p for p in g.get('players',[]) if p.get('file')==args.player_file]
        if not ps or ps[0]['id']!=1:continue
        before=g['initial_state']
        for tr in g['turns']:
            if tr['player']==1:
                obs=to_observation(before,1,agent,game_id,tr['turn']-1);st,goals=agent.parse(obs);key=state_key(st,goals)
                if key not in book:
                    states.setdefault(key,(st,goals,tr['turn']-1));break
            before=tr['state']
    entries={}
    for i,(key,(st,goals,ply)) in enumerate(states.items(),1):
        result=teacher.search(st,0,goals,args.simulations);best=max(result['actions'],key=lambda x:(x['visits'],x['q']));total=sum(x['visits'] for x in result['actions'])
        entries[key]={'action':best['action'],'share':best['visits']/max(1,total),'q':best['q'],'simulations':args.simulations,'ply':ply}
        print(f'{i}/{len(states)} ply={ply} action={best["action"]} share={entries[key]["share"]:.3f}',flush=True)
    out=ROOT/args.out;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'entries':entries},separators=(',',':')),encoding='utf-8');print(f'wrote {out}: {len(entries)} entries')
if __name__=='__main__':main()
