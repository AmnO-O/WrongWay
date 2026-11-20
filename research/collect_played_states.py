"""Extract mover-relative training observations from saved arena games."""
from __future__ import annotations
import argparse,gzip,json,sys,glob
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'research'))
from policy_distill_common import load_agent

def read_game(path):
    with path.open(encoding='utf-8') as f:return json.loads(f.readline())

def to_observation(state,player,agent,game_id,ply):
    pos=state['positions'];goals=state['goal_rows'];walls=state['walls'];wr=state['walls_remaining']
    bd=br=used=0
    for r,c in walls['horizontal']:
        w=r*8+c;bd|=agent.WD[w];used|=1<<w
    for r,c in walls['vertical']:
        w=64+r*8+c;br|=agent.WR[w];used|=1<<w
    st=(pos[player][0]*9+pos[player][1],pos[1-player][0]*9+pos[1-player][1],
        wr[player],wr[1-player],bd,br,used)
    gs=(goals[player],goals[1-player])
    moves=agent.pawn_moves(st[0],st[1],agent._mask_cached(bd,br))
    legal_walls=[]
    if st[2]>0:
        for wall in range(128):
            if not used&agent.CONF[wall] and agent.wall_legal(st,wall,gs):
                slot=wall&63
                legal_walls.append({'orientation':'V' if wall>=64 else 'H',
                                    'row':slot//8,'col':slot%8})
    return {'turn':ply,'max_turns':state.get('max_turns',500),'game':game_id,'ply':ply,
            'you':{'position':list(pos[player]),'goal_row':goals[player],
                   'walls_remaining':wr[player]},
            'opponent':{'position':list(pos[1-player]),'goal_row':goals[1-player],
                        'walls_remaining':wr[1-player]},
            'walls':{'horizontal':[list(x) for x in walls['horizontal']],
                     'vertical':[list(x) for x in walls['vertical']]},
            'legal_moves':[list(divmod(x,9)) for x in moves],
            'legal_walls':legal_walls}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--games',default='played_games/*.json')
    ap.add_argument('--player-file',default='trong_mcts_frontier_combined_v4_fixed.py')
    ap.add_argument('--side',choices=('0','1','both'),default='1');ap.add_argument('--losses-only',action='store_true')
    ap.add_argument('--min-ply',type=int,default=7);ap.add_argument('--max-ply',type=int,default=40)
    ap.add_argument('--sample-every',type=int,default=1);ap.add_argument('--agent',default='submissions/trong_mcts_v1.py')
    ap.add_argument('--out',default='data/played_p1_states.jsonl.gz');args=ap.parse_args()
    agent=load_agent(ROOT/args.agent)
    paths=(sorted(ROOT.glob(args.games)) if not Path(args.games).is_absolute()
           else [Path(x) for x in sorted(glob.glob(args.games))])
    seen=set();count=0;out=ROOT/args.out;out.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(out,'wt',encoding='utf-8') as fh:
      for game_id,path in enumerate(paths):
        g=read_game(path);players=[p for p in g.get('players',[]) if p.get('file')==args.player_file]
        if not players:continue
        player=players[0]['id']
        if args.side!='both' and player!=int(args.side):continue
        if args.losses_only and g.get('winner')==player:continue
        before=g['initial_state']
        for tr in g['turns']:
            ply=tr['turn']-1
            if tr['player']==player and args.min_ply<=ply<=args.max_ply and (ply-args.min_ply)%args.sample_every==0:
                obs=to_observation(before,player,agent,game_id,ply)
                key=json.dumps({k:v for k,v in obs.items() if k not in ('game','ply','turn')},sort_keys=True,separators=(',',':'))
                if key not in seen:
                    seen.add(key);fh.write(json.dumps(obs,separators=(',',':'))+'\n');count+=1
            before=tr['state']
    print(f'wrote {out}: {count} unique played states')
if __name__=='__main__':main()
