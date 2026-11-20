import json
import sys

path = 'logs/failures/24125015_improve_v2_vs_web_bot_hard_seed2_P0.json'
with open(path, 'r', encoding='utf-8') as f:
    d = json.load(f)

print(f"Total turns: {len(d['turns'])}")
print(f"Winner: {d['winner']}")
for t in d['turns']:
    p = t['player']
    act = t['action']
    pos = t['state']['positions']
    walls = t['state']['walls_remaining']
    print(f"T{t['turn']:02d} P{p} ({d['players'][p]['name']}): {act} | P0={pos[0]} P1={pos[1]} | Walls={walls}")
