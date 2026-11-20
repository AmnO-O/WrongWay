import subprocess
import json

res = subprocess.run([
    'python', 'arena.py',
    '-p1', '24125015_improve',
    '-p2', 'web_bot_hard',
    '--seed', '2'
], capture_output=True, text=True)

# Parse output or run match in python to get replay
from arena import run_match
r_v7 = run_match('submissions/24125015_improve.py', 'submissions/web_bot_hard.py', seed=2, timeout=1.0)
print(f"v7 Winner: P{r_v7['winner']} in {r_v7['total_turns']} turns")

r_v8 = run_match('submissions/24125015_improve_v2.py', 'submissions/web_bot_hard.py', seed=2, timeout=1.0)
print(f"v8 Winner: P{r_v8['winner']} in {r_v8['total_turns']} turns")

# Compare turns
t_diff = -1
for i in range(min(len(r_v7['turns']), len(r_v8['turns']))):
    a7 = r_v7['turns'][i]['action']
    a8 = r_v8['turns'][i]['action']
    if a7 != a8:
        t_diff = i + 1
        print(f"\nFirst difference at Turn {t_diff} (Player {r_v7['turns'][i]['player']}):")
        print(f"  v7: {a7}")
        print(f"  v8: {a8}")
        break

if t_diff != -1:
    print("\nNext 10 turns in v7:")
    for j in range(t_diff - 1, min(len(r_v7['turns']), t_diff + 9)):
        t = r_v7['turns'][j]
        print(f"  T{t['turn']:02d} P{t['player']}: {t['action']}")
    print("\nNext 10 turns in v8:")
    for j in range(t_diff - 1, min(len(r_v8['turns']), t_diff + 9)):
        t = r_v8['turns'][j]
        print(f"  T{t['turn']:02d} P{t['player']}: {t['action']}")
