import json
import sys
sys.path.insert(0, '.')
import importlib.util

spec = importlib.util.spec_from_file_location("v8", "submissions/24125015_improve_v2.py")
v8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v8)

with open('logs/failures/24125015_improve_v2_vs_web_bot_hard_seed2_P0.json') as f:
    d = json.load(f)

# Recreate environment observation at turn 7 (state before turn 7 action)
from environment import Environment
env = Environment()
# Replay turns 1 to 6
for t in d['turns'][:6]:
    env.step(t['action'])

obs = env.get_observation(0)
print("Obs you:", obs['you'])
print("Obs opp:", obs['opponent'])
print("Obs walls:", obs['walls'])

from time import perf_counter
v8.reset()
t0 = perf_counter()
action = v8.choose_action(obs)
print("Chosen action at Turn 7:", action)
print("Last info:", v8.LAST_INFO)
