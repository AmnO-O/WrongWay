import json
import sys
sys.path.insert(0, '.')
import importlib.util

spec = importlib.util.spec_from_file_location("v7", "submissions/24125015_improve.py")
v7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v7)

with open('logs/failures/24125015_improve_v2_vs_web_bot_hard_seed2_P0.json') as f:
    d = json.load(f)

from environment import Environment
env = Environment()
for t in d['turns'][:6]:
    env.step(t['action'])

obs = env.get_observation(0)
v7.reset()
action = v7.choose_action(obs)
print("v7 Chosen action at Turn 7:", action)
print("v7 Last info:", v7.LAST_INFO)
