import importlib.util
from pathlib import Path

# Load 24125015_improve_v2
spec = importlib.util.spec_from_file_location("v8", "submissions/24125015_improve_v2.py")
v8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v8)

# Reconstruct board at Turn 7:
# Turn 6 ended with: P0 at [5, 4] (cell 49), P1 at [3, 4] (cell 31)
# No walls placed yet!
# P0's turn to move (player 0)
state = {
    "board_size": 9,
    "positions": [[5, 4], [3, 4]],
    "goal_rows": [0, 8],
    "walls_remaining": [10, 10],
    "walls": {"horizontal": [], "vertical": []},
    "current_player": 0,
    "turn": 7
}

agent = v8.Agent()
# Run choose_action and inspect what it decides
action = agent.choose_action(state)
print("Chosen action at Turn 7:", action)
