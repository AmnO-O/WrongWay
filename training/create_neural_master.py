"""Creates submissions/neural_master.py by injecting distilled neural evaluation into alpha_beta_master."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "training" / "distilled_weights.py", "r", encoding="utf-8") as f:
    weights_code = f.read()

with open(ROOT / "submissions" / "alpha_beta_master.py", "r", encoding="utf-8") as f:
    master_code = f.read()

# Add neural weights and evaluation function right before _evaluate_state
neural_insertion = f'''
# ======================================================================
# DISTILLED NEURAL NETWORK EVALUATION (From QuoridorNet DAgger Training)
# ======================================================================
{weights_code}

def _neural_predict_value(r_me: int, c_me: int, r_op: int, c_op: int,
                          d_me: int, d_op: int, w_me: int, w_op: int) -> float:
    \"\"\"Pure Python forward pass for the 2-Layer Distilled Value MLP.\"\"\"
    feats = [0.0] * 36
    feats[0] = r_me / 8.0
    feats[1] = c_me / 8.0
    feats[2] = r_op / 8.0
    feats[3] = c_op / 8.0
    feats[4] = min(d_me, 16) / 16.0
    feats[5] = min(d_op, 16) / 16.0
    feats[6] = max(-16, min(16, d_op - d_me)) / 16.0
    feats[7] = w_me / 10.0
    feats[8] = w_op / 10.0
    feats[9] = max(-10, min(10, w_me - w_op)) / 10.0
    feats[10] = (r_me - r_op) / 8.0
    feats[11] = (c_me - c_op) / 8.0
    feats[12] = abs(r_me - r_op) / 8.0
    feats[13] = abs(c_me - c_op) / 8.0
    feats[16] = (min(w_me, d_op) - min(w_op, d_me)) / 10.0
    feats[17] = 1.0 if (w_me == 0 and w_op == 0) else 0.0

    # Layer 1
    h1 = [0.0] * 32
    for i in range(32):
        s = B1[i]
        row = W1[i]
        for j in range(36):
            s += row[j] * feats[j]
        h1[i] = s if s > 0.0 else 0.0

    # Layer 2
    h2 = [0.0] * 16
    for i in range(16):
        s = B2[i]
        row = W2[i]
        for j in range(32):
            s += row[j] * h1[j]
        h2[i] = s if s > 0.0 else 0.0

    # Layer 3
    s = B3[0]
    row = W3[0]
    for j in range(16):
        s += row[j] * h2[j]
    return math.tanh(s)
'''

target_def = "def _evaluate_state(s: int, dMe: int, dOp: int, wMe: int, wOp: int) -> float:"
replacement_def = neural_insertion + "\n" + target_def

new_code = master_code.replace(target_def, replacement_def, 1)

# Now enhance the return of _evaluate_state with the neural value:
old_return = """    return (
        g[0]
        + g[1] * (dOp - dMe)
        + g[2] * (wMe - wOp)
        + g[3] * (min(wMe, dOp) - min(wOp, dMe))
        + g[4] * race_score
        + g[5] * wall_exhaustion
    )"""

new_return = """    base_score = (
        g[0]
        + g[1] * (dOp - dMe)
        + g[2] * (wMe - wOp)
        + g[3] * (min(wMe, dOp) - min(wOp, dMe))
        + g[4] * race_score
        + g[5] * wall_exhaustion
    )
    # Neural non-linear adjustment learned from 19,446 expert states
    # Flip vertical coordinates if player 1
    r_me = (8 - pos[s] // 9) if s == 1 else (pos[s] // 9)
    c_me = pos[s] % 9
    r_op = (8 - pos[1 - s] // 9) if s == 1 else (pos[1 - s] // 9)
    c_op = pos[1 - s] % 9
    neural_val = _neural_predict_value(r_me, c_me, r_op, c_op, dMe, dOp, wMe, wOp)
    return base_score + 80.0 * neural_val"""

# Wait, _evaluate_state in alpha_beta_master doesn't take `pos` directly in its signature.
# Let's check where _evaluate_state is called in alpha_beta_master.py!
"""
Let's inspect calls to _evaluate_state.
"""
print("Target identified.")
