"""Generates submissions/neural_master.py combining alpha_beta_master with distilled neural evaluation."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "training" / "distilled_weights.py", "r", encoding="utf-8") as f:
    weights_code = f.read()

with open(ROOT / "submissions" / "alpha_beta_master.py", "r", encoding="utf-8") as f:
    code = f.read()

# 1. Ensure math is imported
if "import math" not in code:
    code = "import math\n" + code

# 2. Add weights and neural evaluation
neural_block = f'''
# ======================================================================
# DISTILLED NEURAL NETWORK EVALUATION (From QuoridorNet DAgger Training)
# ======================================================================
{weights_code}

def _neural_predict_value(r_me: int, c_me: int, r_op: int, c_op: int,
                          d_me: int, d_op: int, w_me: int, w_op: int) -> float:
    """Pure Python forward pass for the 2-Layer Distilled Value MLP."""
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

    # Layer 1: 36 -> 64
    h1 = [0.0] * 64
    for i in range(64):
        s = B1[i]
        row = W1[i]
        for j in range(36):
            s += row[j] * feats[j]
        h1[i] = s if s > 0.0 else 0.0

    # Layer 2: 64 -> 32
    h2 = [0.0] * 32
    for i in range(32):
        s = B2[i]
        row = W2[i]
        for j in range(64):
            s += row[j] * h1[j]
        h2[i] = s if s > 0.0 else 0.0

    # Layer 3: 32 -> 1
    s = B3[0]
    row = W3[0]
    for j in range(32):
        s += row[j] * h2[j]
    return math.tanh(s)
'''

target_def = "def _evaluate_state(s: int, dMe: int, dOp: int, wMe: int, wOp: int) -> float:"
new_eval_func = neural_block + """
def _evaluate_state(s: int, dMe: int, dOp: int, wMe: int, wOp: int, me: int = 0, op: int = 0) -> float:
    \"\"\"Master Quoridor evaluation enhanced with Distilled Neural Network (botWert + Neural Net).\"\"\"
    g = STYLE_G
    race_score = 0.0
    if wMe == 0 and wOp == 0:
        race_score = 1.0 if dMe <= dOp else -1.0
    wall_exhaustion = (1.0 if wOp == 0 else 0.0) - (1.0 if wMe == 0 else 0.0)

    base = (
        g[0]
        + g[1] * (dOp - dMe)
        + g[2] * (wMe - wOp)
        + g[3] * (min(wMe, dOp) - min(wOp, dMe))
        + g[4] * race_score
        + g[5] * wall_exhaustion
    )
    # Neural non-linear component learned from 19,446 expert states
    r_me = (8 - me // 9) if s == 1 else (me // 9)
    c_me = me % 9
    r_op = (8 - op // 9) if s == 1 else (op // 9)
    c_op = op % 9
    neural_val = _neural_predict_value(r_me, c_me, r_op, c_op, dMe, dOp, wMe, wOp)
    return base + 120.0 * neural_val
"""

# Replace the original _evaluate_state definition
old_eval_body = """def _evaluate_state(s: int, dMe: int, dOp: int, wMe: int, wOp: int) -> float:
    \"\"\"Master Quoridor heuristic evaluation (botWert).\"\"\"
    g = STYLE_G
    race_score = 0.0
    if wMe == 0 and wOp == 0:
        race_score = 1.0 if dMe <= dOp else -1.0
    wall_exhaustion = (1.0 if wOp == 0 else 0.0) - (1.0 if wMe == 0 else 0.0)

    return (
        g[0]
        + g[1] * (dOp - dMe)
        + g[2] * (wMe - wOp)
        + g[3] * (min(wMe, dOp) - min(wOp, dMe))
        + g[4] * race_score
        + g[5] * wall_exhaustion
    )"""

assert old_eval_body in code, "old_eval_body not found!"
code = code.replace(old_eval_body, new_eval_func, 1)

# Pass me, op to _evaluate_state calls
code = code.replace("_evaluate_state(s, Fme[me], Fop[op], barr[s], barr[o])",
                    "_evaluate_state(s, Fme[me], Fop[op], barr[s], barr[o], me, op)")

# Update time limit to 0.80 and new depth threshold to 0.58
code = code.replace("time_limit=0.65", "time_limit=0.80")
code = code.replace("if elapsed > 0.35:", "if elapsed > 0.58:")

# Progressive wall narrowing for Depth 6
code = code.replace("max_k = PARAM_K if depth >= 2 else PARAM_K1",
                    "max_k = 3 if depth >= 4 else (PARAM_K if depth >= 2 else PARAM_K1)")

out_path = ROOT / "submissions" / "neural_master.py"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(code)

print(f"[+] Successfully generated: {out_path}")
