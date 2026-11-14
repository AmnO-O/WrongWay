"""Generates submissions/neural_master.py combining Dual-Head (Policy + Value) with Alpha-Beta."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "training" / "dual_head_weights.py", "r", encoding="utf-8") as f:
    weights_code = f.read()

with open(ROOT / "submissions" / "alpha_beta_master.py", "r", encoding="utf-8") as f:
    code = f.read()

if "import math" not in code:
    code = "import math\n" + code

dual_head_block = f'''
# ======================================================================
# DUAL-HEAD NEURAL ARCHITECTURE (Policy MLP + Value MLP in Pure Python)
# ======================================================================
{weights_code}

def _neural_predict_value(r_me: int, c_me: int, r_op: int, c_op: int,
                          d_me: int, d_op: int, w_me: int, w_op: int) -> float:
    """Pure Python forward pass for the Value MLP (36 -> 64 -> 32 -> 1)."""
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
    h1 = [0.0] * 64
    for i in range(64):
        s = VB1[i]
        row = VW1[i]
        for j in range(36):
            s += row[j] * feats[j]
        h1[i] = s if s > 0.0 else 0.0

    # Layer 2
    h2 = [0.0] * 32
    for i in range(32):
        s = VB2[i]
        row = VW2[i]
        for j in range(64):
            s += row[j] * h1[j]
        h2[i] = s if s > 0.0 else 0.0

    # Layer 3
    s = VB3[0]
    row = VW3[0]
    for j in range(32):
        s += row[j] * h2[j]
    return math.tanh(s)


def _policy_predict_logits(pos0: int, pos1: int, goals0: int,
                           hw: List[int], vw: List[int],
                           F0: List[int], F1: List[int],
                           barr0: int, barr1: int, flip_v: bool) -> List[float]:
    """Pure Python forward pass for the Spatial Policy MLP (648 -> 64 -> 209)."""
    # 648 inputs = 8 channels x 81 cells
    # We compute directly by accumulating non-zero channel contributions
    h = list(PB1) # 64 floats
    
    # Channel 0: my pawn (single active cell pos0)
    c0_cell = (8 - pos0 // 9) * 9 + (pos0 % 9) if flip_v else pos0
    for i in range(64):
        h[i] += PW1[i][c0_cell]

    # Channel 1: opp pawn (single active cell pos1)
    c1_cell = (8 - pos1 // 9) * 9 + (pos1 % 9) if flip_v else pos1
    for i in range(64):
        h[i] += PW1[i][81 + c1_cell]

    # Channel 2 & 3: Walls
    for idx in range(64):
        if hw[idx] > 0:
            hr = (7 - idx // 8) if flip_v else (idx // 8)
            hc = idx % 8
            w_c = hr * 9 + hc
            for i in range(64):
                h[i] += PW1[i][162 + w_c]
        if vw[idx] > 0:
            vr = (7 - idx // 8) if flip_v else (idx // 8)
            vc = idx % 8
            w_c = vr * 9 + vc
            for i in range(64):
                h[i] += PW1[i][243 + w_c]

    # Channel 6 & 7: walls remaining
    w_me_norm = barr0 / 10.0
    w_op_norm = barr1 / 10.0
    for cell in range(0, 81, 9):
        for i in range(64):
            h[i] += PW1[i][486 + cell] * w_me_norm
            h[i] += PW1[i][567 + cell] * w_op_norm

    # ReLU activation
    for i in range(64):
        if h[i] < 0.0:
            h[i] = 0.0

    # Layer 2: 64 -> 209
    logits = [0.0] * 209
    for a in range(209):
        s = PB2[a]
        row = PW2[a]
        for i in range(64):
            s += row[i] * h[i]
        logits[a] = s

    return logits
'''

# Replace evaluation
target_eval = """def _evaluate_state(s: int, dMe: int, dOp: int, wMe: int, wOp: int) -> float:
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

new_eval = dual_head_block + """
def _evaluate_state(s: int, dMe: int, dOp: int, wMe: int, wOp: int, me: int = 0, op: int = 0) -> float:
    \"\"\"Master Quoridor evaluation enhanced with Dual-Head Neural Network.\"\"\"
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
    r_me = (8 - me // 9) if s == 1 else (me // 9)
    c_me = me % 9
    r_op = (8 - op // 9) if s == 1 else (op // 9)
    c_op = op % 9
    neural_val = _neural_predict_value(r_me, c_me, r_op, c_op, dMe, dOp, wMe, wOp)
    return base + 120.0 * neural_val
"""

assert target_eval in code, "target_eval not found!"
code = code.replace(target_eval, new_eval, 1)

# Pass me, op to _evaluate_state
code = code.replace("_evaluate_state(s, Fme[me], Fop[op], barr[s], barr[o])",
                    "_evaluate_state(s, Fme[me], Fop[op], barr[s], barr[o], me, op)")

# Progressive wall narrowing and time thresholds
code = code.replace("time_limit=0.65", "time_limit=0.80")
code = code.replace("if elapsed > 0.35:", "if elapsed > 0.58:")
code = code.replace("max_k = PARAM_K if depth >= 2 else PARAM_K1",
                    "max_k = 3 if depth >= 4 else (PARAM_K if depth >= 2 else PARAM_K1)")

# Integrate Policy Prior into Root Move Ordering!
old_root_ordering = """    # Iterative Deepening with Strict Atomic Depth Commits and TT"""
new_root_ordering = """    # Neural Policy Prior Move Ordering at Root
    flip_v = (goals[0] == 8)
    pol_logits = _policy_predict_logits(pos[0], pos[1], goals[0], hw, vw, F0, F1, barr[0], barr[1], flip_v)
    for m in root_moves:
        if m["type"] == "move":
            idx = (8 - m["dest"] // 9) * 9 + (m["dest"] % 9) if flip_v else m["dest"]
            m["bonus"] += pol_logits[idx] * 0.15
        else:
            w_idx = m["wall_idx"]
            wr = (7 - w_idx // 8) if flip_v else (w_idx // 8)
            wc = w_idx % 8
            act_idx = 81 + wr * 8 + wc if w_idx < 64 else 81 + 64 + wr * 8 + wc
            m["bonus"] += pol_logits[act_idx] * 0.15
    root_moves.sort(key=lambda m: m["bonus"], reverse=True)

    # Iterative Deepening with Strict Atomic Depth Commits and TT"""

assert old_root_ordering in code, "old_root_ordering not found!"
code = code.replace(old_root_ordering, new_root_ordering, 1)

out_file = ROOT / "submissions" / "neural_master.py"
with open(out_file, "w", encoding="utf-8") as f:
    f.write(code)

print(f"[+] Successfully generated Dual-Head neural_master.py: {out_file}")
