with open("training/pure_web_relative_weights.py", "r") as f:
    pol_weights = f.read()

with open("submissions/hybrid_master.py", "r", encoding="utf-8") as f:
    base_code = f.read()

# Replace PW1, PB1, PW2, PB2 definitions
idx_pw1 = base_code.find("PW1 = ")
idx_pw2_end = base_code.find("\ndef _neural_predict_value")

new_weights_section = pol_weights + "\n"
code = base_code[:idx_pw1] + new_weights_section + base_code[idx_pw2_end:]

# Replace _policy_predict_logits and root_moves ordering
old_policy_fn = """def _policy_predict_logits(pos0: int, pos1: int, goals0: int,
                           hw: List[int], vw: List[int],
                           F0: List[int], F1: List[int],
                           barr0: int, barr1: int, flip_v: bool) -> List[float]:
    \"\"\"Pure Python forward pass for the Spatial Policy MLP (648 -> 64 -> 209).\"\"\"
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

    return logits"""

new_policy_fn = """DELTA_MAP = {
    (-1, 0): 0, (0, 1): 1, (0, -1): 2, (1, 0): 3,
    (-2, 0): 4, (0, -2): 5, (0, 2): 6, (2, 0): 7,
    (-1, -1): 8, (-1, 1): 9, (1, -1): 10, (1, 1): 11
}

def _policy_predict_logits(pos0: int, pos1: int, goals0: int,
                           hw: List[int], vw: List[int],
                           F0: List[int], F1: List[int],
                           barr0: int, barr1: int, flip_v: bool) -> List[float]:
    \"\"\"Pure Python forward pass for Relative Spatial Policy MLP (648 -> 96 -> 140).\"\"\"
    H = len(PB1) # 96
    h = list(PB1)
    
    # Channel 0: my pawn
    c0_cell = (8 - pos0 // 9) * 9 + (pos0 % 9) if flip_v else pos0
    for i in range(H):
        h[i] += PW1[i][c0_cell]

    # Channel 1: opp pawn
    c1_cell = (8 - pos1 // 9) * 9 + (pos1 % 9) if flip_v else pos1
    for i in range(H):
        h[i] += PW1[i][81 + c1_cell]

    # Channel 2 & 3: Walls
    for idx in range(64):
        if hw[idx] > 0:
            hr = (7 - idx // 8) if flip_v else (idx // 8)
            hc = idx % 8
            w_c = hr * 9 + hc
            for i in range(H):
                h[i] += PW1[i][162 + w_c]
        if vw[idx] > 0:
            vr = (7 - idx // 8) if flip_v else (idx // 8)
            vc = idx % 8
            w_c = vr * 9 + vc
            for i in range(H):
                h[i] += PW1[i][243 + w_c]

    # Channel 4 & 5: BFS Distance Maps (normalized / 16.0)
    for cell in range(81):
        cr = cell // 9
        cc = cell % 9
        c_idx = (8 - cr) * 9 + cc if flip_v else cell
        d0_norm = min(F0[c_idx], 16) / 16.0
        d1_norm = min(F1[c_idx], 16) / 16.0
        for i in range(H):
            h[i] += PW1[i][324 + cell] * d0_norm
            h[i] += PW1[i][405 + cell] * d1_norm

    # Channel 6 & 7: walls remaining
    w_me_norm = barr0 / 10.0
    w_op_norm = barr1 / 10.0
    for cell in range(0, 81, 9):
        for i in range(H):
            h[i] += PW1[i][486 + cell] * w_me_norm
            h[i] += PW1[i][567 + cell] * w_op_norm

    # ReLU activation
    for i in range(H):
        if h[i] < 0.0:
            h[i] = 0.0

    # Layer 2: 96 -> 140
    logits = [0.0] * 140
    for a in range(140):
        s = PB2[a]
        row = PW2[a]
        for i in range(H):
            s += row[i] * h[i]
        logits[a] = s

    return logits"""

assert old_policy_fn in code, "old_policy_fn not found"
code = code.replace(old_policy_fn, new_policy_fn)

# Replace root move scoring with 140 relative actions
old_root_ordering = """    # Neural Policy Prior Move Ordering at Root
    flip_v = (goals[0] == 8)
    pol_logits = _policy_predict_logits(pos[0], pos[1], goals[0], hw, vw, F0, F1, barr[0], barr[1], flip_v)
    for m in root_moves:
        if m["type"] == "move":
            idx = (8 - m["dest"] // 9) * 9 + (m["dest"] % 9) if flip_v else m["dest"]
            m["policy_p"] = pol_logits[idx]
        else:
            w_idx = m["wall_idx"]
            rc = w_idx - 64 if w_idx >= 64 else w_idx
            r = rc // 8
            c = rc % 8
            wr = (7 - r) if flip_v else r
            wc = c
            act_idx = (81 + wr * 8 + wc) if w_idx < 64 else (81 + 64 + wr * 8 + wc)
            m["policy_p"] = pol_logits[act_idx] if (0 <= act_idx < 209) else -999.0
    root_moves.sort(key=lambda m: (m["policy_p"], m["bonus"]), reverse=True)"""

new_root_ordering = """    # Neural Relative Policy Prior Move Ordering at Root (140 actions)
    flip_v = (goals[0] == 8)
    pol_logits = _policy_predict_logits(pos[0], pos[1], goals[0], hw, vw, F0, F1, barr[0], barr[1], flip_v)
    my_r, my_c = pos[0] // 9, pos[0] % 9
    for m in root_moves:
        if m["type"] == "move":
            dest_r, dest_c = m["dest"] // 9, m["dest"] % 9
            dr = (my_r - dest_r) if flip_v else (dest_r - my_r)
            dc = dest_c - my_c
            act_idx = DELTA_MAP.get((dr, dc), 0)
            m["policy_p"] = pol_logits[act_idx]
        else:
            w_idx = m["wall_idx"]
            rc = w_idx - 64 if w_idx >= 64 else w_idx
            r = rc // 8
            c = rc % 8
            wr = (7 - r) if flip_v else r
            wc = c
            act_idx = 12 + ((wr * 8 + wc) if w_idx < 64 else (64 + wr * 8 + wc))
            m["policy_p"] = pol_logits[act_idx] if (0 <= act_idx < 140) else -999.0
    root_moves.sort(key=lambda m: (m["policy_p"], m["bonus"]), reverse=True)"""

assert old_root_ordering in code, "old_root_ordering not found"
code = code.replace(old_root_ordering, new_root_ordering)

with open("submissions/relative_hybrid_master.py", "w", encoding="utf-8") as f:
    f.write(code)

print("[+] Successfully updated submissions/relative_hybrid_master.py with 96-hidden model!")
