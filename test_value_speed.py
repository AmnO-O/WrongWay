import math
import time
from training.value_weights import VW1, VB1, VW2, VB2, VW3, VB3

def neural_predict_value_pure_python(pos0, pos1, goal0, hw, vw, f0, f1, barr0, barr1, flip_v):
    # Layer 1: 648 -> 64
    H1 = 64
    h1 = [0.0] * H1
    for i in range(H1):
        h1[i] = VB1[i]

    # Sparse inputs
    # Ch 0 & 1: positions
    p0_r = (8 - pos0 // 9) if flip_v else (pos0 // 9)
    p0_c = pos0 % 9
    p0_idx = p0_r * 9 + p0_c

    p1_r = (8 - pos1 // 9) if flip_v else (pos1 // 9)
    p1_c = pos1 % 9
    p1_idx = p1_r * 9 + p1_c

    for i in range(H1):
        h1[i] += VW1[i][p0_idx]
        h1[i] += VW1[i][81 + p1_idx]

    # Ch 2 & 3: walls
    for idx in range(64):
        if hw[idx] > 0:
            hr = (7 - idx // 8) if flip_v else (idx // 8)
            hc = idx % 8
            w_c = hr * 9 + hc
            for i in range(H1):
                h1[i] += VW1[i][162 + w_c]
        if vw[idx] > 0:
            vr = (7 - idx // 8) if flip_v else (idx // 8)
            vc = idx % 8
            w_c = vr * 9 + vc
            for i in range(H1):
                h1[i] += VW1[i][243 + w_c]

    # Ch 4 & 5: BFS maps
    for cell in range(81):
        cr = cell // 9
        cc = cell % 9
        c_idx = (8 - cr) * 9 + cc if flip_v else cell
        d0_norm = min(f0[c_idx], 16) / 16.0
        d1_norm = min(f1[c_idx], 16) / 16.0
        for i in range(H1):
            h1[i] += VW1[i][324 + cell] * d0_norm
            h1[i] += VW1[i][405 + cell] * d1_norm

    # Ch 6 & 7: walls remaining
    w_me_norm = barr0 / 10.0
    w_op_norm = barr1 / 10.0
    for cell in range(0, 81, 9):
        for i in range(H1):
            h1[i] += VW1[i][486 + cell] * w_me_norm
            h1[i] += VW1[i][567 + cell] * w_op_norm

    # ReLU 1
    for i in range(H1):
        if h1[i] < 0.0:
            h1[i] = 0.0

    # Layer 2: 64 -> 32
    H2 = 32
    h2 = [0.0] * H2
    for j in range(H2):
        s = VB2[j]
        row = VW2[j]
        for i in range(H1):
            s += row[i] * h1[i]
        h2[j] = s if s > 0.0 else 0.0 # ReLU 2

    # Layer 3: 32 -> 1
    val = VB3[0]
    row3 = VW3[0]
    for j in range(H2):
        val += row3[j] * h2[j]

    # Tanh
    return math.tanh(val)

# Benchmark speed
f0 = [10] * 81
f1 = [10] * 81
hw = [0] * 64
vw = [0] * 64

t0 = time.perf_counter()
N = 1000
for _ in range(N):
    v = neural_predict_value_pure_python(76, 4, 0, hw, vw, f0, f1, 10, 10, False)
t1 = time.perf_counter()

print(f"Sample prediction: {v:.4f}")
print(f"Time for {N} evaluations: {(t1 - t0)*1000:.2f} ms")
print(f"Evaluations per second: {N / (t1 - t0):.1f} evals/sec")
