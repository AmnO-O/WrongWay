import struct
import zlib
import base64
import torch
import os

model_state = torch.load('training/fresh_300_policy.pt', map_location='cpu')

w1 = model_state['net.0.weight'].numpy() # (96, 648)
b1 = model_state['net.0.bias'].numpy()   # (96,)
w2 = model_state['net.2.weight'].numpy() # (140, 96)
b2 = model_state['net.2.bias'].numpy()   # (140,)

w1_flat = w1.flatten().tolist()
b1_flat = b1.flatten().tolist()
w2_flat = w2.flatten().tolist()
b2_flat = b2.flatten().tolist()

blob = (
    struct.pack(f"{len(w1_flat)}e", *w1_flat)
    + struct.pack(f"{len(b1_flat)}e", *b1_flat)
    + struct.pack(f"{len(w2_flat)}e", *w2_flat)
    + struct.pack(f"{len(b2_flat)}e", *b2_flat)
)

compressed = zlib.compress(blob, level=9)
b64_str = base64.b64encode(compressed).decode('ascii')

unpack_code = f'''import base64
import struct
import zlib

_B64_WEIGHTS = (
"{b64_str}"
)

def _load_compressed_weights():
    raw = zlib.decompress(base64.b64decode(_B64_WEIGHTS))
    n_w1 = 96 * 648
    n_b1 = 96
    n_w2 = 140 * 96
    n_b2 = 140
    
    total_floats = n_w1 + n_b1 + n_w2 + n_b2
    all_floats = struct.unpack(f"{{total_floats}}e", raw)
    
    offset = 0
    w1_vals = all_floats[offset : offset + n_w1]
    offset += n_w1
    b1_vals = list(all_floats[offset : offset + n_b1])
    offset += n_b1
    w2_vals = all_floats[offset : offset + n_w2]
    offset += n_w2
    b2_vals = list(all_floats[offset : offset + n_b2])
    
    w1 = [list(w1_vals[i * 648 : (i + 1) * 648]) for i in range(96)]
    w2 = [list(w2_vals[i * 96 : (i + 1) * 96]) for i in range(140)]
    
    return w1, b1_vals, w2, b2_vals

PW1, PB1, PW2, PB2 = _load_compressed_weights()

DELTA_MAP = {{
    (-1, 0): 0, (0, 1): 1, (0, -1): 2, (1, 0): 3,
    (-2, 0): 4, (0, -2): 5, (0, 2): 6, (2, 0): 7,
    (-1, -1): 8, (-1, 1): 9, (1, -1): 10, (1, 1): 11
}}
'''

with open('submissions/relative_hybrid_master.py', 'r', encoding='utf-8') as f:
    orig_code = f.read()

idx_pw1 = orig_code.find('PW1 = [')
idx_fn = orig_code.find('def _policy_predict_logits')

new_bot_code = orig_code[:idx_pw1] + unpack_code + '\n\n' + orig_code[idx_fn:]

out_path = 'submissions/relative_hybrid_zip.py'
with open(out_path, 'w', encoding='utf-8') as f:
    f.write(new_bot_code)

sz = os.path.getsize(out_path)
print(f"Generated '{out_path}' successfully! Size: {sz / 1024:.2f} KB")
