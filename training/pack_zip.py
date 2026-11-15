import os
import sys
import zlib
import base64
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from training.pure_web_relative_weights import PW1, PB1, PW2, PB2

pw1_arr = np.array(PW1, dtype=np.float16)
pb1_arr = np.array(PB1, dtype=np.float16)
pw2_arr = np.array(PW2, dtype=np.float16)
pb2_arr = np.array(PB2, dtype=np.float16)

raw_bytes = pw1_arr.tobytes() + pb1_arr.tobytes() + pw2_arr.tobytes() + pb2_arr.tobytes()
comp_bytes = zlib.compress(raw_bytes, level=9)
b64_str = base64.b64encode(comp_bytes).decode('ascii')

master_path = 'submissions/relative_hybrid_master.py'
zip_path = 'submissions/relative_hybrid_zip.py'

with open(master_path, 'r', encoding='utf-8') as f:
    master_code = f.read()

idx_start = master_code.find('PW1 = ')
idx_end = master_code.find('\nDELTA_MAP = ')

header_block = f'''import base64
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
'''

zip_code = master_code[:idx_start] + header_block + master_code[idx_end:]
with open(zip_path, 'w', encoding='utf-8') as f:
    f.write(zip_code)

print(f"[*] Repackaged {zip_path}: size = {os.path.getsize(zip_path)/1024:.1f} KB")
