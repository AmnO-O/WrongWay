import difflib

with open('submissions/24125015_improve.py') as f:
    v7_lines = f.readlines()
with open('submissions/24125015_improve_v2.py') as f:
    v8_lines = f.readlines()

print(f"v7 lines: {len(v7_lines)}, v8 lines: {len(v8_lines)}")
# Check root move generation or evaluate differences
for i, l in enumerate(v7_lines[:50]):
    if 'PARAMS' in l or 'EVAL_W' in l:
        print("v7:", l.strip())
for i, l in enumerate(v8_lines[:50]):
    if 'PARAMS' in l or 'EVAL_W' in l:
        print("v8:", l.strip())
