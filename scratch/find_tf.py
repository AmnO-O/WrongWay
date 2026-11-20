with open('submissions/24125015_improve_v2.py') as f:
    lines = f.readlines()
for i, l in enumerate(lines):
    if 'TF' in l:
        print(f"{i+1}: {l.strip()}")
