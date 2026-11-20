import re

for fname in ['submissions/24125015_improve.py', 'submissions/24125015_improve_v2.py']:
    with open(fname) as f:
        content = f.read()
    th = re.search(r'TIME_HARD\s*=\s*([0-9.]+)', content).group(1)
    tf = re.search(r'"TF":\s*([0-9.]+)', content).group(1)
    print(f"{fname}: TIME_HARD = {th}s, TF = {tf}")
