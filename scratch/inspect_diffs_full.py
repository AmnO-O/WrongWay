import difflib

with open('submissions/24125015_improve.py') as f:
    v7_lines = f.readlines()
with open('submissions/24125015_improve_v2.py') as f:
    v8_lines = f.readlines()

diff = list(difflib.unified_diff(v7_lines, v8_lines, fromfile='v7', tofile='v8', n=1))
print(f"Total diff lines: {len(diff)}")
for line in diff:
    if line.startswith('---') or line.startswith('+++') or line.startswith('@@'):
        print(line.strip())
    elif any(kw in line for kw in ['def ', 'PARAMS', 'TIME_HARD', 'pick', 'root', 'evaluate', 'toggle', 'dist', 'oscillation']):
        print(line.strip()[:100])
