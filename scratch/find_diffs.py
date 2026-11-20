import re

with open('submissions/24125015_improve.py') as f:
    v7 = f.read()
with open('submissions/24125015_improve_v2.py') as f:
    v8 = f.read()

# Compare PARAMS
m7 = re.search(r'PARAMS = (\{.*?\})', v7, re.DOTALL)
m8 = re.search(r'PARAMS = (\{.*?\})', v8, re.DOTALL)
print("v7 PARAMS:", m7.group(1).replace('\n', ' '))
print("v8 PARAMS:", m8.group(1).replace('\n', ' '))

# Compare evaluate_int
e7 = re.search(r'def evaluate_int\([^)]*\):.*?(?=\n#|\ndef )', v7, re.DOTALL)
e8 = re.search(r'def evaluate_int\([^)]*\):.*?(?=\n#|\ndef )', v8, re.DOTALL)
if e7 and e8:
    print("\nevaluate_int same?", e7.group(0) == e8.group(0))
    if e7.group(0) != e8.group(0):
        print("v7 eval:\n", e7.group(0))
        print("v8 eval:\n", e8.group(0))
