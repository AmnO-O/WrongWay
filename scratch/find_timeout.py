import json

with open('logs/failures/24125015_improve_vs_web_bot_hard_seed6_P0.json', 'r', encoding='utf-8') as f:
    d = json.load(f)

for t in d['turns']:
    if t.get('status') == 'timeout' or t.get('elapsed', 0) >= 0.8:
        print(f"Turn {t['turn']} Player {t['player']}: status={t['status']}, elapsed={t['elapsed']}, reason={t.get('reason')}")
