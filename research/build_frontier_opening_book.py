"""Build an aggregated exact-state opening book from Frontier search records."""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
from frontier_teacher import state_key
from policy_distill_common import load_agent


def mirror_action(action):
    if action < 81:
        row, col = divmod(action, 9)
        return row * 9 + (8 - col)
    wall = action - 81
    row, col = divmod(wall & 63, 8)
    return 81 + (64 if wall >= 64 else 0) + row * 8 + (7 - col)


def mirror_state(st, goals, agent):
    p0r, p0c = divmod(st[0], 9)
    p1r, p1c = divmod(st[1], 9)
    used = bd = br = 0
    for wall in range(128):
        if st[6] >> wall & 1:
            row, col = divmod(wall & 63, 8)
            mirrored = (64 if wall >= 64 else 0) + row * 8 + (7 - col)
            used |= 1 << mirrored
            bd |= agent.WD[mirrored]
            br |= agent.WR[mirrored]
    return (p0r * 9 + 8 - p0c, p1r * 9 + 8 - p1c,
            st[2], st[3], bd, br, used), goals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--out", default="data/frontier_opening_book.json")
    ap.add_argument("--max-ply", type=int, default=18)
    ap.add_argument("--min-simulations", type=int, default=64)
    ap.add_argument("--min-visit-share", type=float, default=.30)
    ap.add_argument("--min-visit-share-odd", type=float, default=None)
    ap.add_argument("--min-abs-value", type=float, default=0.0)
    ap.add_argument("--min-occurrences", type=int, default=1)
    ap.add_argument("--max-entries", type=int, default=0,
                    help="keep the most reliable N entries after mirroring; 0 keeps all")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--agent", default="submissions/trong_mcts_v1.py")
    args = ap.parse_args()

    files = []
    for pattern in args.data:
        files.extend(sorted(glob.glob(pattern)))
    if not files:
        raise SystemExit("no --data files matched")
    agent = load_agent(ROOT / args.agent)

    roots = {}
    raw_parity = Counter()
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                record = json.loads(line)
                if (record["ply"] > args.max_ply or
                        record["simulations"] < args.min_simulations or
                        abs(record["search_value"]) < args.min_abs_value):
                    continue
                raw_parity[record["ply"] & 1] += 1
                root = roots.setdefault(record["key"], {
                    "st": tuple(record["st"]), "goals": tuple(record["goals"]),
                    "ply": record["ply"], "occurrences": 0, "simulations": 0,
                    "visits": defaultdict(int), "q_sum": defaultdict(float),
                    "q_weight": defaultdict(int),
                })
                root["occurrences"] += 1
                root["simulations"] += record["simulations"]
                root["ply"] = min(root["ply"], record["ply"])
                for action in record["actions"]:
                    aid = action["action"]
                    visits = max(0, int(action["visits"]))
                    root["visits"][aid] += visits
                    root["q_sum"][aid] += float(action["q"]) * max(1, visits)
                    root["q_weight"][aid] += max(1, visits)

    candidates = []
    kept_parity = Counter()
    for key, root in roots.items():
        if root["occurrences"] < args.min_occurrences:
            continue
        total = sum(root["visits"].values())
        if total <= 0:
            continue
        action = max(root["visits"], key=lambda aid: root["visits"][aid])
        share = root["visits"][action] / total
        threshold = (args.min_visit_share_odd
                     if root["ply"] & 1 and args.min_visit_share_odd is not None
                     else args.min_visit_share)
        if share < threshold:
            continue
        kept_parity[root["ply"] & 1] += 1
        q = root["q_sum"][action] / root["q_weight"][action]
        item = {"action": action, "share": share, "q": q,
                "simulations": root["simulations"], "ply": root["ply"],
                "occurrences": root["occurrences"], "visits": root["visits"][action]}
        reliability = (root["occurrences"] > 1, root["visits"][action], share,
                       -root["ply"])
        candidates.append((reliability, key, item))
        if args.mirror:
            mst, mgoals = mirror_state(root["st"], root["goals"], agent)
            mirrored = dict(item)
            mirrored["action"] = mirror_action(action)
            candidates.append((reliability, state_key(mst, mgoals), mirrored))

    dedup = {}
    for reliability, key, item in candidates:
        old = dedup.get(key)
        if old is None or reliability > old[0]:
            dedup[key] = (reliability, item)
    ranked = sorted(dedup.items(), key=lambda pair: pair[1][0], reverse=True)
    if args.max_entries:
        ranked = ranked[:args.max_entries]
    book = {key: packed[1] for key, packed in ranked}

    if not raw_parity[0] or not raw_parity[1]:
        print(f"WARNING: records cover only one ply parity: {dict(raw_parity)}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"entries": book}, separators=(",", ":")),
                   encoding="utf-8")
    by_ply = Counter(item["ply"] for item in book.values())
    print(f"wrote {out}: {len(book)} entries; roots={len(roots)} "
          f"raw_parity={dict(raw_parity)} kept={dict(kept_parity)}")
    print("entries by ply:", dict(sorted(by_ply.items())))


if __name__ == "__main__":
    main()
