"""Label collected positions with champion policy logits and student features.

Example:
  python research/label_policy_teacher.py \
      --states data/policy_states.jsonl.gz \
      --model ../nn_frontier/champion.pt \
      --out data/policy_teacher.npz
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))

from policy_distill_common import (action_features, candidate_actions,
                                   canonical_action, encode20, load_agent,
                                   legal_wall_set, proposal_wall_score)


def flush_batch(model, device, tensors, metas, all_x, all_logits, offsets,
                agent, mode, teacher_top_walls, random_walls, seed):
    if not tensors:
        return
    batch = torch.from_numpy(np.stack(tensors)).to(device)
    with torch.inference_mode():
        logits = model(batch)[0].detach().cpu().numpy()
    for row, meta in zip(logits, metas):
        obs, st, goals, ranked, rotate, sample_id = meta
        if mode == "candidate":
            actions = [a for _, a in ranked]
            scores = {a: score for score, a in ranked}
        else:
            scores = {a: score for score, a in ranked}
            pawn_actions = [r * 9 + c for r, c in obs.get("legal_moves", [])]
            wall_actions = [81 + w for w in legal_wall_set(obs)]
            ordered_walls = sorted(
                wall_actions,
                key=lambda a: row[canonical_action(a, rotate)],
                reverse=True,
            )
            selected = list(pawn_actions)
            selected.extend(a for _, a in ranked if a not in selected)
            selected.extend(a for a in ordered_walls[:teacher_top_walls]
                            if a not in selected)
            remaining = [a for a in wall_actions if a not in selected]
            rng = random.Random(seed + sample_id * 1000003)
            rng.shuffle(remaining)
            selected.extend(remaining[:random_walls])
            actions = selected
            for action in actions:
                if action >= 81 and action not in scores:
                    score = proposal_wall_score(agent, st, 0, goals, action)
                    if score is not None:
                        scores[action] = score
        actions = [a for a in actions if a in scores or a < 81]
        features = [action_features(agent, st, 0, goals, a, scores.get(a, 0.0))
                    for a in actions]
        target = [float(row[canonical_action(a, rotate)]) for a in actions]
        all_x.extend(features)
        all_logits.extend(target)
        offsets.append(len(all_x))
    tensors.clear()
    metas.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--model", default="../nn_frontier/champion.pt")
    ap.add_argument("--agent", default="submissions/trong_mcts_v1.py")
    ap.add_argument("--out", default="data/policy_teacher.npz")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--wall-k", type=int, default=16)
    ap.add_argument("--mode", choices=("proposal", "candidate"), default="proposal",
                    help="proposal learns teacher top walls outside the heuristic set")
    ap.add_argument("--teacher-top-walls", type=int, default=12)
    ap.add_argument("--random-walls", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    device = torch.device(args.device)
    model = torch.jit.load(args.model, map_location=device).eval()
    agent = load_agent(ROOT / args.agent)

    tensors, metas = [], []
    all_x, all_logits, offsets = [], [], [0]
    seen = set()
    accepted = 0
    with gzip.open(args.states, "rt", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            obs = json.loads(line)
            # Ignore provenance fields when deduplicating positions.
            key_obj = {k: v for k, v in obs.items() if k not in ("game", "ply")}
            key = json.dumps(key_obj, sort_keys=True, separators=(",", ":"))
            if key in seen:
                continue
            seen.add(key)
            st, goals = agent.parse(obs)
            ranked = candidate_actions(agent, obs, st, goals, args.wall_k)
            if len(ranked) < 2:
                continue
            tensor, rotate = encode20(agent, obs, st, goals, side=0)
            tensors.append(tensor)
            metas.append((obs, st, goals, ranked, rotate, accepted))
            accepted += 1
            if len(tensors) >= args.batch_size:
                flush_batch(model, device, tensors, metas, all_x, all_logits, offsets,
                            agent, args.mode, args.teacher_top_walls,
                            args.random_walls, args.seed)
            if accepted % 100 == 0:
                print(f"{accepted} states | {len(all_x)} action rows", flush=True)
            if args.limit and accepted >= args.limit:
                break
    flush_batch(model, device, tensors, metas, all_x, all_logits, offsets,
                agent, args.mode, args.teacher_top_walls,
                args.random_walls, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X=np.asarray(all_x, dtype=np.float32),
        teacher_logits=np.asarray(all_logits, dtype=np.float32),
        offsets=np.asarray(offsets, dtype=np.int64),
    )
    print(f"wrote {out}: {len(offsets)-1} states, {len(all_x)} state-action rows")


if __name__ == "__main__":
    main()
