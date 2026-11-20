"""Label collected WrongWay positions with champion.pt value targets."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))

from policy_distill_common import encode20, load_agent
from value_distill_common import value_features


def flush(model, device, tensors, features, games, plies, out_x, out_y, out_g, out_p):
    if not tensors:
        return
    batch = torch.from_numpy(np.stack(tensors)).to(device)
    with torch.inference_mode():
        result = model(batch)
        values = result[1].reshape(-1).detach().cpu().numpy()
    out_x.extend(features)
    out_y.extend(float(v) for v in values)
    out_g.extend(games)
    out_p.extend(plies)
    tensors.clear(); features.clear(); games.clear(); plies.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--model", default="../nn_frontier/champion.pt")
    ap.add_argument("--agent", default="submissions/trong_mcts_v1.py")
    ap.add_argument("--out", default="data/value_teacher_001.npz")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    device = torch.device(args.device)
    model = torch.jit.load(args.model, map_location=device).eval()
    agent = load_agent(ROOT / args.agent)

    tensors, feats, games, plies = [], [], [], []
    X, Y, G, P = [], [], [], []
    seen = set()
    accepted = 0
    with gzip.open(args.states, "rt", encoding="utf-8") as fh:
        for line in fh:
            obs = json.loads(line)
            key_obj = {k: v for k, v in obs.items() if k not in ("game", "ply")}
            key = json.dumps(key_obj, sort_keys=True, separators=(",", ":"))
            if key in seen:
                continue
            seen.add(key)
            st, goals = agent.parse(obs)
            tensor, _ = encode20(agent, obs, st, goals, side=0)
            tensors.append(tensor)
            feats.append(value_features(agent, st, 0, goals))
            games.append(int(obs.get("game", accepted)))
            plies.append(int(obs.get("ply", obs.get("turn", 0))))
            accepted += 1
            if len(tensors) >= args.batch_size:
                flush(model, device, tensors, feats, games, plies, X, Y, G, P)
            if accepted % 250 == 0:
                print(f"{accepted} value labels", flush=True)
            if args.limit and accepted >= args.limit:
                break
    flush(model, device, tensors, feats, games, plies, X, Y, G, P)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=np.asarray(X, np.float32), y=np.asarray(Y, np.float32),
                        game=np.asarray(G, np.int32), ply=np.asarray(P, np.int16))
    print(f"wrote {out}: {len(Y)} states | value mean={np.mean(Y):.4f} "
          f"std={np.std(Y):.4f} range=[{np.min(Y):.4f},{np.max(Y):.4f}]")


if __name__ == "__main__":
    main()
