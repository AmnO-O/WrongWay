"""Generate Frontier MCTS visit/Q records by relabeling or self-play."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

from frontier_teacher import FrontierTeacher, perspective, state_key
from policy_distill_common import load_agent


def write_record(fh, st, goals, game, ply, result):
    fh.write(json.dumps({"st": list(st), "goals": list(goals), "game": game,
                         "ply": ply, "key": state_key(st, goals),
                         **result}, separators=(",", ":")) + "\n")


def relabel(args, teacher, agent, fh):
    seen = set(); count = 0; unique_index = 0
    with gzip.open(args.states, "rt", encoding="utf-8") as src:
        for line in src:
            obs = json.loads(line); st, goals = agent.parse(obs)
            key = state_key(st, goals)
            if key in seen:
                continue
            seen.add(key)
            if unique_index < args.offset:
                unique_index += 1
                continue
            unique_index += 1
            result = teacher.search(st, 0, goals, args.simulations)
            write_record(fh, st, goals, int(obs.get("game", 0)),
                         int(obs.get("ply", obs.get("turn", 0))), result)
            count += 1
            if count % 25 == 0:
                print(f"{count} states searched", flush=True)
            if args.limit and count >= args.limit:
                break
    return count


def selfplay(args, teacher, agent, fh):
    import environment
    rng = random.Random(args.seed); import numpy as np
    nrng = np.random.default_rng(args.seed); count = 0
    for game in range(args.games):
        obs = environment.Environment(max_turns=args.max_turns).get_observation()
        st, goals = agent.parse(obs); side = 0; ply = 0
        while agent.terminal(st, goals) < 0 and ply < args.max_turns:
            result = teacher.search(st, side, goals, args.simulations,
                                    args.noise_frac if ply < args.noise_plies else 0.0,
                                    args.dirichlet_alpha, nrng)
            pst, pgoals = perspective(st, side, goals)
            # Keep every opening ply so the exact-state book covers both the
            # first and second player.  After the opening, stagger the sampling
            # parity by game instead of silently recording only side 0.
            sample_offset = (args.sample_offset if args.sample_offset >= 0 else
                             game % args.sample_every)
            if (ply <= args.record_all_through or
                    ply % args.sample_every == sample_offset):
                write_record(fh, pst, pgoals, args.seed + game, ply, result)
                count += 1
            stats = result["actions"]
            if ply < args.temperature_plies:
                weights = [max(0, x["visits"]) for x in stats]
                action = rng.choices([x["action"] for x in stats], weights=weights, k=1)[0]
            else:
                action = result["best_action"]
            st = agent.apply(st, side, action); side = 1 - side; ply += 1
        print(f"game {game+1}/{args.games} | ply {ply} | records {count}", flush=True)
    return count


def selfplay_batched(args, teacher, agent, fh):
    """Vectorized self-play: one neural batch contains one leaf per game."""
    import environment
    import numpy as np
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    count = 0
    for batch_start in range(0, args.games, args.batch_games):
        size = min(args.batch_games, args.games - batch_start)
        games = []
        for offset in range(size):
            obs = environment.Environment(max_turns=args.max_turns).get_observation()
            st, goals = agent.parse(obs)
            games.append({"st": st, "goals": goals, "side": 0, "ply": 0,
                          "game": batch_start + offset})
        while games:
            positions = [(g["st"], g["side"], g["goals"]) for g in games]
            # All active games advance in lock-step, hence share the same ply.
            ply = games[0]["ply"]
            results = teacher.search_batch(
                positions, args.simulations,
                args.noise_frac if ply < args.noise_plies else 0.0,
                args.dirichlet_alpha, nrng,
            )
            next_games = []
            for g, result in zip(games, results):
                pst, pgoals = perspective(g["st"], g["side"], g["goals"])
                sample_offset = (args.sample_offset if args.sample_offset >= 0 else
                                 g["game"] % args.sample_every)
                if (g["ply"] <= args.record_all_through or
                        g["ply"] % args.sample_every == sample_offset):
                    write_record(fh, pst, pgoals, args.seed + g["game"],
                                 g["ply"], result)
                    count += 1
                stats = result["actions"]
                if g["ply"] < args.temperature_plies:
                    weights = [max(0, item["visits"]) for item in stats]
                    action = rng.choices([item["action"] for item in stats],
                                         weights=weights, k=1)[0]
                else:
                    action = result["best_action"]
                g["st"] = agent.apply(g["st"], g["side"], action)
                g["side"] = 1 - g["side"]
                g["ply"] += 1
                if (agent.terminal(g["st"], g["goals"]) < 0 and
                        g["ply"] < args.max_turns):
                    next_games.append(g)
            games = next_games
        done = batch_start + size
        print(f"games {done}/{args.games} | records {count}", flush=True)
    return count


def refine(args, teacher, agent, fh):
    candidates=[]
    with gzip.open(args.search_records,"rt",encoding="utf-8") as src:
        for line in src:
            r=json.loads(line);total=max(1,sum(x["visits"] for x in r["actions"]));share=max(x["visits"] for x in r["actions"])/total
            qs=sorted((x["q"] for x in r["actions"] if x["visits"]>0),reverse=True);margin=qs[0]-qs[1] if len(qs)>1 else 1.
            if share<=args.hard_max_share or margin<=args.hard_max_q_margin:
                candidates.append((share+margin,r))
    candidates.sort(key=lambda x:x[0]);count=0
    selected=candidates[args.offset:]
    for _,r in selected:
        st=tuple(r["st"]);goals=tuple(r["goals"]);result=teacher.search(st,0,goals,args.simulations)
        write_record(fh,st,goals,int(r.get("game",0)),int(r.get("ply",0)),result);count+=1
        if count%10==0:print(f"{count} hard states refined",flush=True)
        if args.limit and count>=args.limit:break
    return count


def relabel_records_batched(args, teacher, fh):
    """Deduplicate prior records and re-search every root without exploration noise."""
    seen = set(); records = []
    with gzip.open(args.search_records, "rt", encoding="utf-8") as src:
        for line in src:
            record = json.loads(line)
            if record["ply"] > args.record_max_ply or record["key"] in seen:
                continue
            seen.add(record["key"])
            records.append(record)
    records = records[args.offset:]
    if args.limit:
        records = records[:args.limit]
    count = 0
    for start in range(0, len(records), args.batch_games):
        batch = records[start:start + args.batch_games]
        positions = [(tuple(r["st"]), 0, tuple(r["goals"])) for r in batch]
        results = teacher.search_batch(positions, args.simulations)
        for record, result in zip(batch, results):
            write_record(fh, tuple(record["st"]), tuple(record["goals"]),
                         int(record.get("game", 0)), int(record["ply"]), result)
            count += 1
        print(f"relabelled {count}/{len(records)} roots", flush=True)
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("relabel", "selfplay", "refine", "relabel-records"), default="relabel")
    ap.add_argument("--states", help="jsonl.gz from collect_policy_states (relabel mode)")
    ap.add_argument("--search-records",help="prior Frontier jsonl.gz (refine mode)")
    ap.add_argument("--model", default="../nn_frontier/champion.pt")
    ap.add_argument("--agent", default="submissions/trong_mcts_v1.py")
    ap.add_argument("--out", default="data/frontier_search_001.jsonl.gz")
    ap.add_argument("--simulations", type=int, default=64)
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset",type=int,default=0,
                    help="skip unique input states (relabel) or sorted hard states (refine)")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--batch-games", type=int, default=1,
                    help="batch neural leaves across this many self-play games")
    ap.add_argument("--max-turns", type=int, default=200)
    ap.add_argument("--sample-every", type=int, default=2)
    ap.add_argument("--sample-offset", type=int, default=-1,
                    help="sampling residue; -1 alternates residues between games")
    ap.add_argument("--record-all-through", type=int, default=16,
                    help="record every ply through this opening ply (use -1 to disable)")
    ap.add_argument("--record-max-ply", type=int, default=16,
                    help="maximum input ply for relabel-records mode")
    ap.add_argument("--temperature-plies", type=int, default=8)
    ap.add_argument("--noise-plies", type=int, default=16)
    ap.add_argument("--noise-frac", type=float, default=0.25)
    ap.add_argument("--dirichlet-alpha", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hard-max-share",type=float,default=0.55)
    ap.add_argument("--hard-max-q-margin",type=float,default=0.10)
    args = ap.parse_args()
    if args.sample_every < 1:
        raise SystemExit("--sample-every must be >= 1")
    if args.sample_offset >= args.sample_every:
        raise SystemExit("--sample-offset must be -1 or smaller than --sample-every")
    if args.mode == "relabel" and not args.states:
        raise SystemExit("--states is required in relabel mode")
    if args.mode in ("refine", "relabel-records") and not args.search_records:
        raise SystemExit("--search-records is required in refine/relabel-records mode")
    agent = load_agent(ROOT / args.agent)
    teacher = FrontierTeacher(agent, args.model, args.device, args.threads, args.c_puct)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        count = (relabel(args, teacher, agent, fh) if args.mode == "relabel" else
                 refine(args,teacher,agent,fh) if args.mode == "refine" else
                 relabel_records_batched(args,teacher,fh) if args.mode == "relabel-records" else
                 selfplay_batched(args,teacher,agent,fh) if args.batch_games>1 else
                 selfplay(args, teacher, agent, fh))
    print(f"wrote {out}: {count} searched states")


if __name__ == "__main__":
    main()
