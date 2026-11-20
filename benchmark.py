#!/usr/bin/env python3
"""Benchmark and stress-test an agent against multiple opponents over many seeds.

Features:
- Automatic fair side swapping (50% Player 0, 50% Player 1).
- Distinct seed per game for true robustness testing.
- Tracks exact seeds of losses, draws, timeouts, and errors for easy reproduction.
- Optional automatic saving of failed match logs for inspection in viewer.html.
- Beautiful summary tables with official tournament scoring metrics.
"""

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Any

# Import from current directory
from arena import resolve_player, run_match, save_json

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark an agent across multiple opponents and seeds with fair side swapping."
    )
    parser.add_argument(
        "--agent", "-a", required=True,
        help="Agent under test (file path or name in submissions/)"
    )
    parser.add_argument(
        "--opponents", "-o", nargs="+", default=["greedy", "wall_builder", "random_agent"],
        help="Opponents to test against (default: greedy wall_builder random_agent)"
    )
    parser.add_argument(
        "--games", "-n", type=int, default=50,
        help="Number of games per opponent (default: 50, will be split 50/50 between P0 and P1)"
    )
    parser.add_argument(
        "--seed-start", type=int, default=0,
        help="Starting seed integer (default: 0)"
    )
    parser.add_argument(
        "--timeout", type=float, default=1.0,
        help="Seconds per action limit (default: 1.0)"
    )
    parser.add_argument(
        "--max-turns", type=int, default=500,
        help="Max turns per game before draw (default: 500)"
    )
    parser.add_argument(
        "--save-losses", type=Path, default=ROOT / "logs" / "failures",
        help="Folder to save JSON logs of lost/drawn games for viewer.html (default: logs/failures/)"
    )
    parser.add_argument(
        "--workers", "-w", type=int, default=1,
        help="Number of concurrent worker threads (default: 1)"
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="Only display the final summary table"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        agent_path = resolve_player(args.agent)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    opponents_paths = []
    for opp in args.opponents:
        try:
            opponents_paths.append(resolve_player(opp))
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    agent_name = agent_path.stem
    games_per_opp = max(2, args.games if args.games % 2 == 0 else args.games + 1)

    print("=" * 72)
    print(f"  WRONGWAY BENCHMARK & ROBUSTNESS TEST")
    print(f"  Agent under test: {agent_name} ({agent_path.name})")
    print(f"  Opponents:        {', '.join(p.stem for p in opponents_paths)}")
    print(f"  Games/Opponent:   {games_per_opp} ({games_per_opp // 2} as P0, {games_per_opp // 2} as P1)")
    print(f"  Seeds range:      {args.seed_start} .. {args.seed_start + games_per_opp - 1}")
    print(f"  Timeout/action:   {args.timeout}s")
    print(f"  Workers:          {args.workers}")
    if args.save_losses:
        print(f"  Loss log dir:     {args.save_losses}")
    print("=" * 72)

    total_start_time = time.time()
    grand_stats = {
        "wins": 0, "draws": 0, "losses": 0,
        "wins_p0": 0, "games_p0": 0,
        "wins_p1": 0, "games_p1": 0,
        "timeouts": 0, "invalids": 0, "errors": 0,
        "total_games": 0,
    }

    reproduce_items = []

    for opp_path in opponents_paths:
        opp_name = opp_path.stem
        print(f"\n[+] Testing against: {opp_name} ({games_per_opp} games)...")

        opp_stats = {
            "wins": 0, "draws": 0, "losses": 0,
            "wins_p0": 0, "games_p0": 0,
            "wins_p1": 0, "games_p1": 0,
            "timeouts": 0, "invalids": 0, "errors": 0,
            "losses_info": [],
        }

        def run_one_game(i):
            seed = args.seed_start + i
            as_p0 = (i % 2 == 0)

            if as_p0:
                p1_file, p2_file = agent_path, opp_path
                my_slot = 0
                opp_slot = 1
            else:
                p1_file, p2_file = opp_path, agent_path
                my_slot = 1
                opp_slot = 0

            # Run single match
            t_match_start = time.time()
            result = run_match(
                p1_file, p2_file,
                timeout=args.timeout,
                max_turns=args.max_turns,
                seed=seed,
                starting_player=0
            )
            elapsed = time.time() - t_match_start
            return i, seed, as_p0, p1_file, p2_file, my_slot, opp_slot, elapsed, result

        completed_count = 0
        def handle_result(item):
            nonlocal completed_count
            completed_count += 1
            i, seed, as_p0, p1_file, p2_file, my_slot, opp_slot, elapsed, result = item

            if as_p0:
                opp_stats["games_p0"] += 1
                grand_stats["games_p0"] += 1
            else:
                opp_stats["games_p1"] += 1
                grand_stats["games_p1"] += 1

            winner = result["winner"]
            my_stats = result["stats"][my_slot]
            turns = result["total_turns"]

            # Check timeouts / invalids
            if my_stats["timeout"] > 0:
                opp_stats["timeouts"] += my_stats["timeout"]
                grand_stats["timeouts"] += my_stats["timeout"]
            if my_stats["invalid"] > 0:
                opp_stats["invalids"] += my_stats["invalid"]
                grand_stats["invalids"] += my_stats["invalid"]
            if my_stats["error"] > 0:
                opp_stats["errors"] += my_stats["error"]
                grand_stats["errors"] += my_stats["error"]

            outcome = ""
            if winner == my_slot:
                opp_stats["wins"] += 1
                grand_stats["wins"] += 1
                if as_p0:
                    opp_stats["wins_p0"] += 1
                    grand_stats["wins_p0"] += 1
                else:
                    opp_stats["wins_p1"] += 1
                    grand_stats["wins_p1"] += 1
                outcome = "WIN"
            elif winner is None:
                opp_stats["draws"] += 1
                grand_stats["draws"] += 1
                outcome = "DRAW"
            else:
                opp_stats["losses"] += 1
                grand_stats["losses"] += 1
                outcome = "LOSS"

            side_str = "P0 (First)" if as_p0 else "P1 (Second)"

            # If lost or drawn or had issues, record reproduction info
            if outcome != "WIN" or my_stats["timeout"] > 0 or my_stats["invalid"] > 0:
                log_file = None
                if args.save_losses:
                    args.save_losses.mkdir(parents=True, exist_ok=True)
                    log_file = args.save_losses / f"{agent_name}_vs_{opp_name}_seed{seed}_{side_str[:2]}.json"
                    save_json(log_file, result)

                repro_entry = {
                    "opponent": opp_name,
                    "seed": seed,
                    "side": side_str,
                    "outcome": outcome,
                    "turns": turns,
                    "reason": result["reason"],
                    "timeouts": my_stats["timeout"],
                    "invalids": my_stats["invalid"],
                    "log_file": str(log_file) if log_file else None,
                    "p1": p1_file.stem,
                    "p2": p2_file.stem,
                }
                reproduce_items.append(repro_entry)

            if not args.quiet:
                status_char = "✓" if outcome == "WIN" else ("-" if outcome == "DRAW" else "✗")
                print(f"  [{completed_count:3d}/{games_per_opp}] (Game {i+1:3d}) Seed {seed:4d} | {side_str:10s} | {status_char} {outcome:4s} in {turns:3d} turns ({elapsed:0.2f}s)"
                      + (f" [TIMEOUTS: {my_stats['timeout']}]" if my_stats['timeout'] else ""))

        if args.workers > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(run_one_game, i) for i in range(games_per_opp)]
                for future in as_completed(futures):
                    handle_result(future.result())
        else:
            for i in range(games_per_opp):
                handle_result(run_one_game(i))

        grand_stats["total_games"] += games_per_opp

        # Subtotal for this opponent
        w = opp_stats["wins"]
        d = opp_stats["draws"]
        l = opp_stats["losses"]
        score = (3 * w + d) / (3 * games_per_opp) * 100
        p0_rate = (opp_stats["wins_p0"] / opp_stats["games_p0"] * 100) if opp_stats["games_p0"] else 0
        p1_rate = (opp_stats["wins_p1"] / opp_stats["games_p1"] * 100) if opp_stats["games_p1"] else 0
        print(f"  -> Result vs {opp_name}: {w}W - {d}D - {l}L | WinRate: {w/games_per_opp*100:0.1f}% | Score: {score:0.1f}%")
        print(f"     P0 WinRate: {p0_rate:0.1f}% | P1 WinRate: {p1_rate:0.1f}% | Timeouts: {opp_stats['timeouts']}")

    total_time = time.time() - total_start_time

    # ================= FINAL SUMMARY REPORT =================
    total_g = grand_stats["total_games"]
    gw = grand_stats["wins"]
    gd = grand_stats["draws"]
    gl = grand_stats["losses"]
    gscore = (3 * gw + gd) / (3 * total_g) * 100 if total_g else 0

    print("\n" + "=" * 72)
    print(f"                   OVERALL BENCHMARK RESULTS")
    print("=" * 72)
    print(f"Total Matches:    {total_g} games across {len(opponents_paths)} opponents in {total_time:0.1f}s")
    print(f"Record:           {gw} WINS  |  {gd} DRAWS  |  {gl} LOSSES")
    print(f"Overall Win Rate: {gw / total_g * 100:0.2f}%")
    print(f"Tournament Score: {gscore:0.2f} / 100.0 pts  (formula: [3W + D] / 3N)")
    print("-" * 72)
    p0_all = (grand_stats['wins_p0'] / grand_stats['games_p0'] * 100) if grand_stats['games_p0'] else 0
    p1_all = (grand_stats['wins_p1'] / grand_stats['games_p1'] * 100) if grand_stats['games_p1'] else 0
    print(f"Player 0 (Going First) Win Rate:  {p0_all:0.2f}% ({grand_stats['wins_p0']}/{grand_stats['games_p0']})")
    print(f"Player 1 (Going Second) Win Rate: {p1_all:0.2f}% ({grand_stats['wins_p1']}/{grand_stats['games_p1']})")
    print("-" * 72)
    print(f"Reliability Check: Timeouts: {grand_stats['timeouts']} | Invalids: {grand_stats['invalids']} | Errors: {grand_stats['errors']}")
    if grand_stats['timeouts'] == 0 and grand_stats['invalids'] == 0 and grand_stats['errors'] == 0:
        print(">> EXCELLENT: 100% clean execution with zero timeouts or invalid moves! <<")
    else:
        print(">> WARNING: Some games had timeouts or invalid actions! Check details below. <<")
    print("=" * 72)

    # Detailed Reproduction Section
    if reproduce_items:
        print("\n" + "!" * 72)
        print(f"  REPRODUCTION LIST: {len(reproduce_items)} games were not won (Loss/Draw/Timeout)")
        print("  Use the commands below to replay and debug the exact seeds:")
        print("!" * 72)
        for idx, item in enumerate(reproduce_items[:20], 1):  # Show up to 20
            p1_str = item["p1"]
            p2_str = item["p2"]
            seed_str = item["seed"]
            print(f"\n[{idx}] {item['outcome']} vs {item['opponent']} as {item['side']} (Seed {seed_str}) - Reason: {item['reason']}")
            print(f"    Reproduce CLI:")
            print(f"      py -3 arena.py -p1 {p1_str} -p2 {p2_str} --seed {seed_str} --render --delay 0.2")
            if item["log_file"]:
                print(f"    Inspect in viewer.html:")
                print(f"      File saved at: {item['log_file']}")
        if len(reproduce_items) > 20:
            print(f"\n... and {len(reproduce_items) - 20} more non-win games.")
        print("=" * 72)
    else:
        print("\n🎉 PERFECT RUN! Won 100% of all games across all seeds without a single loss or timeout!")
        print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
