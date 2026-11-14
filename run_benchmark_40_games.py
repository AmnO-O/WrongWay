"""Tournament Benchmark: 20 Games vs alpha_beta_master & 20 Games vs web_bot_hard.
Total 40 matches, balanced P0/P1 seats, multi-process parallel execution.
"""
import sys
import os
import time
from pathlib import Path
import concurrent.futures

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import environment
import submissions.relative_hybrid_master as hybrid_bot
import submissions.alpha_beta_master as ab_bot
import submissions.web_bot_hard as web_bot_hard

def run_single_match(game_idx: int, opponent_name: str, total_games: int):
    t0 = time.perf_counter()
    hybrid_is_p0 = (game_idx % 2 == 0)

    env = environment.Environment(max_turns=300, starting_player=0)
    obs = env.get_observation()

    turn_count = 0
    while not env.done and turn_count < 180:
        turn_count += 1
        cur_p = env.current_player
        is_hybrid_turn = (cur_p == 0 and hybrid_is_p0) or (cur_p == 1 and not hybrid_is_p0)

        if is_hybrid_turn:
            act = hybrid_bot.choose_action(obs)
        else:
            if opponent_name == "alpha_beta_master":
                act = ab_bot.choose_action(obs)
            else:
                act = web_bot_hard.choose_action(obs)

        env.step(act)
        if not env.done:
            obs = env.get_observation()

    winner = env.winner
    hybrid_win = (winner == 0 and hybrid_is_p0) or (winner == 1 and not hybrid_is_p0)
    dur = time.perf_counter() - t0

    seat = "P0 (First)" if hybrid_is_p0 else "P1 (Second)"
    result = "WIN" if hybrid_win else "LOSS"
    log = f"[{opponent_name[:10]}] Match {game_idx+1:2d}/{total_games:2d} | Hybrid as {seat:11s} => {result:4s} in {turn_count:2d} turns ({dur:.1f}s)"

    return {
        "opponent": opponent_name,
        "hybrid_win": hybrid_win,
        "hybrid_is_p0": hybrid_is_p0,
        "turns": turn_count,
        "duration": dur,
        "log": log
    }

def benchmark_suite():
    num_games = 20
    opponents = ["alpha_beta_master", "web_bot_hard"]
    workers = min(10, os.cpu_count() or 4)

    print("=" * 72)
    print(f"[*] STARTING 40-GAME BENCHMARK SUITE ({workers} Parallel Workers)")
    print(f"    • 20 Games vs submissions.alpha_beta_master (10 P0, 10 P1)")
    print(f"    • 20 Games vs submissions.web_bot_hard      (10 P0, 10 P1)")
    print("=" * 72)
    t_start = time.perf_counter()

    results = {opp: [] for opp in opponents}

    for opp in opponents:
        print(f"\n--- Running 20 Games vs {opp} ---")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(run_single_match, i, opp, num_games) for i in range(num_games)]
            for f in concurrent.futures.as_completed(futures):
                res = f.result()
                print("  " + res["log"], flush=True)
                results[opp].append(res)

    t_total = time.perf_counter() - t_start

    print("\n" + "=" * 72)
    print(f"[*] FINAL BENCHMARK RESULTS (Finished in {t_total:.1f}s / {t_total/60:.2f} mins)")
    print("=" * 72)

    for opp in opponents:
        opp_res = results[opp]
        total_wins = sum(1 for r in opp_res if r["hybrid_win"])
        p0_wins = sum(1 for r in opp_res if r["hybrid_win"] and r["hybrid_is_p0"])
        p1_wins = sum(1 for r in opp_res if r["hybrid_win"] and not r["hybrid_is_p0"])
        avg_turns = sum(r["turns"] for r in opp_res) / len(opp_res)
        avg_time = sum(r["duration"] for r in opp_res) / len(opp_res)

        print(f"\n[+] VS {opp.upper()}:")
        print(f"    • Overall Win Rate : {total_wins}/{num_games} ({total_wins*100/num_games:.1f}%)")
        print(f"    • As P0 (White/1st): {p0_wins}/10 ({p0_wins*10:.1f}%)")
        print(f"    • As P1 (Black/2nd): {p1_wins}/10 ({p1_wins*10:.1f}%)")
        print(f"    • Average Turns    : {avg_turns:.1f} turns")
        print(f"    • Average Game Time: {avg_time:.1f}s")

    print("\n" + "=" * 72)

if __name__ == "__main__":
    benchmark_suite()
