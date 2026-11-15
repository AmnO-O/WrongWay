"""Parallel 10-Game Rematch Benchmark: relative_hybrid_zip vs web_bot_hard."""

import os
import sys
import time
from pathlib import Path
import concurrent.futures

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import environment
import submissions.relative_hybrid_zip as hybrid
import submissions.web_bot_hard as web

def play_one_game(game_id):
    hybrid_p = game_id % 2
    env = environment.Environment(max_turns=300, starting_player=0)
    obs = env.get_observation()
    turns = 0

    while not env.done and turns < 150:
        turns += 1
        if env.current_player == hybrid_p:
            act = hybrid.choose_action(obs)
        else:
            act = web.choose_action(obs)
        env.step(act)
        if not env.done:
            obs = env.get_observation()

    won = (env.winner == hybrid_p)
    return {
        "game_id": game_id + 1,
        "hybrid_player": hybrid_p,
        "winner": env.winner,
        "hybrid_won": won,
        "turns": turns
    }

def main():
    num_games = 10
    print("=" * 65)
    print(f"[*] RUNNING 10-GAME REMATCH: relative_hybrid_zip vs web_bot_hard")
    print(f"    5 matches as Player 0 (First), 5 matches as Player 1 (Second)")
    print("=" * 65, flush=True)

    t0 = time.perf_counter()
    workers = min(10, os.cpu_count() or 4)

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(play_one_game, i) for i in range(num_games)]
        for f in concurrent.futures.as_completed(futures):
            res = f.result()
            results.append(res)
            status = "WIN 🏆" if res["hybrid_won"] else "LOSS ❌"
            p_str = f"P{res['hybrid_player']}"
            print(f"  Game {res['game_id']:2d}: Hybrid is {p_str} | Winner: P{res['winner']} | {status} ({res['turns']} turns)", flush=True)

    results.sort(key=lambda x: x["game_id"])
    wins = sum(1 for r in results if r["hybrid_won"])
    p0_wins = sum(1 for r in results if r["hybrid_player"] == 0 and r["hybrid_won"])
    p1_wins = sum(1 for r in results if r["hybrid_player"] == 1 and r["hybrid_won"])
    elapsed = time.perf_counter() - t0

    print("=" * 65)
    print(f"[+] REMATCH COMPLETED IN {elapsed:.1f}s!")
    print(f"    Total Score: {wins}/{num_games} ({wins*100.0/num_games:.1f}%)")
    print(f"    • As Player 0 (Đi trước): {p0_wins}/5 ({p0_wins*20.0:.1f}%)")
    print(f"    • As Player 1 (Đi sau):   {p1_wins}/5 ({p1_wins*20.0:.1f}%)")
    print("=" * 65)

if __name__ == "__main__":
    main()
