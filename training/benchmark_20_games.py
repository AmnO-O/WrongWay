"""Benchmark 20 games between neural_master and alpha_beta_master."""

import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arena import run_match

def main():
    p1 = "submissions/neural_master.py"
    p2 = "submissions/alpha_beta_master.py"
    num_games = 20

    print("=" * 70)
    print(f"[*] Starting 20-Game Tournament: neural_master vs alpha_beta_master")
    print("=" * 70)

    wins_neural = 0
    wins_alpha = 0
    draws = 0

    t_start = perf_counter()

    for i in range(num_games):
        # Alternate sides: even games neural is P0, odd games alpha is P0
        if i % 2 == 0:
            winner = run_match(p1, p2, starting_player=0, seed=i)["winner"]
            # P0 is neural, P1 is alpha
            if winner == 0:
                wins_neural += 1
                result = "neural_master (P0) WON"
            elif winner == 1:
                wins_alpha += 1
                result = "alpha_beta_master (P1) WON"
            else:
                draws += 1
                result = "DRAW"
        else:
            winner = run_match(p2, p1, starting_player=0, seed=i)["winner"]
            # P0 is alpha, P1 is neural
            if winner == 1:
                wins_neural += 1
                result = "neural_master (P1) WON"
            elif winner == 0:
                wins_alpha += 1
                result = "alpha_beta_master (P0) WON"
            else:
                draws += 1
                result = "DRAW"

        print(f"  Game {i+1:2d}/20 | {result} | Current Score: Neural {wins_neural} - {wins_alpha} Alpha")

    total_time = perf_counter() - t_start
    print("=" * 70)
    print(f"[+] Tournament Finished in {total_time:.1f}s!")
    print(f"    neural_master:     {wins_neural} wins ({wins_neural/num_games*100:.1f}%)")
    print(f"    alpha_beta_master: {wins_alpha} wins ({wins_alpha/num_games*100:.1f}%)")
    if draws > 0:
        print(f"    Draws:             {draws}")
    print("=" * 70)

if __name__ == "__main__":
    main()
