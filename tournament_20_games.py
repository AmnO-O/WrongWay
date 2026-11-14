from arena import run_match
import sys
from time import perf_counter

def run_20_game_tournament():
    p_hybrid = "submissions/relative_hybrid_master.py"
    p_ab = "submissions/alpha_beta_master.py"
    
    scores = {"hybrid_master": 0, "alpha_beta_master": 0}
    p0_wins = 0
    p1_wins = 0
    
    num_games = 20
    print(f"=== TOURNAMENT: relative_hybrid_master vs alpha_beta_master ({num_games} GAMES) ===")
    t_start = perf_counter()
    
    for i in range(num_games):
        seed = 1000 + i
        # Alternate sides: even games Hybrid is P0, odd games AB is P0
        hybrid_is_p0 = (i % 2 == 0)
        p0 = p_hybrid if hybrid_is_p0 else p_ab
        p1 = p_ab if hybrid_is_p0 else p_hybrid
        
        t0 = perf_counter()
        res = run_match(p0, p1, starting_player=0, seed=seed)
        elapsed = perf_counter() - t0
        
        w_name = res['winner_name']
        winner_tag = "hybrid_master" if "relative_hybrid" in w_name else "alpha_beta_master"
        scores[winner_tag] += 1
        
        winner_p = 0 if w_name == res['players'][0]['name'] else 1
        if winner_p == 0:
            p0_wins += 1
        else:
            p1_wins += 1
            
        p0_tag = "HYBRID" if hybrid_is_p0 else "ALPHABETA"
        p1_tag = "ALPHABETA" if hybrid_is_p0 else "HYBRID"
        
        print(f"Game {i+1:2d}/{num_games:2d} (Seed {seed}) | P0={p0_tag:9s} vs P1={p1_tag:9s} => "
              f"Winner: {winner_tag.upper():17s} ({res['total_turns']:2d}t, {elapsed:.1f}s) | "
              f"Score: Hybrid {scores['hybrid_master']} - {scores['alpha_beta_master']} AB")
        sys.stdout.flush()

    total_time = perf_counter() - t_start
    print("\n=======================================================")
    print(f"FINAL RESULT AFTER {num_games} MATCHES ({total_time:.1f}s):")
    print(f"  • relative_hybrid_master: {scores['hybrid_master']}/{num_games} wins ({scores['hybrid_master']/num_games*100:.1f}%)")
    print(f"  • alpha_beta_master     : {scores['alpha_beta_master']}/{num_games} wins ({scores['alpha_beta_master']/num_games*100:.1f}%)")
    print(f"  • P0 (First Player) Wins: {p0_wins}/{num_games} ({p0_wins/num_games*100:.1f}%)")
    print(f"  • P1 (Second Player) Wins: {p1_wins}/{num_games} ({p1_wins/num_games*100:.1f}%)")
    print("=======================================================")

if __name__ == "__main__":
    run_20_game_tournament()
