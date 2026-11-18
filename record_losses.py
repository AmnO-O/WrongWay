import sys
import os
import json
import time
from pathlib import Path

# Setup paths
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "arena"))

import server
import arena_match as am

OUR_BOT = str(ROOT / "submissions" / "24125015.py")
OPPONENTS = [
    ("web_bot_hard", str(ROOT / "submissions" / "web_bot_hard.py")),
    ("alpha_beta_master", str(ROOT / "submissions" / "alpha_beta_master.py"))
]

LOSS_DIR = ROOT / "losses"
LOSS_DIR.mkdir(exist_ok=True)

def record_matches_against(opp_name, opp_path, num_games=10, time_limit=0.75):
    print(f"\n=======================================================")
    print(f" Đang đấu với: {opp_name} (Tổng cộng: {num_games} ván)")
    print(f"=======================================================")
    
    losses = 0
    wins = 0
    draws = 0
    
    for g in range(num_games):
        # Alternate sides: even games our bot is P0, odd games our bot is P1
        our_is_p0 = (g % 2 == 0)
        p0_path = OUR_BOT if our_is_p0 else opp_path
        p1_path = opp_path if our_is_p0 else OUR_BOT
        our_player_id = 0 if our_is_p0 else 1
        
        seed = 2026 + g * 37
        side_str = "P0 (Đi trước)" if our_is_p0 else "P1 (Đi sau)"
        print(f" [Ván {g+1:02d}/{num_games:02d}] Bot ta là {side_str} ...", end=" ", flush=True)
        
        # Run match with full history & evaluation
        t_start = time.perf_counter()
        game_data = server.run_full_game_with_eval(
            p0_path=p0_path,
            p1_path=p1_path,
            time_limit=time_limit,
            open_plies=4,
            seed=seed,
            starting_player=0
        )
        elapsed = time.perf_counter() - t_start
        
        winner = game_data.get("winner")
        plies = game_data.get("total_turns", 0)
        
        if winner == our_player_id:
            wins += 1
            print(f"THẮNG ({plies} nước, {elapsed:.1f}s)")
        elif winner is None:
            draws += 1
            print(f"HÒA ({plies} nước, {elapsed:.1f}s)")
        else:
            losses += 1
            print(f"THUA! ({plies} nước, {elapsed:.1f}s) -> Đang lưu trận thua...")
            
            # Save loss match JSON
            filename = f"loss_{opp_name}_g{g+1:02d}_{'p0' if our_is_p0 else 'p1'}_{plies}plies.json"
            filepath = LOSS_DIR / filename
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(game_data, f, indent=2)
            print(f"      -> Đã lưu tại: losses/{filename}")

    print(f"\n--- Kết quả đối đầu với {opp_name} ---")
    print(f" Thắng: {wins} | Thua: {losses} | Hòa: {draws}")
    return wins, losses, draws

if __name__ == "__main__":
    total_w = total_l = total_d = 0
    # Play 10 games vs web_bot_hard, 10 games vs alpha_beta_master
    for name, path in OPPONENTS:
        w, l, d = record_matches_against(name, path, num_games=10, time_limit=0.75)
        total_w += w
        total_l += l
        total_d += d
        
    print("\n=======================================================")
    print(" HOÀN TẤT THU THẬP CÁC TRẬN THUA")
    print(f" Tổng cộng: Thắng {total_w} | Thua {total_l} | Hòa {total_d}")
    print(f" Toàn bộ các file trận thua đã được lưu tại: {LOSS_DIR.resolve()}")
    print("=======================================================")
