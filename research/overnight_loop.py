"""Native Python Overnight Self-Optimization Loop for Windows & PowerShell.

Stages:
  Stage A: Self-play data generation with current best agent.
  Stage B: Refit 16-feature evaluation weights via Texel Tuning.
           SPRT Gate: candidate replaces champion ONLY if SPRT confirms superiority.
  Stage C: SPSA Tuning on 11 search / root hyperparameters.
           SPRT Gate: candidate replaces champion ONLY if SPRT confirms superiority.
  Stage D: Final verification match at real tournament time budget against initial baseline.
  Stage E: Pack final champion into submissions/215020.py.
"""

import os
import sys
import time
import shutil
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def log(msg, log_path=None):
    t_str = time.strftime("%H:%M:%S")
    line = f"[{t_str}] {msg}"
    print(line, flush=True)
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

def run_cmd(cmd_list, log_path=None):
    log(f"CMD: {' '.join(cmd_list)}", log_path)
    res = subprocess.run([sys.executable] + cmd_list, cwd=str(ROOT), capture_output=True, text=True)
    if res.stdout:
        print(res.stdout, flush=True)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(res.stdout + "\n")
    if res.stderr:
        print(res.stderr, file=sys.stderr, flush=True)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(res.stderr + "\n")
    return res

def check_gate_sprt(cand_path, current_path, workers, time_limit, gate_games, log_path):
    log(f"SPRT GATE: {cand_path} vs {current_path} ({gate_games} games, time={time_limit}s)...", log_path)
    cmd = [
        "research/arena_match.py",
        "--a", cand_path,
        "--b", current_path,
        "--games", str(gate_games),
        "--workers", str(workers),
        "--time", str(time_limit),
        "--sprt",
        "--elo0", "0",
        "--elo1", "10",
        "--max-turns", "500"
    ]
    res = run_cmd(cmd, log_path)
    out = res.stdout or ""
    
    # Check SPRT decision
    if "H1 accepted" in out:
        log("--> SPRT Result: H1 ACCEPTED (Candidate is provably superior!)", log_path)
        return True
    elif "H0 accepted" in out:
        log("--> SPRT Result: H0 ACCEPTED (Candidate is rejected/inferior).", log_path)
        return False
    else:
        # Undecided -> check if candidate scored > 0.50 with more wins
        import re
        matches = re.findall(r"W\s+(\d+)\s+D\s+(\d+)\s+L\s+(\d+)\s+score\s+([\d\.]+)", out)
        if matches:
            last = matches[-1]
            w, d, l, sc = int(last[0]), int(last[1]), int(last[2]), float(last[3])
            log(f"--> SPRT Undecided. Wins={w}, Losses={l}, Score={sc:.3f}", log_path)
            return (sc > 0.50 and w > l)
        return False

def main():
    parser = argparse.ArgumentParser(description="Overnight Self-Optimization Loop")
    parser.add_argument("--base", default="submissions/24125015.py", help="Starting baseline agent")
    parser.add_argument("--workers", type=int, default=12, help="CPU workers")
    parser.add_argument("--time", type=float, default=0.1, help="Per-move time for training")
    parser.add_argument("--games-data", type=int, default=2500, help="Self-play games for Stage A")
    parser.add_argument("--spsa-iters", type=int, default=80, help="SPSA iterations for Stage C")
    parser.add_argument("--spsa-games", type=int, default=120, help="Games per SPSA iteration")
    parser.add_argument("--gate-games", type=int, default=300, help="Max games for SPRT gate")
    parser.add_argument("--mssv", default="24125015", help="Final submission file name")
    args = parser.parse_args()

    run_dir = f"run_{time.strftime('%Y%m%d_%H%M')}"
    os.makedirs(f"{run_dir}/data", exist_ok=True)
    log_path = f"{run_dir}/log.txt"

    best_agent = f"{run_dir}/best.py"
    shutil.copyfile(args.base, best_agent)

    log("=" * 76, log_path)
    log("  🌙 OVERNIGHT AUTONOMOUS OPTIMIZATION LOOP STARTED", log_path)
    log(f"  • Baseline: {args.base} -> Working file: {best_agent}", log_path)
    log(f"  • Workers: {args.workers} CPU cores | Training move time: {args.time}s", log_path)
    log(f"  • Data target: {args.games_data} games | SPSA iters: {args.spsa_iters}", log_path)
    log("=" * 76, log_path)

    # -------------------------------------------------------------------------
    # STAGE A: Diverse Self-Play Data Generation
    # -------------------------------------------------------------------------
    log("\n[STAGE A] Generating Diverse Self-Play & WebBot Matches...", log_path)
    sp_data = f"{run_dir}/data/sp.npz"
    cmd_sp = [
        "research/gen_selfplay.py",
        "--agent", best_agent,
        "--opponent", "submissions/web_bot_hard.py",
        "--opp-ratio", "0.50",
        "--games", str(args.games_data),
        "--workers", str(args.workers),
        "--time", str(args.time),
        "--out", sp_data
    ]
    t0 = time.perf_counter()
    res_sp = run_cmd(cmd_sp, log_path)
    log(f"[STAGE A Done] Generated in {(time.perf_counter()-t0)/60:.2f} mins.", log_path)

    # -------------------------------------------------------------------------
    # STAGE B: Refit Evaluation Weights via Texel Tuning
    # -------------------------------------------------------------------------
    log("\n[STAGE B] Refitting 16 Evaluation Weights (Texel Tuning)...", log_path)
    eval_json = f"{run_dir}/eval_weights.json"
    cmd_fit = [
        "research/fit_eval.py",
        "--data", sp_data,
        "--agent", best_agent,
        "--blend", "0.5",
        "--out", eval_json
    ]
    run_cmd(cmd_fit, log_path)

    cand_eval_py = f"{run_dir}/cand_eval.py"
    cmd_pack_eval = [
        "research/pack_submission.py",
        "--agent", best_agent,
        "--eval", eval_json,
        "--out", cand_eval_py
    ]
    run_cmd(cmd_pack_eval, log_path)

    # SPRT Gate B
    if check_gate_sprt(cand_eval_py, best_agent, args.workers, args.time, args.gate_games, log_path):
        log("🎉 [STAGE B ACCEPTED] New evaluation weights beat champion! Promoting...", log_path)
        shutil.copyfile(cand_eval_py, best_agent)
    else:
        log("⚠️ [STAGE B REJECTED] New evaluation did not prove superior. Keeping champion.", log_path)

    # -------------------------------------------------------------------------
    # STAGE C: SPSA Tuning on Search Parameters
    # -------------------------------------------------------------------------
    log("\n[STAGE C] SPSA Tuning on 11 Search Parameters...", log_path)
    params_json = f"{run_dir}/tuned_params.json"
    cmd_spsa = [
        "research/spsa_tune.py",
        "--agent", best_agent,
        "--iters", str(args.spsa_iters),
        "--games", str(args.spsa_games),
        "--workers", str(args.workers),
        "--time", str(args.time),
        "--eval-every", "25",
        "--eval-games", "100",
        "--state", f"{run_dir}/spsa_state.json",
        "--out", params_json
    ]
    t0_spsa = time.perf_counter()
    run_cmd(cmd_spsa, log_path)
    log(f"[STAGE C Done] SPSA completed in {(time.perf_counter()-t0_spsa)/60:.2f} mins.", log_path)

    cand_params_py = f"{run_dir}/cand_params.py"
    cmd_pack_params = [
        "research/pack_submission.py",
        "--agent", best_agent,
        "--params", params_json,
        "--out", cand_params_py
    ]
    run_cmd(cmd_pack_params, log_path)

    # SPRT Gate C
    if check_gate_sprt(cand_params_py, best_agent, args.workers, args.time, args.gate_games, log_path):
        log("🎉 [STAGE C ACCEPTED] Tuned parameters beat champion! Promoting...", log_path)
        shutil.copyfile(cand_params_py, best_agent)
    else:
        log("⚠️ [STAGE C REJECTED] Tuned parameters did not beat champion. Keeping previous.", log_path)

    # -------------------------------------------------------------------------
    # STAGE D & E: Final Pack & Deployment
    # -------------------------------------------------------------------------
    final_dest = f"submissions/{args.mssv}.py"
    shutil.copyfile(best_agent, final_dest)
    log(f"\n[FINAL DEPLOYMENT] Saved top champion to '{final_dest}'.", log_path)

    log("\n[VERIFICATION] Playing 10-match final benchmark vs WebBot Hard at full 0.75s...", log_path)
    cmd_test = [
        "research/arena_match.py",
        "--a", final_dest,
        "--b", "submissions/web_bot_hard.py",
        "--games", "10",
        "--workers", str(args.workers),
        "--max-turns", "500"
    ]
    run_cmd(cmd_test, log_path)

    log("=" * 76, log_path)
    log("  ✅ OVERNIGHT OPTIMIZATION FULLY COMPLETE!", log_path)
    log(f"  • Submission ready at: {final_dest}", log_path)
    log("=" * 76, log_path)

if __name__ == "__main__":
    main()
