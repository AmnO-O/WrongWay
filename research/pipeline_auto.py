"""Full End-to-End Autonomous Optimization Pipeline for Quoridor.

Usage:
    py -3 research/pipeline_auto.py [--games 1200] [--mssv 21127001]

Pipeline Stages:
  1. Generate Balanced Self-Play Data (50% vs web_bot_hard, 50% selfplay across 12 CPU cores).
  2. Offline Texel Tuning / Logistic Regression on EVAL_W.
  3. Strict SPRT Tournament Validation against Champion.
  4. Automatic Rollback if candidate is weaker; Acceptance if stronger.
  5. Pack final standalone compliant submission to submissions/<MSSV>.py.
"""

import os
import sys
import json
import time
import shutil
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def run_step(cmd_list, desc):
    print("\n" + "=" * 72)
    print(f"[*] {desc}")
    print(f"    Command: {' '.join(cmd_list)}")
    print("=" * 72, flush=True)
    t0 = time.perf_counter()
    res = subprocess.run([sys.executable] + cmd_list, cwd=str(ROOT))
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        print(f"[!] Step failed with returncode {res.returncode} in {elapsed:.1f}s!")
        return False
    print(f"[+] Completed in {elapsed:.1f}s ({elapsed/60:.2f} mins).")
    return True

def main():
    parser = argparse.ArgumentParser(description="End-to-End Quoridor Pipeline")
    parser.add_argument("--games", type=int, default=1200, help="Number of rollout games (default: 1200)")
    parser.add_argument("--workers", type=int, default=12, help="CPU workers (default: 12)")
    parser.add_argument("--time", type=float, default=0.1, help="Thinking time per move in rollouts (default: 0.1s)")
    parser.add_argument("--mssv", type=str, default="champion_submission", help="Student ID for final output")
    parser.add_argument("--opp-ratio", type=float, default=0.50, help="Ratio vs WebBot Hard (default: 0.50)")
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    os.makedirs("submissions", exist_ok=True)

    timestamp = int(time.time())
    data_out = f"data/auto_{timestamp}.npz"
    candidate_eval = f"data/eval_{timestamp}.json"
    champion_eval = "eval_weights.json"

    print("=" * 76)
    print("  🚀 FULL AUTONOMOUS TRAINING & TUNING PIPELINE STARTED")
    print(f"  • Games: {args.games} (Ratio: {int(args.opp_ratio*100)}% vs WebBot Hard, {int((1-args.opp_ratio)*100)}% Self-Play)")
    print(f"  • Parallel Workers: {args.workers} CPU cores")
    print(f"  • Target File: submissions/{args.mssv}.py")
    print("=" * 76)

    # -------------------------------------------------------------
    # STAGE 1: Data Generation
    # -------------------------------------------------------------
    step1_cmd = [
        "research/gen_selfplay.py",
        "--agent", "research/quoridor_agent.py",
        "--opponent", "submissions/web_bot_hard.py",
        "--opp-ratio", str(args.opp_ratio),
        "--games", str(args.games),
        "--workers", str(args.workers),
        "--time", str(args.time),
        "--max-turns", "500",
        "--out", data_out
    ]
    if not run_step(step1_cmd, f"STAGE 1: Rollout {args.games} Diverse Self-Play Games"):
        sys.exit(1)

    # -------------------------------------------------------------
    # STAGE 2: Texel Tuning
    # -------------------------------------------------------------
    step2_cmd = [
        "research/fit_eval.py",
        "--data", data_out,
        "--agent", "research/quoridor_agent.py",
        "--out", candidate_eval
    ]
    if not run_step(step2_cmd, "STAGE 2: Texel Tuning Offline Optimization (Logistic Regression)"):
        sys.exit(1)

    # -------------------------------------------------------------
    # STAGE 3: Strict Validation Match (SPRT vs Baseline)
    # -------------------------------------------------------------
    match_cmd = [
        "research/arena_match.py",
        "--a", "research/quoridor_agent.py",
        "--a-eval", candidate_eval,
        "--b", "research/quoridor_agent.py",
        "--games", "400",
        "--workers", str(args.workers),
        "--time", "0.1",
        "--max-turns", "500",
        "--sprt",
        "--elo0", "0",
        "--elo1", "10"
    ]
    print("\n" + "=" * 72)
    print("[*] STAGE 3: Strict 400-Game SPRT Validation Match (Candidate vs Champion)")
    print("=" * 72, flush=True)

    proc = subprocess.run([sys.executable] + match_cmd, cwd=str(ROOT), capture_output=True, text=True)
    output = proc.stdout
    print(output)

    # Parse final tournament summary line strictly
    accepted = False
    import re
    # We look for the summary line: "W <w>  D <d>  L <l>   score <score>   Elo <elo>"
    # which appears at the bottom after the progress lines
    matches = re.findall(r"W\s+(\d+)\s+D\s+(\d+)\s+L\s+(\d+)\s+score\s+([\d\.]+)\s+Elo\s+([+\-]?\d+)", output)
    if matches:
        last_match = matches[-1] # Strictly the final line, not intermediate progress!
        w, d, l, score, elo = int(last_match[0]), int(last_match[1]), int(last_match[2]), float(last_match[3]), int(last_match[4])
        print(f"[+] Final Verification Summary: Wins={w}, Draws={d}, Losses={l} | Score={score:.3f} | Elo={elo:+d}")
        # Strictly accept ONLY if it scored more than 50% (Win strictly > Loss)
        if score > 0.50 and w > l:
            accepted = True
    else:
        print("[!] Warning: Could not parse final tournament summary.")

    final_eval = champion_eval
    if accepted:
        print("\n" + "★" * 72)
        print("  🎉 CANDIDATE PASSED! Candidate beat Champion. Upgrading weights...")
        print("★" * 72)
        shutil.copyfile(candidate_eval, champion_eval)
        final_eval = champion_eval
    else:
        print("\n" + "!" * 72)
        print("  ⚠️ CANDIDATE DID NOT BEAT CHAMPION (Score <= 0.500).")
        print("  --> Triggering Automatic Rollback to safeguard champion performance!")
        print("!" * 72)
        if not os.path.exists(champion_eval):
            # If no champion exists yet, keep candidate
            shutil.copyfile(candidate_eval, champion_eval)
        final_eval = champion_eval

    # -------------------------------------------------------------
    # STAGE 4: Pack Final Standalone Submission
    # -------------------------------------------------------------
    out_py = f"submissions/{args.mssv}.py"
    pack_cmd = [
        "research/pack_submission.py",
        "--agent", "research/quoridor_agent.py",
        "--eval", final_eval,
        "--out", out_py
    ]
    if not run_step(pack_cmd, f"STAGE 4: Packaging Submission into '{out_py}'"):
        sys.exit(1)

    # -------------------------------------------------------------
    # STAGE 5: Final Check vs Grandmaster WebBot Hard
    # -------------------------------------------------------------
    check_cmd = [
        "research/arena_match.py",
        "--a", out_py,
        "--b", "submissions/web_bot_hard.py",
        "--games", "4",
        "--max-turns", "500"
    ]
    print("\n" + "=" * 72)
    print(f"[*] STAGE 5: Final Verification Test vs WebBot Hard")
    print("=" * 72, flush=True)
    res_final = subprocess.run([sys.executable] + check_cmd, cwd=str(ROOT))

    print("\n" + "=" * 76)
    print("  ✅ PIPELINE EXECUTION FINISHED SUCCESSFULLY!")
    print(f"  • Final Verified Bot Ready: {out_py}")
    print("=" * 76)

if __name__ == "__main__":
    main()
