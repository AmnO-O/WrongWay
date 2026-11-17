"""Champion-challenger pipeline with fast, real-time and official gates.

Example (the recommended use):

    py -3 research/pipeline.py \
        --candidate research/quoridor_agent_v3.py \
        --champion submissions/24125015.py \
        --fast-games 400 --real-games 300 \
        --promote-on-pass

Stages
  1. fast gate      : paired colour-swapped games at 0.1 s/move + SPRT(0,10)
  2. real-time gate : the same at 0.75 s/move, the submission's own budget
  3. gauntlet       : fixed opponent pool, tournament points / win rates
  4. compliance     : official arena.run_match (1.0 s deadline, 500 turns)
  5. promotion      : pack + back up the old file + install only if all gates pass

Every gate is deliberately pessimistic.  A better validation loss or a
better result at 0.1 s is not a promotion; only the real-time and official
checks are.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

import arena_match as am


DEFAULT_POOL = [
    "submissions/web_bot_hard.py",
    "submissions/relative_hybrid_zip.py",
    "submissions/alpha_beta_master.py",
    "submissions/wall_builder.py",
    "submissions/TEMPLATE.py",
    "submissions/quoridor_agent.py",
]

WEAK_POOL = {"TEMPLATE", "wall_builder"}


def resolve(value: str) -> Path:
    p = Path(value).expanduser()
    candidates = [p, ROOT / p, ROOT / "submissions" / p, ROOT / "research" / p]
    if not p.suffix:
        candidates.append(ROOT / "submissions" / (value + ".py"))
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise SystemExit("file not found: %s" % value)


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")


def gate_verdict(result: dict) -> tuple[bool, str]:
    """A gate passes on SPRT H1, or on a positive score with a positive lower CI."""
    if result["illegal"].get("A", 0) or result["illegal"].get("B", 0):
        return False, "illegal moves"
    if result["errors"].get("A", 0) or result["errors"].get("B", 0):
        return False, "engine errors"
    sprt = result.get("sprt") or ""
    if "H1" in sprt:
        return True, "SPRT H1 accepted"
    if "H0" in sprt:
        return False, "SPRT H0 accepted"
    if result["score"] > 0.5 and result["elo_lo"] > 0.0:
        return True, "score > 0.5 and lower 95%% Elo > 0 (%.1f)" % result["elo_lo"]
    return False, "undecided/negative (score %.3f, Elo %+.0f [%+.0f,%+.0f])" % (
        result["score"], result["elo"], result["elo_lo"], result["elo_hi"])


def run_gate(label: str, candidate: Path, champion: Path, games: int,
             time_limit: float, workers: int, seed: int) -> dict:
    games = max(2, games + (games % 2))
    time_text = "agent default" if time_limit <= 0 else "%.2f s/move" % time_limit
    print("\n" + "=" * 76)
    print("  %s GATE | %d paired games | %s | %d workers"
          % (label.upper(), games, time_text, workers))
    print("  candidate: %s" % candidate)
    print("  champion:  %s" % champion)
    print("=" * 76, flush=True)
    cfg = {"time": max(0.0, time_limit), "nodes": 0, "open_plies": 4, "max_turns": 500}
    spec_a = {"path": str(candidate), "tag": "candidate"}
    spec_b = {"path": str(champion), "tag": "champion"}
    t0 = time.time()
    try:
        result = am.run_match(spec_a, spec_b, games, workers, cfg, seed=seed,
                              sprt=(0.0, 10.0), verbose=True)
    except Exception as exc:
        result = {
            "n": 0, "w": 0, "d": 0, "l": 0, "score": 0.0,
            "elo": 0.0, "elo_lo": 0.0, "elo_hi": 0.0,
            "illegal": {"A": 0, "B": 0}, "errors": {"A": 0, "B": 0},
            "time_mean_ms": {"A": 0.0, "B": 0.0},
            "time_max_ms": {"A": 0.0, "B": 0.0},
            "sprt": None, "fatal": repr(exc),
        }
    result["seconds"] = time.time() - t0
    result["candidate"] = str(candidate)
    result["champion"] = str(champion)
    result["time_limit"] = time_limit
    ok, why = gate_verdict(result)
    result["accepted"] = ok
    result["verdict"] = why
    print("\n  %s VERDICT: %s (%s)" % (label.upper(), "PASS" if ok else "FAIL", why), flush=True)
    return result


def run_gauntlet(candidate: Path, pool: list[Path], games: int,
                 time_limit: float, workers: int, seed: int) -> dict:
    games = max(2, games + (games % 2))
    time_text = "agent default" if time_limit <= 0 else "%.2f s/move" % time_limit
    print("\n" + "=" * 76)
    print("  GAUNTLET | %d games per opponent | %s"
          % (games, time_text))
    print("=" * 76, flush=True)
    cfg = {"time": max(0.0, time_limit), "nodes": 0, "open_plies": 4, "max_turns": 500}
    rows = {}
    for opp in pool:
        name = opp.stem
        print("\n  vs %s" % name, flush=True)
        try:
            s = am.run_match({"path": str(candidate), "tag": "candidate"},
                             {"path": str(opp), "tag": name},
                             games, workers, cfg, seed=seed, sprt=None, verbose=False)
        except Exception as exc:
            print("    HARNESS ERROR: %r" % (exc,), flush=True)
            rows[name] = {"path": str(opp), "n": 0, "w": 0, "d": 0, "l": 0,
                          "points": 0, "max_points": 0, "tournament_score": 0.0,
                          "win_rate": 0.0, "draw_rate": 0.0, "elo": 0.0,
                          "elo_lo": 0.0, "elo_hi": 0.0, "max_ms": 0.0,
                          "illegal": 1, "errors": 1, "fatal": repr(exc)}
            continue
        n = s["n"]
        points = 3 * s["w"] + s["d"]
        rows[name] = {
            "path": str(opp),
            "n": n,
            "w": s["w"],
            "d": s["d"],
            "l": s["l"],
            "points": points,
            "max_points": 3 * n,
            "tournament_score": points / (3.0 * n) if n else 0.0,
            "win_rate": s["w"] / n if n else 0.0,
            "draw_rate": s["d"] / n if n else 0.0,
            "elo": s["elo"],
            "elo_lo": s["elo_lo"],
            "elo_hi": s["elo_hi"],
            "max_ms": s["time_max_ms"].get("A", 0.0),
            "illegal": s["illegal"].get("A", 0),
            "errors": s["errors"].get("A", 0),
        }
        print("    %dW %dD %dL | points %d/%d | Elo %+.0f [%+.0f,%+.0f] | max %.0f ms"
              % (s["w"], s["d"], s["l"], points, 3 * n, s["elo"],
                 s["elo_lo"], s["elo_hi"], rows[name]["max_ms"]), flush=True)

    total_points = sum(r["points"] for r in rows.values())
    total_max = sum(r["max_points"] for r in rows.values())
    weak_regressions = [
        name for name, r in rows.items()
        if name in WEAK_POOL and (r["l"] > 0 or r["d"] > 0 or r["illegal"] or r["errors"])
    ]
    summary = {
        "games_per_opponent": games,
        "time_limit": time_limit,
        "opponents": rows,
        "total_points": total_points,
        "total_max_points": total_max,
        "tournament_score": total_points / total_max if total_max else 0.0,
        "weak_regressions": weak_regressions,
        "illegal_or_errors": sum(r["illegal"] + r["errors"] for r in rows.values()),
    }
    print("\n  GAUNTLET: points %d/%d (%.1f%%) | weak regressions: %s | illegal/errors: %d"
          % (total_points, total_max, 100.0 * summary["tournament_score"],
             weak_regressions or "none", summary["illegal_or_errors"]), flush=True)
    return summary


def run_compliance(candidate: Path, opponent: Path, games: int, workers: int,
                   timeout: float, max_turns: int, report: Path) -> dict:
    print("\n" + "=" * 76)
    print("  OFFICIAL COMPLIANCE | %d games | deadline %.2f s | max_turns %d"
          % (games, timeout, max_turns))
    print("=" * 76, flush=True)
    cmd = [
        sys.executable, str(ROOT / "research" / "official_compliance.py"),
        "--agent", str(candidate),
        "--opponent", str(opponent),
        "--games", str(games),
        "--workers", str(workers),
        "--timeout", str(timeout),
        "--max-turns", str(max_turns),
        "--json", str(report),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT))
    result = {"returncode": proc.returncode, "ok": proc.returncode == 0}
    if report.exists():
        try:
            result["report"] = json.loads(report.read_text(encoding="utf-8"))
        except Exception:
            pass
    return result


def pack(candidate: Path, out_path: Path) -> None:
    cmd = [
        sys.executable, str(ROOT / "research" / "pack_submission.py"),
        "--agent", str(candidate),
        "--out", str(out_path),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--champion", default="submissions/24125015.py")
    ap.add_argument("--mssv", default="24125015", help="final submission filename (without .py)")
    ap.add_argument("--fast-games", type=int, default=400)
    ap.add_argument("--fast-time", type=float, default=0.1)
    ap.add_argument("--real-games", type=int, default=300)
    ap.add_argument("--real-time", type=float, default=0.75,
                    help="0 = use each agent's own TIME_HARD (needed for time-budget candidates)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--fast-seed", type=int, default=0)
    ap.add_argument("--real-seed", type=int, default=100000)
    ap.add_argument("--pool", nargs="*", default=DEFAULT_POOL)
    ap.add_argument("--pool-games", type=int, default=20)
    ap.add_argument("--pool-time", type=float, default=0.1)
    ap.add_argument("--compliance-games", type=int, default=10)
    ap.add_argument("--compliance-timeout", type=float, default=1.0)
    ap.add_argument("--compliance-max-turns", type=int, default=500)
    ap.add_argument("--compliance-opponent", default="submissions/24125015.py")
    ap.add_argument("--promote-on-pass", action="store_true",
                    help="pack and install into submissions/<mssv>.py only if every gate passes")
    ap.add_argument("--allow-undecided", action="store_true",
                    help="continue when a gate is statistically undecided (not recommended)")
    ap.add_argument("--real-on-fast-fail", action="store_true",
                    help="still run the real-time gate when the fast gate fails (time-management candidates)")
    ap.add_argument("--skip-fast", action="store_true")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--skip-pool", action="store_true")
    ap.add_argument("--skip-compliance", action="store_true")
    args = ap.parse_args()

    candidate = resolve(args.candidate)
    champion = resolve(args.champion)
    final_path = ROOT / "submissions" / (args.mssv + ".py")
    run_dir = ROOT / "runs" / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = run_dir / "pipeline.json"

    payload = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": _git_hash(),
        "python": sys.version,
        "platform": sys.platform,
        "cpu_count": os.cpu_count(),
        "candidate": str(candidate),
        "champion": str(champion),
        "mssv": args.mssv,
        "args": vars(args),
        "stages": {},
    }

    def save() -> None:
        payload["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save(report_path, payload)

    save()
    print("=" * 76)
    print("  CHAMPION-CHALLENGER PIPELINE")
    print("  candidate: %s" % candidate)
    print("  champion:  %s" % champion)
    print("  run dir:   %s" % run_dir)
    print("=" * 76, flush=True)

    overall = True

    if not args.skip_fast:
        fast = run_gate("fast", candidate, champion, args.fast_games,
                        args.fast_time, args.workers, args.fast_seed)
        payload["stages"]["fast"] = fast
        save()
        if not fast["accepted"]:
            if args.real_on_fast_fail or args.allow_undecided:
                print("\n  Fast gate did not pass; continuing to the real-time gate as requested.",
                      flush=True)
            else:
                overall = False
                print("\n  Fast gate failed; stopping before the expensive real-time gate.", flush=True)
                payload["accepted"] = False
                save()
                return 1

    if not args.skip_real:
        real = run_gate("real-time", candidate, champion, args.real_games,
                        args.real_time, args.workers, args.real_seed)
        payload["stages"]["real"] = real
        save()
        if not real["accepted"] and not args.allow_undecided:
            overall = False
            print("\n  Real-time gate failed; candidate is not promoted.", flush=True)
            payload["accepted"] = False
            save()
            return 1

    if not args.skip_pool:
        pool = []
        for item in args.pool:
            try:
                pool.append(resolve(item))
            except SystemExit:
                print("  pool file missing, skipping: %s" % item)
        gauntlet = run_gauntlet(candidate, pool, args.pool_games,
                                args.pool_time, args.workers, args.fast_seed + 5000)
        payload["stages"]["gauntlet"] = gauntlet
        save()
        if gauntlet["weak_regressions"] or gauntlet["illegal_or_errors"]:
            overall = False
            print("\n  Gauntlet found a weak-bot regression or illegal/error; not promoting.", flush=True)

    if not args.skip_compliance:
        opponent = resolve(args.compliance_opponent)
        compliance = run_compliance(candidate, opponent, args.compliance_games,
                                    min(args.workers, 8), args.compliance_timeout,
                                    args.compliance_max_turns,
                                    run_dir / "compliance.json")
        payload["stages"]["compliance"] = compliance
        save()
        if not compliance["ok"]:
            overall = False
            print("\n  Official compliance failed; not promoting.", flush=True)

    payload["accepted"] = overall
    save()

    if overall and args.promote_on_pass:
        print("\n" + "=" * 76)
        print("  ALL GATES PASSED - PACKING AND PROMOTING")
        print("=" * 76, flush=True)
        packed = run_dir / "packed.py"
        pack(candidate, packed)
        if final_path.exists():
            backup = run_dir / ("previous_" + final_path.name)
            shutil.copy2(final_path, backup)
            print("  backup: %s" % backup)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(packed, final_path)
        print("  installed: %s" % final_path)
        payload["promoted"] = str(final_path)
        payload["packed"] = str(packed)
        save()
    elif overall:
        print("\n  All gates passed. Re-run with --promote-on-pass to install into %s" % final_path)
    else:
        print("\n  Pipeline finished with at least one failed gate; champion is unchanged.")

    print("\n  report: %s" % report_path)
    print("  RESULT: %s" % ("PASS" if overall else "FAIL"))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
