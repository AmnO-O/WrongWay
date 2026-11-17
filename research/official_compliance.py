"""Official-arena compliance check for a single-file submission.

Unlike ``arena_match.py`` (which loads agents in-process), this script uses the
real ``arena.run_match`` harness: every agent runs in its own worker process
with the 1.0 s action deadline, the 5.0 s import deadline and the official
500-turn limit.  It reports per-move latency, illegal/error/timeout counts,
import time and non-standard-library imports.

    py -3 research/official_compliance.py \
        --agent submissions/24125015.py \
        --opponent submissions/web_bot_hard.py \
        --games 10 --workers 4

Exit code 0 means compliant, 1 means at least one check failed.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _resolve(value: str) -> Path:
    """Accept an absolute/relative path or a bare filename in submissions/."""
    p = Path(value).expanduser()
    candidates = [p, ROOT / p]
    if not p.suffix:
        candidates.append(ROOT / "submissions" / (value + ".py"))
    candidates.extend([ROOT / "submissions" / p, ROOT / "research" / p])
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise SystemExit("agent file not found: %s" % value)


def _percentile(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round(q * (len(ordered) - 1)))
    return float(ordered[max(0, min(len(ordered) - 1, idx))])


def measure_import(agent: Path) -> dict:
    """Import the agent in a fresh isolated interpreter and time it."""
    code = r"""
import importlib.util, json, sys, time
path = sys.argv[1]
t0 = time.perf_counter()
spec = importlib.util.spec_from_file_location("compliance_agent", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
elapsed = time.perf_counter() - t0
fn = getattr(mod, "choose_action", None)
print(json.dumps({"elapsed_ms": elapsed * 1000.0, "has_choose_action": callable(fn)}))
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code, str(agent)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return {
            "elapsed_ms": None,
            "has_choose_action": False,
            "error": (proc.stderr or proc.stdout or "import failed").strip()[:2000],
        }
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:  # pragma: no cover - defensive
        return {"elapsed_ms": None, "has_choose_action": False,
                "error": "could not parse import probe: %r" % (exc,)}


def non_stdlib_imports(agent: Path) -> list[str]:
    """List top-level imports that are not part of the standard library."""
    try:
        tree = ast.parse(agent.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError as exc:
        return ["<syntax error: %s>" % exc]
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    if not stdlib:
        # Python < 3.10 fallback; the project requires 3.9+, but newer is used here.
        stdlib = set(sys.builtin_module_names)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return sorted(m for m in mods if m not in stdlib and m != "__future__")


def _play_one(job: dict) -> dict:
    """One official-arena game; runs in a worker process."""
    import arena

    agent = job["agent"]
    opponent = job["opponent"]
    seed = job["seed"]
    agent_first = job["agent_first"]
    timeout = job["timeout"]
    max_turns = job["max_turns"]

    p1, p2 = (agent, opponent) if agent_first else (opponent, agent)
    try:
        result = arena.run_match(
            p1, p2,
            timeout=timeout,
            max_turns=max_turns,
            seed=seed,
            starting_player=0,
        )
    except Exception as exc:
        return {"seed": seed, "agent_first": agent_first, "fatal": repr(exc)}

    my_slot = 0 if agent_first else 1
    my_stats = result["stats"][my_slot]
    my_turns = [t for t in result["turns"] if t["player"] == my_slot]
    elapsed_ms = [1000.0 * float(t.get("elapsed") or 0.0) for t in my_turns]
    winner = result["winner"]
    if winner is None:
        outcome = "draw"
    elif winner == my_slot:
        outcome = "win"
    else:
        outcome = "loss"
    return {
        "seed": seed,
        "agent_first": agent_first,
        "outcome": outcome,
        "reason": result.get("reason"),
        "total_turns": result.get("total_turns"),
        "stats": my_stats,
        "max_ms": max(elapsed_ms) if elapsed_ms else 0.0,
        "p99_ms": _percentile(elapsed_ms, 0.99),
        "mean_ms": sum(elapsed_ms) / len(elapsed_ms) if elapsed_ms else 0.0,
        "move_count": len(elapsed_ms),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--agent", required=True, help="candidate file or bare name")
    ap.add_argument("--opponent", default="submissions/24125015.py")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=1.0, help="official action deadline")
    ap.add_argument("--max-turns", type=int, default=500, help="official turn limit")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--max-ms", type=float, default=900.0, help="fail above this per-move latency")
    ap.add_argument("--p99-ms", type=float, default=850.0, help="fail above this p99 latency")
    ap.add_argument("--startup-ms", type=float, default=5000.0, help="official import budget")
    ap.add_argument("--json", type=Path, default=None, help="write a JSON report here")
    args = ap.parse_args()

    agent = _resolve(args.agent)
    opponent = _resolve(args.opponent)
    games = max(2, args.games + (args.games % 2))
    workers = max(1, min(args.workers, games))
    seed_start = args.seed_start

    print("=" * 76)
    print("  OFFICIAL COMPLIANCE CHECK")
    print("  agent:    %s" % agent)
    print("  opponent: %s" % opponent)
    print("  games:    %d (colour-swapped) | workers: %d | timeout %.2fs | max_turns %d"
          % (games, workers, args.timeout, args.max_turns))
    print("=" * 76, flush=True)

    import_info = measure_import(agent)
    imports = non_stdlib_imports(agent)
    print("import: %.1f ms | choose_action: %s | non-stdlib: %s"
          % (import_info.get("elapsed_ms") or -1, import_info.get("has_choose_action"), imports),
          flush=True)
    if import_info.get("error"):
        print("import error: %s" % import_info["error"], flush=True)

    jobs = [{
        "agent": str(agent),
        "opponent": str(opponent),
        "seed": seed_start + i,
        "agent_first": (i % 2 == 0),
        "timeout": args.timeout,
        "max_turns": args.max_turns,
    } for i in range(games)]

    results = []
    t0 = time.time()
    ctx = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
    with ctx as ex:
        futures = [ex.submit(_play_one, job) for job in jobs]
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            r = fut.result()
            results.append(r)
            if r.get("fatal"):
                print("  [%2d/%d] seed %-4d FATAL %s" % (i, games, r["seed"], r["fatal"]), flush=True)
            else:
                print("  [%2d/%d] seed %-4d %-4s %-6s turns=%-3s max=%4.0fms p99=%4.0fms"
                      % (i, games, r["seed"], "P0" if r["agent_first"] else "P1",
                         r["outcome"], r["total_turns"], r["max_ms"], r["p99_ms"]), flush=True)

    results.sort(key=lambda r: r["seed"])
    fatal = [r for r in results if r.get("fatal")]
    played = [r for r in results if not r.get("fatal")]
    wins = sum(1 for r in played if r["outcome"] == "win")
    draws = sum(1 for r in played if r["outcome"] == "draw")
    losses = sum(1 for r in played if r["outcome"] == "loss")
    timeouts = sum(int(r["stats"].get("timeout", 0)) for r in played)
    errors = sum(int(r["stats"].get("error", 0)) for r in played)
    invalids = sum(int(r["stats"].get("invalid", 0)) for r in played)
    max_ms = max((r["max_ms"] for r in played), default=0.0)
    p99_ms = max((r["p99_ms"] for r in played), default=0.0)
    mean_ms = (sum(r["mean_ms"] for r in played) / len(played)) if played else 0.0
    points = 3 * wins + draws
    total_points = 3 * len(played) if played else 1

    checks = {
        "no_fatal": not fatal,
        "import_ok": bool(import_info.get("has_choose_action")) and not import_info.get("error"),
        "startup_ok": (import_info.get("elapsed_ms") is not None
                       and import_info["elapsed_ms"] < args.startup_ms),
        "stdlib_only": not imports,
        "no_timeouts": timeouts == 0,
        "no_errors": errors == 0,
        "no_invalid": invalids == 0,
        "max_latency_ok": max_ms < args.max_ms,
        "p99_latency_ok": p99_ms < args.p99_ms,
    }
    ok = all(checks.values())

    report = {
        "agent": str(agent),
        "opponent": str(opponent),
        "games": games,
        "workers": workers,
        "timeout": args.timeout,
        "max_turns": args.max_turns,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "points": points,
        "max_points": total_points,
        "tournament_score": points / total_points if total_points else 0.0,
        "max_ms": max_ms,
        "p99_ms": p99_ms,
        "mean_ms": mean_ms,
        "timeouts": timeouts,
        "errors": errors,
        "invalids": invalids,
        "import_ms": import_info.get("elapsed_ms"),
        "has_choose_action": bool(import_info.get("has_choose_action")),
        "non_stdlib_imports": imports,
        "checks": checks,
        "ok": ok,
        "elapsed_seconds": time.time() - t0,
        "results": results,
    }

    print("-" * 76)
    print("result: %dW %dD %dL | points %d/%d | max %.0f ms | p99 %.0f ms | mean %.0f ms"
          % (wins, draws, losses, points, total_points, max_ms, p99_ms, mean_ms))
    print("timeouts %d | errors %d | invalid %d | import %.1f ms | stdlib-only %s"
          % (timeouts, errors, invalids, import_info.get("elapsed_ms") or -1, not imports))
    for name, passed in checks.items():
        print("  %-18s %s" % (name, "PASS" if passed else "FAIL"))
    print("VERDICT: %s" % ("PASS" if ok else "FAIL"))

    if args.json:
        args.json = Path(args.json)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("report: %s" % args.json)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
