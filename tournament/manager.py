"""Tournament Manager for WrongWay Cycle / Round-Robin Tournaments.

Handles:
- Round-robin schedule generation (each pair plays 2 matches per cycle: P0 vs P1 and P1 vs P0)
- Score rules: Win = +3, Draw = +1, Loss = +0
- Multi-process parallel match execution with background thread controller
- Live leaderboard, head-to-head cross-table, match logs, and replay caching
"""

import ast
import concurrent.futures
import json
import os
from pathlib import Path
import random
import threading
import time
from typing import Dict, List, Optional

from tournament.engine import play_tournament_match

ROOT = Path(__file__).resolve().parent.parent


def get_available_bots() -> List[Dict]:
    """Scan and return all available bot agent files."""
    bots = []
    seen = set()
    patterns = [
        "submissions/*.py",
        "submissions/*/*.py",
        "score/*.py",
        "research/quoridor_agent*.py",
    ]
    for pat in patterns:
        for p in ROOT.glob(pat):
            rel = p.relative_to(ROOT).as_posix()
            if rel in seen:
                continue
            if p.name.startswith("__") or p.name in ("TEMPLATE.py", "spsa_tune.py"):
                continue
            seen.add(rel)
            
            # Quick syntax / choose_action inspection
            has_choose_action = False
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
                has_choose_action = "def choose_action" in content
            except Exception:
                pass

            bots.append({
                "name": p.name,
                "path": rel,
                "size_kb": round(p.stat().st_size / 1024, 1),
                "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)),
                "valid": has_choose_action,
            })
    return sorted(bots, key=lambda b: b["name"].lower())


def save_uploaded_bot(filename: str, code_content: str) -> Dict:
    """Validate and save an uploaded bot file."""
    if not filename.endswith(".py"):
        raise ValueError("File must be a .py Python script")
    # Clean filename
    safe_name = "".join(c for c in filename if c.isalnum() or c in "._-")
    if not safe_name.endswith(".py"):
        safe_name += ".py"

    # AST check
    tree = ast.parse(code_content, filename=safe_name)
    has_fn = any(
        isinstance(node, ast.FunctionDef) and node.name == "choose_action"
        for node in ast.walk(tree)
    )
    if not has_fn:
        raise ValueError("Agent must define a function 'choose_action(observation)'")

    target_dir = ROOT / "submissions"
    target_dir.mkdir(exist_ok=True)
    target_path = target_dir / safe_name
    target_path.write_text(code_content, encoding="utf-8")

    return {
        "name": safe_name,
        "path": target_path.relative_to(ROOT).as_posix(),
        "size_kb": round(target_path.stat().st_size / 1024, 1),
        "valid": True,
    }


class TournamentManager:
    """Orchestrates cycle round-robin tournament execution."""

    def __init__(self):
        self.lock = threading.RLock()
        self.status = "idle"  # idle | running | paused | finished | stopped
        self.config = {
            "cycles": 1,
            "time_limit": 0.5,
            "max_turns": 300,
            "open_plies": 0,
            "workers": 2,
            "record_replays": True,
        }
        self.selected_bots: List[str] = []
        self.scheduled_matches: List[Dict] = []
        self.match_index = 0
        self.completed_matches: List[Dict] = []
        self.replays: Dict[int, List[Dict]] = {}  # match_id -> turns
        self.leaderboard: Dict[str, Dict] = {}
        self.cross_table: Dict[str, Dict[str, Dict]] = {}
        self.worker_thread: Optional[threading.Thread] = None
        self.stop_requested = False
        self.pause_requested = False
        self.current_match_info: Optional[Dict] = None

    def reset(self):
        with self.lock:
            self.status = "idle"
            self.stop_requested = False
            self.pause_requested = False
            self.match_index = 0
            self.scheduled_matches = []
            self.completed_matches = []
            self.replays = {}
            self.leaderboard = {}
            self.cross_table = {}
            self.current_match_info = None

    def start_tournament(self, bot_paths: List[str], config: Dict) -> Dict:
        with self.lock:
            if self.status == "running":
                return {"error": "A tournament is already running."}
            if len(bot_paths) < 2:
                return {"error": "At least 2 bots are required for a tournament."}

            self.reset()
            self.selected_bots = list(bot_paths)
            self.config.update(config)
            cycles = max(1, int(self.config.get("cycles", 1)))

            # Build initial leaderboard & cross table
            for p in self.selected_bots:
                bname = Path(p).name
                self.leaderboard[bname] = {
                    "name": bname,
                    "path": p,
                    "played": 0,
                    "wins": 0,
                    "draws": 0,
                    "losses": 0,
                    "points": 0,  # +3 for win, +1 for draw, +0 for loss
                    "win_rate": 0.0,
                    "p0_played": 0,
                    "p0_wins": 0,
                    "p1_played": 0,
                    "p1_wins": 0,
                    "errors": 0,
                    "avg_time_ms": 0.0,
                    "max_time_ms": 0.0,
                    "_time_sum": 0.0,
                }
                self.cross_table[bname] = {}
                for other in self.selected_bots:
                    oname = Path(other).name
                    self.cross_table[bname][oname] = {"w": 0, "d": 0, "l": 0, "pts": 0}

            # Generate Round-Robin schedule
            # Each pair plays 2 matches per cycle (P0 vs P1 and P1 vs P0)
            matches = []
            n_bots = len(self.selected_bots)
            match_id = 1
            for c in range(cycles):
                cycle_pairs = []
                for i in range(n_bots):
                    for j in range(i + 1, n_bots):
                        b_i = self.selected_bots[i]
                        b_j = self.selected_bots[j]
                        # Game 1: i is P0, j is P1
                        cycle_pairs.append((b_i, b_j))
                        # Game 2: j is P0, i is P1
                        cycle_pairs.append((b_j, b_i))
                
                # Shuffle pairs within cycle to avoid identical consecutive opponents
                rng = random.Random(1337 + c)
                rng.shuffle(cycle_pairs)

                for p0, p1 in cycle_pairs:
                    matches.append({
                        "id": match_id,
                        "cycle": c + 1,
                        "p0": p0,
                        "p1": p1,
                        "p0_name": Path(p0).name,
                        "p1_name": Path(p1).name,
                        "seed": 10000 * (c + 1) + match_id,
                    })
                    match_id += 1

            self.scheduled_matches = matches
            self.status = "running"
            self.stop_requested = False
            self.pause_requested = False

            # Launch background worker
            self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self.worker_thread.start()

            return {
                "status": "started",
                "total_matches": len(self.scheduled_matches),
                "bots_count": len(self.selected_bots),
                "cycles": cycles,
            }

    def pause(self):
        with self.lock:
            if self.status == "running":
                self.pause_requested = True
                self.status = "paused"
                return {"status": "paused"}
            return {"error": "Tournament is not currently running"}

    def resume(self):
        with self.lock:
            if self.status == "paused":
                self.pause_requested = False
                self.status = "running"
                return {"status": "running"}
            return {"error": "Tournament is not currently paused"}

    def stop(self):
        with self.lock:
            self.stop_requested = True
            self.status = "stopped"
            return {"status": "stopped"}

    def _worker_loop(self):
        """Worker loop executing scheduled matches."""
        workers = max(1, int(self.config.get("workers", 2)))
        time_limit = float(self.config.get("time_limit", 0.5))
        max_turns = int(self.config.get("max_turns", 300))
        open_plies = int(self.config.get("open_plies", 0))
        record_replays = bool(self.config.get("record_replays", True))

        # We can execute matches in batches to balance parallelism and real-time UI updates
        batch_size = max(1, workers)

        while self.match_index < len(self.scheduled_matches):
            if self.stop_requested:
                break
            while self.pause_requested and not self.stop_requested:
                time.sleep(0.5)
            if self.stop_requested:
                break

            current_batch = self.scheduled_matches[self.match_index : self.match_index + batch_size]
            if not current_batch:
                break

            with self.lock:
                self.current_match_info = {
                    "id": current_batch[0]["id"],
                    "p0": current_batch[0]["p0_name"],
                    "p1": current_batch[0]["p1_name"],
                    "cycle": current_batch[0]["cycle"],
                }

            # Execute batch
            results = []
            if workers == 1 or len(current_batch) == 1:
                # Single execution
                for item in current_batch:
                    if self.stop_requested:
                        break
                    res = play_tournament_match(
                        item["p0"],
                        item["p1"],
                        time_limit=time_limit,
                        max_turns=max_turns,
                        open_plies=open_plies,
                        seed=item["seed"],
                        record_turns=record_replays,
                    )
                    results.append((item, res))
            else:
                # Parallel execution using ProcessPoolExecutor
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                    future_map = {
                        executor.submit(
                            play_tournament_match,
                            item["p0"],
                            item["p1"],
                            time_limit,
                            max_turns,
                            open_plies,
                            item["seed"],
                            record_replays,
                        ): item
                        for item in current_batch
                    }
                    for fut in concurrent.futures.as_completed(future_map):
                        item = future_map[fut]
                        try:
                            res = fut.result()
                            results.append((item, res))
                        except Exception as e:
                            # Fallback error record
                            results.append((
                                item,
                                {
                                    "p0": item["p0_name"],
                                    "p1": item["p1_name"],
                                    "winner": None,
                                    "p0_points": 0,
                                    "p1_points": 0,
                                    "forfeit": None,
                                    "reason": f"Execution crash: {e}",
                                    "plies": 0,
                                    "time_p0_avg_ms": 0.0,
                                    "time_p1_avg_ms": 0.0,
                                    "time_p0_max_ms": 0.0,
                                    "time_p1_max_ms": 0.0,
                                    "turns": [],
                                },
                            ))

            # Sort results by match id
            results.sort(key=lambda x: x[0]["id"])

            with self.lock:
                for item, res in results:
                    self._record_match_result(item, res)
                self.match_index += len(results)

            time.sleep(0.05)

        with self.lock:
            if not self.stop_requested and self.match_index >= len(self.scheduled_matches):
                self.status = "finished"
            elif self.stop_requested:
                self.status = "stopped"
            self.current_match_info = None

    def _record_match_result(self, item: Dict, res: Dict):
        """Update leaderboard, cross-table, and match logs."""
        p0_name = item["p0_name"]
        p1_name = item["p1_name"]
        winner = res["winner"]
        p0_pts = res["p0_points"]
        p1_pts = res["p1_points"]

        # Cache replay if present
        if res.get("turns"):
            self.replays[item["id"]] = res["turns"]

        # Match log entry (without the heavy turns array)
        match_entry = {
            "id": item["id"],
            "cycle": item["cycle"],
            "p0": p0_name,
            "p1": p1_name,
            "winner": winner,
            "p0_points": p0_pts,
            "p1_points": p1_pts,
            "forfeit": res["forfeit"],
            "reason": res["reason"],
            "plies": res["plies"],
            "time_p0_avg_ms": res["time_p0_avg_ms"],
            "time_p1_avg_ms": res["time_p1_avg_ms"],
            "has_replay": bool(res.get("turns")),
        }
        self.completed_matches.append(match_entry)

        # Update P0 stats
        if p0_name in self.leaderboard:
            st0 = self.leaderboard[p0_name]
            st0["played"] += 1
            st0["p0_played"] += 1
            st0["points"] += p0_pts
            if winner == 0:
                st0["wins"] += 1
                st0["p0_wins"] += 1
            elif winner == 1:
                st0["losses"] += 1
            else:
                st0["draws"] += 1
            if res.get("forfeit") == 0:
                st0["errors"] += 1
            st0["_time_sum"] += res["time_p0_avg_ms"]
            st0["avg_time_ms"] = round(st0["_time_sum"] / max(1, st0["played"]), 1)
            st0["max_time_ms"] = max(st0["max_time_ms"], res["time_p0_max_ms"])
            st0["win_rate"] = round((st0["wins"] / st0["played"]) * 100, 1)

        # Update P1 stats
        if p1_name in self.leaderboard:
            st1 = self.leaderboard[p1_name]
            st1["played"] += 1
            st1["p1_played"] += 1
            st1["points"] += p1_pts
            if winner == 1:
                st1["wins"] += 1
                st1["p1_wins"] += 1
            elif winner == 0:
                st1["losses"] += 1
            else:
                st1["draws"] += 1
            if res.get("forfeit") == 1:
                st1["errors"] += 1
            st1["_time_sum"] += res["time_p1_avg_ms"]
            st1["avg_time_ms"] = round(st1["_time_sum"] / max(1, st1["played"]), 1)
            st1["max_time_ms"] = max(st1["max_time_ms"], res["time_p1_max_ms"])
            st1["win_rate"] = round((st1["wins"] / st1["played"]) * 100, 1)

        # Update Cross-Table
        if p0_name in self.cross_table and p1_name in self.cross_table[p0_name]:
            c01 = self.cross_table[p0_name][p1_name]
            c01["pts"] += p0_pts
            if winner == 0:
                c01["w"] += 1
            elif winner == 1:
                c01["l"] += 1
            else:
                c01["d"] += 1

        if p1_name in self.cross_table and p0_name in self.cross_table[p1_name]:
            c10 = self.cross_table[p1_name][p0_name]
            c10["pts"] += p1_pts
            if winner == 1:
                c10["w"] += 1
            elif winner == 0:
                c10["l"] += 1
            else:
                c10["d"] += 1

    def get_state(self) -> Dict:
        """Get live tournament state for frontend rendering."""
        with self.lock:
            # Sort leaderboard
            sorted_board = sorted(
                self.leaderboard.values(),
                key=lambda x: (x["points"], x["wins"], x["win_rate"], -x["errors"]),
                reverse=True,
            )
            # Assign ranks
            for rank, entry in enumerate(sorted_board, 1):
                entry["rank"] = rank

            total = len(self.scheduled_matches)
            done = len(self.completed_matches)
            percent = round((done / total * 100), 1) if total > 0 else 0.0

            return {
                "status": self.status,
                "progress": {
                    "done": done,
                    "total": total,
                    "percent": percent,
                },
                "current_match": self.current_match_info,
                "config": self.config,
                "leaderboard": sorted_board,
                "cross_table": self.cross_table,
                "recent_matches": list(reversed(self.completed_matches[-50:])),
                "total_completed": done,
            }

    def get_replay(self, match_id: int) -> Optional[List[Dict]]:
        """Return cached replay for a match."""
        with self.lock:
            return self.replays.get(match_id)
