"""Verify that an exported agent uses the learned P1 response-book entries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_played_response_book import ROOT
from collect_played_states import read_game, to_observation
from frontier_teacher import state_key
from policy_distill_common import load_agent


def encode_action(action):
    if action["type"] == "move":
        row, col = action["to"]
        return 9 * row + col
    return 81 + (64 if action["orientation"] == "V" else 0) + 8 * action["row"] + action["col"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="played_games/*.json")
    ap.add_argument("--player-file", default="trong_mcts_frontier_combined_v4_fixed.py")
    ap.add_argument("--book", default="data/played_p1_response_book_256.json")
    ap.add_argument("--agent", default="submissions/trong_mcts_frontier_combined_v5_p1.py")
    args = ap.parse_args()

    agent = load_agent(ROOT / args.agent)
    book = json.loads((ROOT / args.book).read_text(encoding="utf-8"))["entries"]
    checked = {}
    for game_id, path in enumerate(sorted(ROOT.glob(args.games))):
        game = read_game(path)
        matches = [p for p in game.get("players", []) if p.get("file") == args.player_file]
        if not matches or matches[0]["id"] != 1:
            continue
        before = game["initial_state"]
        for turn in game["turns"]:
            if turn["player"] == 1:
                obs = to_observation(before, 1, agent, game_id, turn["turn"] - 1)
                st, goals = agent.parse(obs)
                key = state_key(st, goals)
                if key in book and key not in checked:
                    agent.reset()
                    actual = encode_action(agent.choose_action(obs))
                    expected = book[key]["action"]
                    checked[key] = (expected, actual, dict(agent.LAST_INFO))
                    break
            before = turn["state"]
    for i, (expected, actual, info) in enumerate(checked.values(), 1):
        print(f"state {i}: expected={expected} actual={actual} mode={info.get('mode')}")
    bad = sum(expected != actual or info.get("mode") != "frontier_book"
              for expected, actual, info in checked.values())
    print(f"checked={len(checked)} bad={bad}")
    if len(checked) != len(book) or bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
