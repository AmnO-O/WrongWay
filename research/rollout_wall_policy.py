"""Generate paired Wrongway replays for wall policy training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random

import arena_match as am


def record_game(task):
    pair, seed, seconds, path = task
    if path.exists():
        return False
    am._setup_env_path()
    from environment import Environment

    rng = Random(seed)
    env = Environment()
    agents = [am.load_agent({"path": filename, "tag": str(side)}, {"time": seconds})
              for side, filename in enumerate(pair)]
    replay = {"seed": seed, "players": [Path(p).stem for p in pair], "random_opening_plies": 4,
              "initial_state": env.snapshot(), "turns": []}
    while not env.done:
        side = env.current_player
        obs = env.get_observation()
        if env.turn_count < 4:
            action = {"type": "move", "to": rng.choice(obs["legal_moves"])}
        else:
            action = agents[side].choose_action(obs)
        result = env.step(action)
        replay["turns"].append({"player": side, "action": result["action"],
                                "status": result["status"], "state": env.snapshot()})
    replay["winner"] = env.winner
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(replay), encoding="utf-8")
    temporary.replace(path)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=0.03)
    parser.add_argument("--train-games", type=int, default=300)
    parser.add_argument("--validation-games", type=int, default=100)
    parser.add_argument("--train-opponents", nargs="+",
                        default=["24125015", "alpha_beta_master", "quoridor_agent_v10"])
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1 or args.seconds <= 0:
        parser.error("Workers and seconds must be positive")
    if min(args.train_games, args.validation_games) < 0:
        parser.error("Game counts must be nonnegative")
    root = Path(__file__).resolve().parents[1] / "submissions"
    tasks = []
    for split, count, opponents, offset in (
        ("train", args.train_games, args.train_opponents, 10000),
        ("validation", args.validation_games, ("web_bot_hard",), 20000),
    ):
        folder = args.output / split
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            pair_id = index // 2
            opponent = opponents[pair_id % len(opponents)]
            pair = ("24125015", opponent)
            if index % 2:
                pair = pair[::-1]
            pair = tuple(str(root / (name + ".py")) for name in pair)
            if not all(Path(filename).is_file() for filename in pair):
                parser.error(f"Unknown agent in {pair}")
            # For mirror matchups use two openings, not two copies of the same game.
            seed = args.seed_offset + offset + (index if opponent == "24125015" else pair_id)
            path = folder / f"{index:04d}.json"
            tasks.append((pair, seed, args.seconds, path))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, _ in enumerate(pool.map(record_game, tasks), 1):
            if index % 20 == 0:
                print(f"Replay {index}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
