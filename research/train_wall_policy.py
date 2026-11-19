"""Train an offline opponent-wall policy from Arena JSON replays.

From the repository root: python research/train_wall_policy.py logs losses
"""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch import nn


NO_WALL = 128
INPUTS = 2 * 81 + 128 + 4
BOT_PATH = Path(__file__).resolve().parents[1] / "submissions" / "24125015.py"
spec = spec_from_file_location("wall_policy_baseline", BOT_PATH)
bot = module_from_spec(spec)
spec.loader.exec_module(bot)


def wall_index(action):
    return (64 if action["orientation"] == "V" else 0) + 8 * action["row"] + action["col"]


def replay_examples(paths, held_out_player=None, opening_plies=0):
    seen = set()
    for path in paths:
        replay = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(replay, dict) or not {"initial_state", "turns"} <= replay.keys():
            continue
        state = replay["initial_state"]
        key = json.dumps([replay.get("seed", replay.get("config", {}).get("seed")),
                          state, [(t["player"], t["action"]) for t in replay["turns"]]],
                         sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        game = []
        for ply, turn in enumerate(replay["turns"]):
            action = turn["action"]
            player = turn["player"]
            if (ply >= replay.get("random_opening_plies", opening_plies)
                    and (held_out_player is None or replay["players"][player] == held_out_player)
                    and isinstance(action, dict) and turn.get("status", "ok") in ("ok", "pass")):
                game.append((state, turn["player"], action))
            state = turn["state"]
        if game:
            yield game


def encode(state, side, action, k, extra):
    engine = bot.Engine()
    order = (side, 1 - side)
    engine.pos = [9 * state["positions"][p][0] + state["positions"][p][1] for p in order]
    engine.goals = [state["goal_rows"][p] for p in order]
    engine.barr = [state["walls_remaining"][p] for p in order]
    rotate = engine.goals[0] == 8

    def canonical_wall(index):
        return (index & 64) + 63 - (index & 63) if rotate else index

    x = np.zeros(INPUTS, dtype=np.float32)
    for kind, offset in (("horizontal", 0), ("vertical", 64)):
        for row, col in state["walls"][kind]:
            index = offset + 8 * row + col
            engine.toggle(index)
            x[162 + canonical_wall(index)] = 1
    masks = engine.masks()
    distances = [bot.dist(pos, goal, masks) for pos, goal in zip(engine.pos, engine.goals)]
    for p, pos in enumerate(engine.pos):
        x[81 * p + (80 - pos if rotate else pos)] = 1
    x[-4:] = [n / 10 for n in engine.barr] + [d / 8 for d in distances]
    mask = np.zeros(NO_WALL + 1, dtype=bool)
    mask[NO_WALL] = True
    baseline = np.zeros(NO_WALL, dtype=np.uint8)
    if engine.barr[0]:
        for index in range(NO_WALL):
            if engine.W & bot.CONF[index]:
                continue
            updated = bot.make_masks(engine.bD ^ bot.WALL_D[index],
                                     engine.bR ^ bot.WALL_R[index])
            if all(bot.dist(pos, goal, updated) < 999
                   for pos, goal in zip(engine.pos, engine.goals)):
                mask[canonical_wall(index)] = True
        ranked = engine.scored_walls(0, masks, *distances, engine.p["TL"], k + extra)
        for rank, (_, index, _, _) in enumerate(ranked):
            baseline[canonical_wall(index)] = 1 if rank < k else 2
    target = canonical_wall(wall_index(action)) if action["type"] == "wall" else NO_WALL
    if not mask[target]:
        raise ValueError("Replay target is illegal in its pre-move state")
    return x, mask, target, baseline


def tensors(games, k, extra):
    columns = zip(*(encode(*example, k, extra) for game in games for example in game))
    return tuple(torch.from_numpy(np.stack(column)) for column in columns)


def report(model, validation, k, extra, quiet=False):
    x, mask, target, baseline = validation
    with torch.no_grad():
        logits = model(x).masked_fill(~mask, -torch.inf)
    walls = target < NO_WALL
    count = int(walls.sum())
    if not count:
        raise ValueError("Validation games contain no wall placements")
    logits, mask = logits[walls, :NO_WALL], mask[walls, :NO_WALL]
    ranks, target = baseline[walls], target[walls]
    baseline = ranks == 1
    rows = torch.arange(count)
    covered = baseline[rows, target]
    suggestions = logits.masked_fill(baseline, -torch.inf).topk(extra, dim=1).indices
    valid = mask.gather(1, suggestions) & ~baseline.gather(1, suggestions)
    rescued = ((suggestions == target[:, None]) & valid).any(dim=1)
    hits = int((covered | rescued).sum())
    if quiet:
        return hits
    print(f"Held-out wall turns: {count}")
    print(f"Heuristic coverage: {int(covered.sum())}/{count}")
    print(f"Heuristic top-{k + extra} coverage: {int((ranks[rows, target] > 0).sum())}/{count}")
    print(f"Heuristic + {extra} learned proposals: {hits}/{count}")
    print(f"Recovered heuristic misses: {int((rescued & ~covered).sum())}/{int((~covered).sum())}")


class WideRootEngine(bot.Engine):
    """Use all valid walls at the root, including walls with zero BFS gain."""

    def scored_walls(self, s, masks, own, enemy, tl, kmax):
        if (tl, kmax) != (99, 15):
            return super().scored_walls(s, masks, own, enemy, tl, kmax)
        candidates = []
        for index in range(NO_WALL):
            if self.W & bot.CONF[index]:
                continue
            updated = bot.make_masks(self.bD ^ bot.WALL_D[index],
                                     self.bR ^ bot.WALL_R[index])
            n_own = bot.dist(self.pos[s], self.goals[s], updated)
            n_enemy = bot.dist(self.pos[1 - s], self.goals[1 - s], updated)
            if max(n_own, n_enemy) < 999:
                gain = n_enemy - enemy - self.p["WL"] * (n_own - own)
                candidates.append((gain, index, n_enemy, n_own))
        return sorted(candidates, reverse=True)


def audit(model, games, k, extra, limit):
    # Select deduplicated held-out positions where the replay wall missed top K.
    audited = []
    seen = set()
    original_time = bot.TIME_HARD
    bot.TIME_HARD = 0.75
    try:
        for game in games:
            for state, side, action in game:
                if action["type"] != "wall":
                    continue
                x, _, target, shortlist = encode(state, side, action, k, extra)
                key = x.tobytes()
                if shortlist[target] == 1 or key in seen:
                    continue
                seen.add(key)
                observation = {"player_id": side, "turn": state["turn"], "walls": state["walls"]}
                for name, player in (("you", side), ("opponent", 1 - side)):
                    observation[name] = {
                        "position": state["positions"][player],
                        "goal_row": state["goal_rows"][player],
                        "walls_remaining": state["walls_remaining"][player],
                    }
                engine = WideRootEngine()
                bot.reset()
                choice = engine.decide(observation, perf_counter())
                info = bot.LAST_INFO
                if choice["type"] == "wall" and info.get("depth", 0) >= 2:
                    audited.append((state, side, choice))
                if len(seen) >= limit:
                    break
            if len(seen) >= limit:
                break
    finally:
        bot.TIME_HARD = original_time
        bot.reset()
    print(f"Wide-root audit: {len(seen)} positions, {len(audited)} "
          "wall choices from completed depth >= 2.")
    if audited:
        report(model, tensors([audited], k, extra), k, extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline-k", type=int, default=5)
    parser.add_argument("--extra", type=int, default=2, choices=range(1, 129))
    parser.add_argument("--output", type=Path, help="Optional JSON weights for offline integration")
    parser.add_argument("--validation", nargs="+", type=Path)
    parser.add_argument("--held-out-player", help="Score only this bot in explicit validation replays")
    parser.add_argument("--learning-curve", action="store_true")
    parser.add_argument("--wall-only", action="store_true",
                        help="Train on wall placements only, conditional on a wall being played")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Mix each target with a uniform distribution over legal actions")
    parser.add_argument("--select-best", action="store_true",
                        help="Track per-epoch validation and export the best shortlist checkpoint")
    parser.add_argument("--opening-plies", type=int, default=0,
                        help="Skip this many initial turns in replays without opening metadata")
    parser.add_argument("--audit-positions", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.baseline_k < 1:
        parser.error("Epochs and baseline-k must be positive")
    if not 0 <= args.label_smoothing < 1:
        parser.error("Label smoothing must be in [0, 1)")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    def expand(sources):
        return {p.resolve() for source in sources
                for p in (source.rglob("*.json") if source.is_dir() else [source])}

    paths = expand(args.paths)
    games = list(replay_examples(sorted(paths), opening_plies=args.opening_plies))
    if len(games) < 5:
        parser.error("Provide at least five distinct Arena games")
    Random(args.seed).shuffle(games)
    if args.validation:
        validation_paths = expand(args.validation)
        if paths & validation_paths:
            parser.error("Training and validation replay paths overlap")
        val_games = list(replay_examples(sorted(validation_paths), args.held_out_player,
                                         args.opening_plies))
    else:
        split = len(games) - max(1, len(games) // 5)
        games, val_games = games[:split], games[split:]
    if not val_games:
        parser.error("No eligible validation games")
    train = tensors(games, args.baseline_k, args.extra)
    validation = tensors(val_games, args.baseline_k, args.extra)
    print(f"Validation: {len(val_games)} games / {len(validation[0])} turns.")
    sizes = sorted({len(games), *(n for n in (75, 150) if args.learning_curve and n < len(games))})
    for size in sizes:
        torch.manual_seed(args.seed)
        model = nn.Sequential(nn.Linear(INPUTS, 32), nn.ReLU(), nn.Linear(32, NO_WALL + 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        limit = sum(map(len, games[:size]))
        x, mask, target, _ = (col[:limit] for col in train)
        if args.wall_only:
            wall_turns = target < NO_WALL
            x, mask, target = x[wall_turns], mask[wall_turns].clone(), target[wall_turns]
            mask[:, NO_WALL] = False
        if not len(x):
            parser.error("No eligible training turns")
        if args.select_best:
            val_x, val_mask, val_target, _ = validation
            val_walls = val_target < NO_WALL
            val_x, val_mask, val_target = val_x[val_walls], val_mask[val_walls, :NO_WALL], val_target[val_walls]
            best_key, best_state, best_epoch = None, None, None
        for epoch in range(1, args.epochs + 1):
            for batch in torch.randperm(len(x)).split(128):
                logits = model(x[batch]).masked_fill(~mask[batch], -torch.inf)
                loss = nn.functional.cross_entropy(logits, target[batch])
                if args.label_smoothing:
                    legal = mask[batch]
                    log_probs = logits.log_softmax(dim=1).masked_fill(~legal, 0.0)
                    uniform_loss = -(log_probs.sum(dim=1) / legal.sum(dim=1)).mean()
                    loss = (1 - args.label_smoothing) * loss + args.label_smoothing * uniform_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if args.select_best:
                with torch.no_grad():
                    scores = model(val_x)[:, :NO_WALL].masked_fill(~val_mask, -torch.inf)
                    loss = nn.functional.cross_entropy(scores, val_target).item()
                    top1 = int((scores.argmax(1) == val_target).sum())
                hits = report(model, validation, args.baseline_k, args.extra, quiet=True)
                print(f"{size} games epoch {epoch:02d}: wall val loss {loss:.4f}, "
                      f"top-1 {top1}/{len(val_target)}, shortlist {hits}/{len(val_target)}", flush=True)
                key = (hits, -loss)
                if best_key is None or key > best_key:
                    best_key, best_epoch = key, epoch
                    best_state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        if args.select_best:
            model.load_state_dict(best_state)
            print(f"Selected epoch {best_epoch} by shortlist coverage, then wall validation loss.")
            with torch.no_grad():
                wall_turns = target < NO_WALL
                train_target = target[wall_turns]
                if len(train_target):
                    scores = model(x[wall_turns])[:, :NO_WALL].masked_fill(
                        ~mask[wall_turns, :NO_WALL], -torch.inf
                    )
                    hits = int((scores.argmax(1) == train_target).sum())
                    loss = nn.functional.cross_entropy(scores, train_target).item()
                    print(f"Selected checkpoint wall train: top-1 {hits}/{len(train_target)}, "
                          f"loss {loss:.4f}")
        print(f"Train: {size} games / {len(x)} turns.")
        report(model, validation, args.baseline_k, args.extra)
        known = {row.numpy().tobytes() for row in x}
        unseen = torch.tensor([row.numpy().tobytes() not in known for row in validation[0]])
        if (unseen & (validation[2] < NO_WALL)).any():
            print("Exact board states absent from this training subset:")
            report(model, tuple(col[unseen] for col in validation), args.baseline_k, args.extra)
    if args.output:
        artifact = {"format_version": 1, "state_dict": {
            name: tensor.tolist() for name, tensor in model.state_dict().items()
        }}
        args.output.write_text(json.dumps(artifact), encoding="utf-8")
    if args.audit_positions > 0:
        audit(model, val_games, args.baseline_k, args.extra, args.audit_positions)


if __name__ == "__main__":
    main()
