"""Train and compare Wrongway evaluators locally. Submit only mcts_agent.py."""

import argparse
from collections import Counter
from math import ceil, inf, tanh
from random import Random, seed
from time import perf_counter

from submissions import greedy, mcts_agent as bot, wall_builder
from environment import Environment


INITIAL_STATE = bot.State((76, 4), (10, 10), 0, 0, 0, 500)


def train(games, seed_value):
    """Semi-gradient TD(lambda), with values always measured for player 0."""
    rng = Random(seed_value)
    weights = list(bot.HEURISTIC_WEIGHTS)
    for game in range(games):
        state = INITIAL_STATE
        eligibility = [0.0] * len(weights)
        # Mix exploratory self-play and games with one fixed heuristic player.
        fixed_player = game % 2 if game % 4 < 2 else None
        while bot.terminal_value(state) is None:
            actions = bot.rank_actions(state, 5)
            if rng.random() < 0.12 and state.player != fixed_player:
                action = rng.choice(actions)
            elif state.player == fixed_player:
                action = actions[0]
            else:
                direction = 1 if state.player == 0 else -1
                action = max(actions, key=lambda choice: direction * bot.evaluate(
                    bot.apply_action(state, choice), weights
                ))
            child = bot.apply_action(state, action)
            inputs = bot.features(state)
            prediction = tanh(sum(weight * x for weight, x in zip(weights, inputs)))
            terminal = bot.terminal_value(child)
            target = terminal if terminal is not None else 0.99 * bot.evaluate(child, weights)
            delta = target - prediction
            for index, feature in enumerate(inputs):
                eligibility[index] = 0.99 * 0.7 * eligibility[index] + (
                    (1 - prediction ** 2) * feature
                )
                weights[index] += 0.015 * delta * eligibility[index]
            state = child
    return tuple(round(weight, 7) for weight in weights)


def alpha_beta(state, walls, deadline):
    """Iterative deepening using the same evaluator and wall ranking as MCTS."""
    root_actions = bot.rank_actions(state, 24, walls)
    direction = 1 if state.player == 0 else -1
    best_action = root_actions[0]
    if len(root_actions) == 1:
        return best_action

    def value(position, depth, alpha, beta):
        if perf_counter() >= deadline:
            raise TimeoutError
        terminal = bot.terminal_value(position)
        if terminal is not None:
            return terminal * 2
        if depth == 0:
            return bot.evaluate(position, bot.HEURISTIC_WEIGHTS)
        maximizing = position.player == 0
        best = -inf if maximizing else inf
        for action in bot.rank_actions(position, 10):
            score = value(bot.apply_action(position, action), depth - 1, alpha, beta)
            if maximizing:
                best = max(best, score)
                alpha = max(alpha, best)
            else:
                best = min(best, score)
                beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    for depth in range(1, 7):
        try:
            best_score = -inf
            for action in root_actions:
                alpha, beta = (best_score, inf) if direction == 1 else (-inf, -best_score)
                score = direction * value(bot.apply_action(state, action), depth - 1, alpha, beta)
                if score > best_score:
                    best_score, candidate = score, action
            best_action = candidate
            root_actions.remove(best_action)
            root_actions.insert(0, best_action)
            if best_score == 2:
                break
        except TimeoutError:
            break
    return best_action


def benchmark(games_per_side, weights, seconds, seed_value):
    def select(name, obs):
        if name == "greedy":
            return greedy.choose_action(obs)
        if name == "wall_builder":
            return wall_builder.choose_action(obs)
        deadline = perf_counter() + seconds
        state = bot.from_observation(obs)
        walls = [(wall["orientation"], wall["row"] * 9 + wall["col"])
                 for wall in obs["legal_walls"]]
        if name == "alpha_beta":
            action = alpha_beta(state, walls, deadline)
        else:
            evaluation = weights if name == "learned" else bot.HEURISTIC_WEIGHTS
            action = bot.search(state, walls, deadline, evaluation)
        return bot.to_action(action)

    for contender in ("heuristic", "learned"):
        for opponent in ("greedy", "wall_builder", "alpha_beta"):
            results = Counter()
            timings = []
            for side in (0, 1):
                for game in range(games_per_side):
                    seed(seed_value + game)
                    env = Environment()
                    while not env.done:
                        current = env.current_player
                        name = contender if current == side else opponent
                        obs = env.get_observation()
                        start = perf_counter()
                        action = select(name, obs)
                        elapsed = perf_counter() - start
                        if name == contender:
                            timings.append(elapsed)
                        if elapsed >= 1:
                            results["timeout"] += name == contender
                            env.skip_turn()
                        else:
                            transition = env.step(action)
                            if name == contender and transition["status"] == "invalid":
                                results["invalid"] += 1
                    outcome = "draw" if env.winner is None else (
                        "win" if env.winner == side else "loss"
                    )
                    results[outcome] += 1
            p95 = sorted(timings)[ceil(0.95 * len(timings)) - 1] * 1000
            print(f"{contender} vs {opponent}: {results['win']}/{results['draw']}/"
                  f"{results['loss']} W/D/L, p95 {p95:.1f} ms, "
                  f"{results['timeout']} timeouts, {results['invalid']} invalid", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-games", type=int, default=500)
    parser.add_argument("--games-per-side", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=0.075)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--benchmark-seed", type=int, default=2026)
    args = parser.parse_args()
    if args.train_games < 1 or args.games_per_side < 0 or not 0 < args.seconds < 1:
        parser.error("Use positive training games, nonnegative benchmark games and 0 < seconds < 1.")
    learned = train(args.train_games, args.train_seed)
    print(f"Learned weights: {learned}", flush=True)
    if args.games_per_side:
        benchmark(args.games_per_side, learned, args.seconds, args.benchmark_seed)
