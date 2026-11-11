"""Train board-state value networks with PyTorch and export standalone agents."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random, seed

import torch
from torch import nn

from mcts_experiments import INITIAL_STATE
from submissions import mcts_agent as bot


def self_play(games, seed_value, iterations=96, weights=bot.HEURISTIC_WEIGHTS):
    rng = Random(seed_value)
    seed(seed_value)
    for game in range(games):
        history = []
        state = INITIAL_STATE
        while bot.terminal_value(state) is None:
            history.append(state)
            # Vary openings while using the same MCTS policy for both sides.
            if len(history) <= 6 and rng.random() < 0.35:
                actions = bot.rank_actions(state, 6)
                action = rng.choice(actions[:4])
            else:
                action = bot.search(state, bot.WALLS, float("inf"), weights, iterations)
            state = bot.apply_action(state, action)
        result = bot.terminal_value(state)
        yield history, result


def dataset(games, seed_value, augment, iterations, generation=1):
    weights = bot.HEURISTIC_WEIGHTS
    if generation == 2:
        from submissions.mcts_selfplay_blend import VALUE_WEIGHTS

        weights = VALUE_WEIGHTS
    states, outcomes = [], []
    results = {-1: 0, 0: 0, 1: 0}
    for game, (history, result) in enumerate(self_play(games, seed_value, iterations, weights), 1):
        results[result] += 1
        states.extend(history)
        outcomes.extend(result if state.player == 0 else -result for state in history)
        if game % 20 == 0:
            print(f"Generation {generation}, seed {seed_value}, "
                  f"{game}/{games} games: {len(states)} positions", flush=True)
    inputs = torch.zeros((len(states) * (2 if augment else 1), 329))
    row_indexes, columns, values = [], [], []
    for row, state in enumerate(states):
        for col, value in bot.board_features(state, use_bfs=True):
            row_indexes.append(row)
            columns.append(col)
            values.append(value)
            if augment:
                mirror_col = col
                if col < 324:
                    plane, cell = divmod(col, 81)
                    rank, file = divmod(cell, 9)
                    mirror_col = 81 * plane + 9 * rank + (8 if plane < 2 else 7) - file
                row_indexes.append(row + len(states))
                columns.append(mirror_col)
                values.append(value)
    inputs[row_indexes, columns] = torch.tensor(values)
    print(f"Generation {generation}, seed {seed_value}: "
          f"{games} games, {len(states)} positions, P0/draw/P1 "
          f"{results[1]}/{results[0]}/{results[-1]}", flush=True)
    return inputs, torch.tensor(outcomes * (2 if augment else 1)).reshape(-1, 1)


def fit(training, validation, dimensions, epochs, seed_value, previous=None):
    torch.manual_seed(seed_value)
    model = nn.Sequential(nn.Linear(dimensions, 32), nn.ReLU(), nn.Linear(32, 1), nn.Tanh())
    if previous is not None:
        model.load_state_dict(previous)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002 if previous is None else 0.0005,
                                  weight_decay=0.001)
    loss = nn.MSELoss()
    train_x, train_y = training
    val_x, val_y = validation
    train_x, val_x = train_x[:, :dimensions], val_x[:, :dimensions]
    if previous is not None:
        with torch.no_grad():
            print(f"Generation 1 on new validation: MSE {loss(model(val_x), val_y).item():.4f}",
                  flush=True)
    best_loss, checkpoint, best_epoch = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        for ids in torch.randperm(len(train_x)).split(256):
            optimizer.zero_grad()
            loss(model(train_x[ids]), train_y[ids]).backward()
            optimizer.step()
        with torch.no_grad():
            error = loss(model(val_x), val_y).item()
        if error < best_loss:
            best_loss, best_epoch = error, epoch
            checkpoint = {name: weights.clone() for name, weights in model.state_dict().items()}
    model.load_state_dict(checkpoint)
    print(f"{dimensions} inputs: validation MSE {best_loss:.4f} (epoch {best_epoch})", flush=True)
    return model


def generation_one_weights():
    """Read the literal parameters from the standalone generation-one agent."""
    path = Path(bot.__file__).with_name("mcts_selfplay_blend.py")
    module = ast.parse(path.read_text(encoding="utf-8"))
    for statement in module.body:
        if (isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Name)
                and statement.value.func.id == "make_board_evaluator"):
            weights, bias, output, output_bias = map(ast.literal_eval, statement.value.args)
            return {
                "0.weight": torch.tensor(weights).T,
                "0.bias": torch.tensor(bias),
                "2.weight": torch.tensor([output]),
                "2.bias": torch.tensor([output_bias]),
            }
    raise ValueError(f"No exported value parameters found in {path}")


def export(model, name, use_bfs, blend=1.0):
    first, last = model[0], model[2]
    weights = first.weight.detach().T.tolist()
    bias = first.bias.detach().tolist()
    output = last.weight.detach()[0].tolist()
    output_bias = last.bias.item()
    evaluator = bot.make_board_evaluator(weights, bias, output, output_bias, use_bfs)
    state = INITIAL_STATE
    for _ in range(10):
        inputs = torch.zeros(first.in_features)
        for index, value in bot.board_features(state, use_bfs):
            inputs[index] = value
        with torch.no_grad():
            expected = model(inputs).item() * (1 if state.player == 0 else -1)
        assert abs(evaluator(state) - expected) < 1e-6
        state = bot.apply_action(state, bot.rank_actions(state, 4)[0])

    source = Path(bot.__file__).read_text(encoding="utf-8")
    # Bind weights after defining the evaluator. choose_action reads them at runtime.
    rows = ",\n".join(f"    {row!r}" for row in weights)
    source += (f"\n\n# Trained value network parameters.\nVALUE_WEIGHTS = make_board_evaluator(\n"
               f"    (\n{rows},\n    ),\n    {bias!r},\n    {output!r},\n"
               f"    {output_bias!r},\n    use_bfs={use_bfs!r},\n)\n")
    if blend < 1:
        source += (
            "\nBOARD_VALUE = VALUE_WEIGHTS\n\n"
            "def blended_value(state):\n"
            f"    return {1 - blend!r} * evaluate(state, HEURISTIC_WEIGHTS) + "
            f"{blend!r} * BOARD_VALUE(state)\n\n"
            "VALUE_WEIGHTS = blended_value\n"
        )
    path = Path(bot.__file__).with_name(name + ".py")
    path.write_text(source, encoding="utf-8")
    print(f"Exported {path.name} and checked Python/PyTorch inference parity", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=160)
    parser.add_argument("--validation-games", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=96)
    parser.add_argument("--generation", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if min(args.games, args.validation_games, args.epochs, args.iterations) < 1:
        parser.error("Games, epochs and iterations must be positive.")
    torch.set_num_threads(2)
    if args.generation == 1:
        training = dataset(args.games, args.seed, True, args.iterations)
        validation = dataset(args.validation_games, args.seed + 1, False, args.iterations)
        model = fit(training, validation, 329, args.epochs, args.seed)
        export(model, "mcts_selfplay", use_bfs=True)
        export(model, "mcts_selfplay_blend", use_bfs=True, blend=0.25)
    else:
        previous = generation_one_weights()
        with ProcessPoolExecutor(max_workers=3, initializer=torch.set_num_threads,
                                 initargs=(1,)) as pool:
            replay = pool.submit(dataset, 160, 42, True, 96)
            fresh = pool.submit(dataset, args.games, args.seed + 2, True, args.iterations, 2)
            held_out = pool.submit(dataset, args.validation_games, args.seed + 3,
                                   False, args.iterations, 2)
            training = tuple(torch.cat(parts) for parts in zip(replay.result(), fresh.result()))
            validation = held_out.result()
        model = fit(training, validation, 329, args.epochs, args.seed, previous=previous)
        export(model, "mcts_selfplay_gen2_blend", use_bfs=True, blend=0.25)
