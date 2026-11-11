"""AlphaZero-style PUCT, self-play, and policy/value training for Wrongway."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
from math import sqrt
from time import perf_counter

import numpy as np

from submissions import mcts_agent as rules


MOVES = 81
ANCHORS = 64
PASS = MOVES + 2 * ANCHORS
ACTIONS = PASS + 1
FEATURES = 327


def action_index(action, player):
    """Use side-to-move coordinates for the shared policy head."""
    kind, cell = action
    if kind == "pass":
        return PASS
    if kind == "move":
        return cell if player == 0 else 80 - cell
    if player == 1:
        cell = 70 - cell
    row, col = divmod(cell, 9)
    return MOVES + (ANCHORS if kind == "V" else 0) + row * 8 + col


@lru_cache(maxsize=4096)
def legal_actions(state):
    if rules.terminal_value(state) is not None:
        return ()
    actions = [("move", cell) for cell in rules.pawn_moves(state, state.player)]
    if state.walls_left[state.player]:
        for action in rules.WALLS:
            board = rules.wall_board(state, *action)
            if board is not None and all(
                rules.distance(rules.distance_layers(*board, side), state.pawns[side]) >= 0
                for side in (0, 1)
            ):
                actions.append(action)
    actions.append(("pass", 0))
    return tuple(actions)


def encode(state):
    inputs = np.zeros(FEATURES, dtype=np.float32)
    for index, value in rules.board_features(state):
        inputs[index] = value
    return inputs


def player_value(value_p0, player):
    return value_p0 if player == 0 else -value_p0


@dataclass
class Edge:
    action: tuple
    prior: float
    visits: int = 0
    total: float = 0.0  # Value for the player choosing this edge.
    child: object = None


@dataclass
class Node:
    state: rules.State
    edges: list = field(default_factory=list)
    visits: int = 0


def expand(node, evaluate):
    state = node.state
    terminal = rules.terminal_value(state)
    if terminal is not None:
        return player_value(terminal, state.player)
    logits, value = evaluate(state)
    actions = legal_actions(state)
    scores = logits[[action_index(action, state.player) for action in actions]]
    priors = np.exp(scores - scores.max())
    priors /= priors.sum()
    node.edges = [Edge(action, float(prior)) for action, prior in zip(actions, priors)]
    return float(value)


def search(state, evaluate, simulations, rng=None, cpuct=1.5, deadline=float("inf")):
    """Return root edges after PUCT. Pass an RNG only for self-play root noise."""
    if simulations < 1 or rules.terminal_value(state) is not None:
        raise ValueError("Search requires a live state and at least one simulation.")
    root = Node(state)
    expand(root, evaluate)
    if rng is not None:
        noise = rng.dirichlet([10.0 / len(root.edges)] * len(root.edges))
        for edge, sample in zip(root.edges, noise):
            edge.prior = 0.75 * edge.prior + 0.25 * float(sample)

    for _ in range(simulations):
        if perf_counter() >= deadline:
            break
        node = root
        path = []
        while node.edges:
            exploration = cpuct * sqrt(max(1, node.visits))
            edge = max(node.edges, key=lambda edge: (
                (edge.total / edge.visits if edge.visits else 0.0)
                + exploration * edge.prior / (1 + edge.visits)
            ))
            path.append((node, edge))
            if edge.child is None:
                edge.child = Node(rules.apply_action(node.state, edge.action))
                node = edge.child
                value = expand(node, evaluate)
                break
            node = edge.child
        else:
            value = player_value(rules.terminal_value(node.state), node.state.player)
        for parent, edge in reversed(path):
            value = -value
            edge.total += value
            edge.visits += 1
            parent.visits += 1
    return root.edges


def visit_policy(edges, player):
    policy = np.zeros(ACTIONS, dtype=np.float32)
    for edge in edges:
        policy[action_index(edge.action, player)] = edge.visits
    return policy / policy.sum()


def self_play(evaluate, simulations, rng, max_turns=500, opening_moves=30, action_counts=None):
    state = rules.State((76, 4), (10, 10), 0, 0, 0, max_turns, max_turns)
    history = []
    while (winner := rules.terminal_value(state)) is None:
        edges = search(state, evaluate, simulations, rng)
        policy = visit_policy(edges, state.player)
        history.append((state, policy))
        if len(history) <= opening_moves:
            weights = np.array([edge.visits for edge in edges], dtype=np.float64)
            edge = edges[rng.choice(len(edges), p=weights / weights.sum())]
        else:
            edge = max(edges, key=lambda edge: edge.visits)
        if action_counts is not None:
            kind = edge.action[0]
            action_counts[kind] = action_counts.get(kind, 0) + 1
        state = rules.apply_action(state, edge.action)
    return [(encode(state), policy, player_value(winner, state.player))
            for state, policy in history], winner


def make_model():
    from torch import nn

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(FEATURES, 64), nn.ReLU())
            self.policy = nn.Linear(64, ACTIONS)
            self.value = nn.Linear(64, 1)

        def forward(self, states):
            features = self.trunk(states)
            return self.policy(features), self.value(features).tanh().squeeze(-1)

    return Network()


def model_parameters(model):
    return [(layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
            for layer in (model.trunk[0], model.policy, model.value)]


def inference(matrices):
    """Use a frozen model snapshot for single-state NumPy inference."""
    (trunk, trunk_bias), (policy, policy_bias), (value, value_bias) = matrices

    def evaluate(state):
        # The input planes are sparse. Sum only features present on this board.
        hidden = trunk_bias.copy()
        for index, feature in rules.board_features(state):
            hidden += trunk[index] * feature
        hidden = np.maximum(hidden, 0)
        return hidden @ policy + policy_bias, np.tanh(hidden @ value + value_bias).item()

    return evaluate


def play_game(task):
    matrices, simulations, seed, max_turns = task
    action_counts = {}
    examples, result = self_play(inference(matrices), simulations, np.random.default_rng(seed),
                                 max_turns, action_counts=action_counts)
    return examples, result, action_counts.get("pass", 0)


def play_teacher_game(task):
    from random import seed as seed_rollouts

    simulations, seed, max_turns = task
    rng = np.random.default_rng(seed)
    seed_rollouts(seed)
    state = rules.State((76, 4), (10, 10), 0, 0, 0, max_turns, max_turns)
    history = []
    passes = 0
    while (winner := rules.terminal_value(state)) is None:
        counts = {}
        best = rules.search(state, rules.WALLS, float("inf"), iterations=simulations,
                            visit_counts=counts)
        policy = np.zeros(ACTIONS, dtype=np.float32)
        actions = list(counts)
        indexes = [action_index(action, state.player) for action in actions]
        visits = np.array(list(counts.values()), dtype=np.float64)
        probabilities = visits / visits.sum()
        policy[indexes] = probabilities
        history.append((state, policy))
        action = actions[rng.choice(len(actions), p=probabilities)] if len(history) <= 12 else best
        passes += action[0] == "pass"
        state = rules.apply_action(state, action)
    return [(encode(state), policy, player_value(winner, state.player))
            for state, policy in history], winner, passes


def train_round(model, optimizer, examples, batch_size=128):
    import torch

    boards, policies, outcomes = (torch.from_numpy(np.stack(items))
                                  for items in zip(*examples))
    outcomes = outcomes.float()
    totals = torch.zeros(2)
    for indexes in torch.randperm(len(boards)).split(batch_size):
        logits, values = model(boards[indexes])
        policy_loss = -(policies[indexes] * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
        value_loss = (values - outcomes[indexes]).square().mean()
        optimizer.zero_grad()
        (policy_loss + value_loss).backward()
        optimizer.step()
        totals += torch.stack((policy_loss.detach(), value_loss.detach())) * len(indexes)
    return (totals / len(boards)).tolist()


def export_agent(model, path):
    """Export the same rules and PUCT with a standard-library-only evaluator."""
    from inspect import getsource
    from pathlib import Path

    rule_names = (
        "State", "cell_index", "from_observation", "apply_action", "terminal_value",
        "open_edges", "pawn_moves", "distance_layers", "distance", "routes",
        "wall_board", "board_features", "to_action",
    )
    constants = ("SIZE", "ALL_CELLS", "LEFT_COLUMN", "RIGHT_COLUMN", "GOAL_MASKS", "WALLS")
    parts = [
        '"""Standalone Wrongway policy/value PUCT bot generated by alphazero_wrongway.py."""',
        "from dataclasses import dataclass, field\nfrom functools import lru_cache\n"
        "from math import exp, sqrt, tanh\nfrom operator import mul\n"
        "from time import perf_counter\nfrom types import SimpleNamespace\n"
        "from typing import NamedTuple",
        "\n".join(f"{name} = {getattr(rules, name)!r}" for name in constants),
        f"MOVES = {MOVES}\nANCHORS = {ANCHORS}\nPASS = {PASS}",
        *(getsource(getattr(rules, name)) for name in rule_names),
        "rules = SimpleNamespace(" + ", ".join(f"{name}={name}" for name in (
            "State", "terminal_value", "pawn_moves", "wall_board", "distance",
            "distance_layers", "WALLS", "apply_action",
        )) + ")",
        *(getsource(item) for item in (action_index, legal_actions, player_value, Edge, Node, search)),
    ]
    (trunk, trunk_bias), (policy, policy_bias), (value, value_bias) = model_parameters(model)
    parts.append("\n".join(f"{name} = {weights.tolist()!r}" for name, weights in (
        ("TRUNK", trunk), ("TRUNK_BIAS", trunk_bias), ("POLICY", policy.T),
        ("POLICY_BIAS", policy_bias), ("VALUE", value[:, 0]), ("VALUE_BIAS", value_bias),
    )))
    parts.append('''
def evaluate_legal(state, indexes):
    hidden = TRUNK_BIAS.copy()
    for index, feature in board_features(state):
        if feature:
            for unit, weight in enumerate(TRUNK[index]):
                hidden[unit] += weight * feature
    hidden = [max(0.0, unit) for unit in hidden]
    scores = [POLICY_BIAS[i] + sum(map(mul, hidden, POLICY[i])) for i in indexes]
    return scores, tanh(VALUE_BIAS[0] + sum(map(mul, hidden, VALUE)))


def expand(node, evaluate):
    state = node.state
    terminal = terminal_value(state)
    if terminal is not None:
        return player_value(terminal, state.player)
    actions = legal_actions(state)
    scores, value = evaluate(state, [action_index(action, state.player) for action in actions])
    peak = max(scores)
    probabilities = [exp(score - peak) for score in scores]
    total = sum(probabilities)
    node.edges = [Edge(action, probability / total)
                  for action, probability in zip(actions, probabilities)]
    return value


def choose_action(observation):
    deadline = perf_counter() + 0.75
    state = from_observation(observation)
    edges = search(state, evaluate_legal, 1_000_000, deadline=deadline)
    return to_action(max(edges, key=lambda edge: (edge.visits, edge.prior)).action)
''')
    Path(path).write_text("\n\n".join(parts), encoding="utf-8")


def main():
    import torch
    from collections import Counter, deque

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--games", type=int, default=8, help="Self-play games per round")
    parser.add_argument("--simulations", type=int, default=96)
    parser.add_argument("--max-turns", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--teacher-games", type=int, default=0)
    parser.add_argument("--teacher-simulations", type=int, default=128)
    parser.add_argument("--teacher-epochs", type=int, default=8)
    parser.add_argument("--checkpoint", help="Optional path for saved model weights")
    parser.add_argument("--from-checkpoint", help="Load weights before training or exporting")
    parser.add_argument("--export-agent", help="Write a standalone Arena agent to this .py path")
    parser.add_argument("--dataset", help="Optional .npz path for the final replay buffer")
    args = parser.parse_args()
    if min(args.rounds, args.teacher_games) < 0 or min(
        args.games, args.simulations, args.max_turns, args.workers,
        args.teacher_simulations, args.teacher_epochs,
    ) < 1:
        parser.error("Rounds must be nonnegative; games, simulations, max-turns and workers must be positive.")
    if args.rounds == 0 and (not args.from_checkpoint or not args.export_agent or args.dataset):
        parser.error("Export-only mode needs --from-checkpoint and --export-agent, without --dataset.")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = make_model()
    if args.from_checkpoint:
        model.load_state_dict(torch.load(args.from_checkpoint, map_location="cpu", weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    replay = deque(maxlen=100_000)
    workers = min(args.workers, max(args.games, args.teacher_games))
    with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        play = pool.map if pool else map
        if args.teacher_games:
            teacher_rng = np.random.default_rng(args.seed + 1)
            tasks = [(args.teacher_simulations, int(seed), args.max_turns)
                     for seed in teacher_rng.integers(0, 2**63 - 1, size=args.teacher_games)]
            results = Counter()
            for examples, result, _ in play(play_teacher_game, tasks):
                replay.extend(examples)
                results[result] += 1
            print(f"Teacher: P0/draw/P1 {results[1]}/{results[0]}/{results[-1]}, "
                  f"{len(replay)} samples", flush=True)
            for epoch in range(1, args.teacher_epochs + 1):
                policy_loss, value_loss = train_round(model, optimizer, replay)
                print(f"Teacher epoch {epoch}: policy {policy_loss:.4f}, value {value_loss:.4f}",
                      flush=True)
        for number in range(1, args.rounds + 1):
            matrices = model_parameters(model)
            results = Counter()
            moves = passes = 0
            tasks = [(matrices, args.simulations, int(seed), args.max_turns)
                     for seed in rng.integers(0, 2**63 - 1, size=args.games)]
            for game, (examples, result, game_passes) in enumerate(play(play_game, tasks), 1):
                replay.extend(examples)
                results[result] += 1
                moves += len(examples)
                passes += game_passes
                print(f"Round {number} game {game}/{args.games}: "
                      f"{len(examples)} moves, {game_passes} passes, P0 outcome {result:+g}",
                      flush=True)
            policy_loss, value_loss = train_round(model, optimizer, replay)
            print(f"Round {number}: P0/draw/P1 {results[1]}/{results[0]}/{results[-1]}, "
                  f"{passes}/{moves} passes, {len(replay)} samples, policy loss {policy_loss:.4f}, "
                  f"value loss {value_loss:.4f}", flush=True)

    if args.checkpoint:
        torch.save(model.state_dict(), args.checkpoint)
    if args.export_agent:
        export_agent(model, args.export_agent)
    if args.dataset:
        boards, policies, outcomes = map(np.stack, zip(*replay))
        np.savez_compressed(args.dataset, s=boards, pi=policies, z=outcomes)


if __name__ == "__main__":
    main()
