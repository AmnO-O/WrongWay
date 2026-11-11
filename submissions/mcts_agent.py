"""Standalone Wrongway agent with a lightweight simulator and UCT search."""

from functools import lru_cache
from math import log, sqrt, tanh
from random import random, randrange
from time import perf_counter
from typing import NamedTuple


SIZE = 9
ALL_CELLS = (1 << 81) - 1
LEFT_COLUMN = sum(1 << (9 * row) for row in range(9))
RIGHT_COLUMN = LEFT_COLUMN << 8
GOAL_MASKS = (511, 511 << 72)
HEURISTIC_WEIGHTS = (0.85, 0.23, 0.36, 0.75)
VALUE_WEIGHTS = HEURISTIC_WEIGHTS


class State(NamedTuple):
    pawns: tuple
    walls_left: tuple
    horizontal: int
    vertical: int
    player: int
    turns_left: int
    max_turns: int = 500


def cell_index(position):
    return position[0] * SIZE + position[1]


def from_observation(observation):
    players = [observation["you"], observation["opponent"]]
    if observation["player_id"] == 1:
        players.reverse()
    return State(
        tuple(cell_index(player["position"]) for player in players),
        tuple(player["walls_remaining"] for player in players),
        sum(1 << cell_index(cell) for cell in observation["walls"]["horizontal"]),
        sum(1 << cell_index(cell) for cell in observation["walls"]["vertical"]),
        observation["current_player"],
        observation["max_turns"] - observation["turn"],
        observation["max_turns"],
    )


def apply_action(state, action):
    kind, cell = action
    player = state.player
    pawns = state.pawns
    walls_left = state.walls_left
    horizontal, vertical = state.horizontal, state.vertical
    if kind == "move":
        pawns = (cell, pawns[1]) if player == 0 else (pawns[0], cell)
    elif kind in ("H", "V"):
        walls_left = (
            walls_left[0] - (player == 0), walls_left[1] - (player == 1)
        )
        if kind == "H":
            horizontal |= 1 << cell
        else:
            vertical |= 1 << cell
    return State(pawns, walls_left, horizontal, vertical, 1 - player,
                 state.turns_left - 1, state.max_turns)


def terminal_value(state):
    if state.pawns[0] < SIZE:
        return 1.0
    if state.pawns[1] >= 72:
        return -1.0
    if state.turns_left == 0:
        return 0.0
    return None


@lru_cache(maxsize=4096)
def open_edges(horizontal, vertical):
    """Bit masks of cells that have an open edge in each direction."""
    blocked_down = horizontal | (horizontal << 1)
    blocked_right = vertical | (vertical << SIZE)
    return (
        ALL_CELLS & ~(GOAL_MASKS[0] | (blocked_down << SIZE)),
        ALL_CELLS & ~(GOAL_MASKS[1] | blocked_down),
        ALL_CELLS & ~(LEFT_COLUMN | (blocked_right << 1)),
        ALL_CELLS & ~(RIGHT_COLUMN | blocked_right),
    )


def pawn_moves(state, player):
    edges = open_edges(state.horizontal, state.vertical)
    cell, opponent = state.pawns[player], state.pawns[1 - player]
    start, other = 1 << cell, 1 << opponent
    offsets = (-SIZE, SIZE, -1, 1)
    moves = []
    for direction, offset in enumerate(offsets):
        if not edges[direction] & start:
            continue
        adjacent = cell + offset
        if adjacent != opponent:
            moves.append(adjacent)
        elif edges[direction] & other:
            moves.append(opponent + offset)
        else:
            sides = (2, 3) if direction < 2 else (0, 1)
            moves.extend(opponent + offsets[side] for side in sides if edges[side] & other)
    return moves


@lru_cache(maxsize=4096)
def distance_layers(horizontal, vertical, player):
    """Multi-source BFS from the goal, expanding whole layers as bit sets."""
    up, down, left, right = open_edges(horizontal, vertical)
    frontier = visited = GOAL_MASKS[player]
    layers = []
    while frontier:
        layers.append(frontier)
        frontier = (
            ((frontier & up) >> SIZE) | ((frontier & down) << SIZE)
            | ((frontier & left) >> 1) | ((frontier & right) << 1)
        ) & ~visited
        visited |= frontier
    return layers


def distance(layers, cell):
    bit = 1 << cell
    return next((steps for steps, layer in enumerate(layers) if layer & bit), -1)


def routes(state):
    return tuple(distance_layers(state.horizontal, state.vertical, player) for player in (0, 1))


WALLS = tuple((kind, row * SIZE + col) for kind in ("H", "V")
              for row in range(8) for col in range(8))


def wall_board(state, kind, cell):
    bit = 1 << cell
    row, col = divmod(cell, SIZE)
    if (state.horizontal | state.vertical) & bit:
        return None
    if kind == "H":
        neighbors = ((bit >> 1) if col > 0 else 0) | ((bit << 1) if col < 7 else 0)
        if not state.horizontal & neighbors:
            return state.horizontal | bit, state.vertical
    else:
        neighbors = ((bit >> SIZE) if row > 0 else 0) | ((bit << SIZE) if row < 7 else 0)
        if not state.vertical & neighbors:
            return state.horizontal, state.vertical | bit
    return None


def winning_move(state, player, moves):
    return next((cell for cell in moves if (1 << cell) & GOAL_MASKS[player]), None)


def rank_actions(state, wall_limit, allowed_walls=None):
    player, opponent = state.player, 1 - state.player
    moves = pawn_moves(state, player)
    win = winning_move(state, player, moves)
    if win is not None:
        return [("move", win)]

    layers = routes(state)
    own_distance = distance(layers[player], state.pawns[player])
    enemy_distance = distance(layers[opponent], state.pawns[opponent])
    threatened = enemy_distance <= 2 and (
        winning_move(state, opponent, pawn_moves(state, opponent)) is not None
    )
    # A jump made possible by our pawn move can create a new winning reply.
    check_replies = enemy_distance <= 2
    ranked = []
    for cell in moves:
        action = ("move", cell)
        safe = True
        if check_replies:
            child = apply_action(state, action)
            safe = winning_move(child, opponent, pawn_moves(child, opponent)) is None
        ranked.append((safe, own_distance - distance(layers[player], cell), action))

    walls = []
    if wall_limit and state.walls_left[player] and (state.turns_left > 1):
        candidates = allowed_walls
        if candidates is None:
            enemy_row, enemy_col = divmod(state.pawns[opponent], SIZE)
            candidates = [
                (kind, cell) for kind, cell in WALLS
                if abs(cell // SIZE - enemy_row) <= 2 and abs(cell % SIZE - enemy_col) <= 1
            ] if not threatened else WALLS
        for kind, cell in candidates:
            board = wall_board(state, kind, cell)
            if board is None:
                continue
            own = distance(distance_layers(*board, player), state.pawns[player])
            enemy = distance(distance_layers(*board, opponent), state.pawns[opponent])
            if min(own, enemy) < 0:
                continue
            action = (kind, cell)
            safe = True
            if threatened:
                child = apply_action(state, action)
                safe = winning_move(child, opponent, pawn_moves(child, opponent)) is None
            gain = (enemy - enemy_distance) - (own - own_distance)
            walls.append((safe, gain - 0.4, action))
        walls.sort(reverse=True)
    ranked.extend(walls[:wall_limit])
    ranked.sort(reverse=True)
    return [action for _, _, action in ranked] or [("pass", 0)]


def features(state):
    layers = routes(state)
    first = distance(layers[0], state.pawns[0])
    second = distance(layers[1], state.pawns[1])
    threats = [
        int(steps <= 2 and winning_move(state, player, pawn_moves(state, player)) is not None)
        for player, steps in enumerate((first, second))
    ]
    return (
        (second - first) / 4,
        (state.walls_left[0] - state.walls_left[1]) / 5,
        1.0 if state.player == 0 else -1.0,
        threats[0] - threats[1],
    )


def evaluate(state, weights):
    terminal = terminal_value(state)
    if terminal is not None:
        return terminal
    if callable(weights):
        return weights(state)
    return tanh(sum(weight * feature for weight, feature in zip(weights, features(state))))


def board_features(state, use_bfs=False):
    """Sparse features, with the player to move always facing row zero."""
    player = state.player
    own, enemy = state.pawns[player], state.pawns[1 - player]
    if player == 1:
        own, enemy = 80 - own, 80 - enemy
    inputs = [(own, 1.0), (81 + enemy, 1.0)]
    for offset, walls in ((162, state.horizontal), (243, state.vertical)):
        while walls:
            bit = walls & -walls
            cell = bit.bit_length() - 1
            # A wall anchor is the top-left of its 2x2 square.
            inputs.append((offset + (70 - cell if player == 1 else cell), 1.0))
            walls ^= bit
    inputs.extend(((324, state.walls_left[player] / 10),
                   (325, state.walls_left[1 - player] / 10),
                   (326, state.turns_left / state.max_turns)))
    if use_bfs:
        layers = routes(state)
        for index, side in enumerate((player, 1 - player), 327):
            inputs.append((index, distance(layers[side], state.pawns[side]) / 8))
    return inputs


def make_board_evaluator(rows, bias, output, output_bias, use_bfs):
    """Run a trained one-hidden-layer value network using only Python."""
    def board_value(state):
        hidden = list(bias)
        for index, feature in board_features(state, use_bfs):
            if feature:
                for unit, weight in enumerate(rows[index]):
                    hidden[unit] += weight * feature
        value = tanh(output_bias + sum(w * max(0.0, h) for w, h in zip(output, hidden)))
        return value if state.player == 0 else -value

    return board_value


def rollout(state, weights, deadline):
    for depth in range(6):
        if terminal_value(state) is not None or perf_counter() >= deadline:
            break
        if depth == 0 and state.walls_left[state.player] and random() < 0.22:
            actions = rank_actions(state, 2)
            action = actions[randrange(min(len(actions), 2))]
        else:
            action = rank_actions(state, 0)[0]
        state = apply_action(state, action)
    return evaluate(state, weights)


class Node:
    def __init__(self, state, action=None):
        self.state = state
        self.action = action
        self.pending = None
        self.children = []
        self.visits = 0
        self.total = 0.0  # Always from player 0's perspective.


def search(state, allowed_walls, deadline, weights=HEURISTIC_WEIGHTS, iterations=None,
           visit_counts=None):
    root = Node(state)
    root.pending = rank_actions(state, 24, allowed_walls)
    fallback = root.pending[0]
    if len(root.pending) == 1:
        if visit_counts is not None:
            visit_counts[fallback] = 1
        return fallback

    # If a pawn can win next turn, eliminate actions that allow that reply
    # when at least one considered action can prevent it.
    opponent = 1 - state.player
    if distance(routes(state)[opponent], state.pawns[opponent]) <= 2:
        safe = []
        for action in root.pending:
            child = apply_action(state, action)
            if terminal_value(child) is not None or (
                winning_move(child, opponent, pawn_moves(child, opponent)) is None
            ):
                safe.append(action)
        if safe:
            root.pending = safe
            fallback = safe[0]

    while perf_counter() < deadline and (iterations is None or root.visits < iterations):
        node = root
        path = [node]
        while terminal_value(node.state) is None and perf_counter() < deadline:
            if node.pending is None:
                node.pending = rank_actions(node.state, 10)
            # Open more wall branches as the position receives more visits.
            pawn_count = sum(action[0] == "move" for action in node.pending)
            pawn_count += sum(child.action[0] == "move" for child in node.children)
            width = pawn_count + 2 + int(sqrt(node.visits / 5))
            if node.pending and len(node.children) < width:
                action = node.pending.pop(0)
                child = Node(apply_action(node.state, action), action)
                node.children.append(child)
                node = child
                path.append(node)
                break
            direction = 1 if node.state.player == 0 else -1
            exploration = log(node.visits)
            node = max(node.children, key=lambda child: (
                direction * child.total / child.visits
                + 1.15 * sqrt(exploration / child.visits)
            ))
            path.append(node)
        value = rollout(node.state, weights, deadline)
        for visited in path:
            visited.visits += 1
            visited.total += value
    if visit_counts is not None:
        visit_counts.update((child.action, child.visits) for child in root.children)
        if not root.children:
            visit_counts[fallback] = 1
    return max(root.children, key=lambda child: child.visits).action if root.children else fallback


def to_action(action):
    kind, cell = action
    if kind == "move":
        return {"type": "move", "to": list(divmod(cell, SIZE))}
    if kind == "pass":
        return {"type": "pass"}
    row, col = divmod(cell, SIZE)
    return {"type": "wall", "orientation": kind, "row": row, "col": col}


def choose_action(observation):
    deadline = perf_counter() + 0.75
    state = from_observation(observation)
    walls = [(wall["orientation"], cell_index((wall["row"], wall["col"])))
             for wall in observation["legal_walls"]]
    return to_action(search(state, walls, deadline, VALUE_WEIGHTS))
