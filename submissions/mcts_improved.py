"""Improved MCTS Agent for Wrongway Arena.

Key architectural improvements over mcts_agent:
1. Strict Wall Conservation (Economy): Prevents early wall exhaustion by requiring
   gain >= 2.0 unless defending against an immediate goal threat, with extra penalty
   when having fewer walls than the opponent.
2. Anti-Trap / Counter-Wall Awareness: Evaluates whether moving to a square allows
   the opponent to drop a devastating proximity wall (+3 or more steps detour).
3. Smarter Rollouts: Simulates opponent proximity counter-walls at shallow rollout
   depths so the search anticipates real-game blocking tactics.
4. Dynamic Time Management: Lightning-fast responses on forced or open moves,
   with 0.65s allocated for deep tactical conflicts.
"""

from functools import lru_cache
from math import log, sqrt, tanh
from random import random, randrange
from time import perf_counter
from typing import NamedTuple, Optional, Tuple, Dict, Any, List

SIZE = 9
ALL_CELLS = (1 << 81) - 1
LEFT_COLUMN = sum(1 << (9 * row) for row in range(9))
RIGHT_COLUMN = LEFT_COLUMN << 8
GOAL_MASKS = (511, 511 << 72)

# Tuned weights: (distance_diff, walls_diff, tempo, threats)
# Higher weight on wall conservation (0.42 vs 0.23) to value remaining walls higher.
HEURISTIC_WEIGHTS = (0.85, 0.42, 0.36, 0.80)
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
    return State(pawns, walls_left, horizontal, vertical, 1 - player, state.turns_left - 1, state.max_turns)


def terminal_value(state):
    if state.pawns[0] < SIZE:
        return 1.0
    if state.pawns[1] >= 72:
        return -1.0
    if state.turns_left <= 0:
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


def detect_trap_penalty(child_state, player, opponent):
    """Check if opponent can drop a wall near our new position that inflates our path by >= 3."""
    if child_state.walls_left[opponent] <= 0:
        return 0.0
    layers = routes(child_state)
    our_dist = distance(layers[player], child_state.pawns[player])
    pawn_row, pawn_col = divmod(child_state.pawns[player], SIZE)

    max_detour = 0
    # Check walls adjacent to our new pawn location
    for kind in ("H", "V"):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r, c = pawn_row + dr, pawn_col + dc
                if 0 <= r < 8 and 0 <= c < 8:
                    cell = r * SIZE + c
                    board = wall_board(child_state, kind, cell)
                    if board is None:
                        continue
                    our_new = distance(distance_layers(*board, player), child_state.pawns[player])
                    if our_new < 0:
                        continue  # illegal blocking wall
                    detour = our_new - our_dist
                    if detour > max_detour:
                        max_detour = detour
                        if max_detour >= 3:
                            return 1.8  # Heavy trap penalty
    return 0.0


def rank_actions(state, wall_limit, allowed_walls=None, check_traps=True):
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

    check_replies = enemy_distance <= 2
    ranked = []
    for cell in moves:
        action = ("move", cell)
        safe = True
        child = apply_action(state, action)
        if check_replies:
            safe = winning_move(child, opponent, pawn_moves(child, opponent)) is None
        
        move_score = own_distance - distance(layers[player], cell)
        # Apply anti-trap penalty if moving here allows a crippling opponent wall
        if check_traps and state.walls_left[opponent] > 0 and enemy_distance > 1:
            trap_cost = detect_trap_penalty(child, player, opponent)
            move_score -= trap_cost

        ranked.append((safe, move_score, action))

    walls = []
    if wall_limit and state.walls_left[player] and (state.turns_left > 1):
        candidates = allowed_walls
        if candidates is None:
            enemy_row, enemy_col = divmod(state.pawns[opponent], SIZE)
            candidates = [
                (kind, cell) for kind, cell in WALLS
                if abs(cell // SIZE - enemy_row) <= 2 and abs(cell % SIZE - enemy_col) <= 1
            ] if not threatened else WALLS

        # Wall Conservation Thresholds:
        # A wall costs 1 tempo.
        # - If threatened: any wall that delays the enemy (gain >= 1) is vital.
        # - If we have a significant wall surplus (>= 2 more walls): allow gain >= 1 to maintain control.
        # - If balanced or deficit: require gain >= 2 to prevent wasteful wall depletion.
        wall_diff = state.walls_left[player] - state.walls_left[opponent]
        if threatened or wall_diff >= 2:
            gain_floor = 0.9  # allows gain >= 1
        elif wall_diff >= 0:
            gain_floor = 1.4  # requires gain >= 2
        else:
            gain_floor = 1.9  # strict: requires gain >= 2

        for kind, cell in candidates:
            board = wall_board(state, kind, cell)
            if board is None:
                continue
            own = distance(distance_layers(*board, player), state.pawns[player])
            enemy = distance(distance_layers(*board, opponent), state.pawns[opponent])
            if min(own, enemy) < 0:
                continue
            
            gain = (enemy - enemy_distance) - (own - own_distance)
            if gain < gain_floor and not threatened:
                continue

            action = (kind, cell)
            safe = True
            if threatened:
                child = apply_action(state, action)
                safe = winning_move(child, opponent, pawn_moves(child, opponent)) is None

            # Wall score: net gain minus tempo cost (1.0), with surplus bonus
            wall_score = gain - 1.0 + (0.35 if wall_diff > 0 else -0.2)
            walls.append((safe, wall_score, action))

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
        (second - first) / 4.0,
        (state.walls_left[0] - state.walls_left[1]) / 4.0,  # Slightly amplified wall advantage
        1.0 if state.player == 0 else -1.0,
        threats[0] - threats[1],
    )


def evaluate(state, weights):
    terminal = terminal_value(state)
    if terminal is not None:
        return terminal
    return tanh(sum(weight * feature for weight, feature in zip(weights, features(state))))


def rollout(state, weights, deadline):
    """Rollout with awareness of opponent counter-walls at shallow depth."""
    for depth in range(6):
        if terminal_value(state) is not None or perf_counter() >= deadline:
            break
        # Depth 0 and 1: occasionally simulate placing a proximity wall
        if depth <= 1 and state.walls_left[state.player] and random() < 0.25:
            actions = rank_actions(state, 2, check_traps=False)
            action = actions[randrange(min(len(actions), 2))]
        else:
            action = rank_actions(state, 0, check_traps=False)[0]
        state = apply_action(state, action)
    return evaluate(state, weights)


class Node:
    def __init__(self, state, action=None):
        self.state = state
        self.action = action
        self.pending = None
        self.children = []
        self.visits = 0
        self.total = 0.0  # Always from Player 0's perspective


def search(state, allowed_walls, deadline, weights=HEURISTIC_WEIGHTS, iterations=None):
    root = Node(state)
    root.pending = rank_actions(state, 24, allowed_walls, check_traps=True)
    fallback = root.pending[0]
    if len(root.pending) == 1:
        return fallback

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
                node.pending = rank_actions(node.state, 8, check_traps=False)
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
    # Dynamic time allocation:
    legal_moves = observation["legal_moves"]
    # 1. Immediate win check:
    for m in legal_moves:
        if m[0] == observation["you"]["goal_row"]:
            return {"type": "move", "to": list(m)}

    turn = observation["turn"]
    # In wide-open opening turns (turn < 3 and no walls placed yet), 0.15s is ample.
    total_walls = len(observation["walls"]["horizontal"]) + len(observation["walls"]["vertical"])
    if turn < 4 and total_walls == 0:
        time_budget = 0.15
    else:
        time_budget = 0.65

    deadline = perf_counter() + time_budget
    state = from_observation(observation)
    walls = [(wall["orientation"], cell_index((wall["row"], wall["col"])))
             for wall in observation["legal_walls"]]
    return to_action(search(state, walls, deadline, VALUE_WEIGHTS))
