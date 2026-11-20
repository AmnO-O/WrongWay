"""Small offline AlphaZero/PUCT teacher over the WrongWay state representation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from policy_distill_common import canonical_action, encode20


@dataclass
class Node:
    prior: float = 1.0
    n: int = 0
    w: float = 0.0
    children: dict = field(default_factory=dict)
    expanded: bool = False

    @property
    def q(self):
        return self.w / self.n if self.n else 0.0


def legal_actions(agent, st, side, goals):
    moves = list(agent.pawn_moves(st[side], st[1 - side],
                                  agent._mask_cached(st[4], st[5])))
    if st[2 + side] > 0:
        for wall in range(128):
            if not st[6] & agent.CONF[wall] and agent.wall_legal(st, wall, goals):
                moves.append(81 + wall)
    return moves


def perspective(st, side, goals):
    """Return a state whose slot 0 is the current mover (dataset convention)."""
    if side == 0:
        return st, goals
    return ((st[1], st[0], st[3], st[2], st[4], st[5], st[6]),
            (goals[1], goals[0]))


def state_key(st, goals):
    return ",".join(str(x) for x in (*st, *goals))


class FrontierTeacher:
    def __init__(self, agent, model_path, device="cpu", threads=4,
                 c_puct=1.5):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.set_num_threads(threads)
        self.agent = agent
        self.device = torch.device(device)
        self.model = torch.jit.load(model_path, map_location=self.device).eval()
        self.c_puct = c_puct
        self.cache = {}

    def evaluate(self, st, side, goals):
        key = (st, side, goals)
        saved = self.cache.get(key)
        if saved is not None:
            return saved
        actions = legal_actions(self.agent, st, side, goals)
        fake_obs = {"legal_walls": []}
        tensor, rotate = encode20(self.agent, fake_obs, st, goals, side,
                                  force_recompute_legal=True)
        x = torch.from_numpy(tensor[None]).to(self.device)
        with torch.inference_mode():
            logits, value, _ = self.model(x)
        row = logits[0].detach().cpu().numpy()
        selected = np.asarray([row[canonical_action(a, rotate)] for a in actions],
                              dtype=np.float64)
        selected -= selected.max()
        probs = np.exp(selected); probs /= probs.sum()
        result = ({a: float(p) for a, p in zip(actions, probs)}, float(value.item()))
        if len(self.cache) > 50000:
            self.cache.clear()
        self.cache[key] = result
        return result

    def evaluate_batch(self, positions):
        """Evaluate unique leaves together; positions are (state, side, goals)."""
        results = [None] * len(positions)
        pending = {}
        for index, (st, side, goals) in enumerate(positions):
            key = (st, side, goals)
            saved = self.cache.get(key)
            if saved is not None:
                results[index] = saved
            else:
                pending.setdefault(key, []).append(index)
        if pending:
            metadata = []; tensors = []
            for key in pending:
                st, side, goals = key
                actions = legal_actions(self.agent, st, side, goals)
                tensor, rotate = encode20(
                    self.agent, {"legal_walls": []}, st, goals, side,
                    force_recompute_legal=True,
                )
                metadata.append((key, actions, rotate))
                tensors.append(tensor)
            x = torch.from_numpy(np.stack(tensors)).to(self.device)
            with torch.inference_mode():
                logits, values, _ = self.model(x)
            logits = logits.detach().cpu().numpy()
            values = values.detach().cpu().numpy().reshape(-1)
            for row_index, (key, actions, rotate) in enumerate(metadata):
                row = logits[row_index]
                selected = np.asarray(
                    [row[canonical_action(action, rotate)] for action in actions],
                    dtype=np.float64,
                )
                selected -= selected.max()
                probs = np.exp(selected); probs /= probs.sum()
                value = ({action: float(prob) for action, prob in zip(actions, probs)},
                         float(values[row_index]))
                self.cache[key] = value
                for index in pending[key]:
                    results[index] = value
            if len(self.cache) > 50000:
                self.cache.clear()
        return results

    def search_batch(self, positions, simulations=64, noise_frac=0.0,
                     dirichlet_alpha=0.3, rng=None):
        """Run independent PUCT roots while batching their neural leaf calls."""
        if any(self.agent.terminal(st, goals) >= 0 for st, _, goals in positions):
            raise ValueError("cannot search terminal state")
        evaluated = self.evaluate_batch(positions)
        roots = []
        root_values = []
        rng = rng if rng is not None else np.random.default_rng()
        for (priors, root_value) in evaluated:
            root = Node()
            root.children = {action: Node(prior=prior)
                             for action, prior in priors.items()}
            if noise_frac > 0.0 and root.children:
                noise = rng.dirichlet([dirichlet_alpha] * len(root.children))
                for child, value in zip(root.children.values(), noise):
                    child.prior = ((1.0 - noise_frac) * child.prior +
                                   noise_frac * float(value))
            root.expanded = True
            roots.append(root); root_values.append(root_value)

        for _ in range(simulations):
            traversals = []
            leaves = []
            for root, (st, side, goals) in zip(roots, positions):
                node = root; cur = st; who = side; path = [root]
                winner = -1; value = None
                while node.expanded:
                    sqrt_n = math.sqrt(node.n + 1.0)
                    best_action = max(
                        sorted(node.children),
                        key=lambda action: (
                            -node.children[action].q if node.children[action].n else 0.0
                        ) + self.c_puct * node.children[action].prior * sqrt_n /
                        (1 + node.children[action].n),
                    )
                    node = node.children[best_action]
                    cur = self.agent.apply(cur, who, best_action)
                    who = 1 - who
                    path.append(node)
                    winner = self.agent.terminal(cur, goals)
                    if winner >= 0:
                        value = 1.0 if winner == who else -1.0
                        break
                leaf_index = None
                if winner < 0:
                    leaf_index = len(leaves)
                    leaves.append((cur, who, goals))
                traversals.append((node, path, value, leaf_index))
            leaf_values = self.evaluate_batch(leaves) if leaves else []
            for node, path, value, leaf_index in traversals:
                if leaf_index is not None:
                    priors, value = leaf_values[leaf_index]
                    node.children = {action: Node(prior=prior)
                                     for action, prior in priors.items()}
                    node.expanded = True
                current = value
                for item in reversed(path):
                    item.n += 1; item.w += current; current = -current

        output = []
        for root, root_value in zip(roots, root_values):
            stats = [{"action": action, "visits": child.n,
                      "q": -child.q, "prior": child.prior}
                     for action, child in root.children.items()]
            stats.sort(key=lambda x: (x["visits"], x["q"], -x["action"]),
                       reverse=True)
            output.append({"root_value": root_value, "search_value": root.q,
                           "simulations": simulations, "actions": stats,
                           "best_action": stats[0]["action"]})
        return output

    def search(self, st, side, goals, simulations=64, noise_frac=0.0,
               dirichlet_alpha=0.3, rng=None):
        if self.agent.terminal(st, goals) >= 0:
            raise ValueError("cannot search terminal state")
        root = Node()
        priors, root_value = self.evaluate(st, side, goals)
        root.children = {a: Node(prior=p) for a, p in priors.items()}
        if noise_frac > 0.0 and root.children:
            rng = rng if rng is not None else np.random.default_rng()
            noise = rng.dirichlet([dirichlet_alpha] * len(root.children))
            for child, n in zip(root.children.values(), noise):
                child.prior = (1.0 - noise_frac) * child.prior + noise_frac * float(n)
        root.expanded = True

        for _ in range(simulations):
            node = root; cur = st; who = side; path = [root]
            while node.expanded:
                sqrt_n = math.sqrt(node.n + 1.0)
                best_a = max(
                    sorted(node.children),
                    key=lambda a: (-node.children[a].q if node.children[a].n else 0.0)
                    + self.c_puct * node.children[a].prior * sqrt_n /
                    (1 + node.children[a].n),
                )
                node = node.children[best_a]
                cur = self.agent.apply(cur, who, best_a)
                who = 1 - who
                path.append(node)
                winner = self.agent.terminal(cur, goals)
                if winner >= 0:
                    value = 1.0 if winner == who else -1.0
                    break
            else:
                winner = -1

            if winner < 0:
                priors, value = self.evaluate(cur, who, goals)
                node.children = {a: Node(prior=p) for a, p in priors.items()}
                node.expanded = True

            v = value
            for item in reversed(path):
                item.n += 1; item.w += v; v = -v

        stats = []
        for action, child in root.children.items():
            stats.append({"action": action, "visits": child.n,
                          "q": -child.q, "prior": child.prior})
        stats.sort(key=lambda x: (x["visits"], x["q"], -x["action"]), reverse=True)
        return {"root_value": root_value, "search_value": root.q,
                "simulations": simulations, "actions": stats,
                "best_action": stats[0]["action"]}
