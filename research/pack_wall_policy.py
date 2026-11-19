"""Build standalone learned and widened-heuristic variants for paired matches."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ANCHOR = "            lst = lst[:kmax]\n"
LEARNED = '''            if ply == 1 and perf_counter() < self.deadline:
                lst += learned_walls(self, s, dS, dO, lst)
'''
WIDER = '''            if ply == 1 and perf_counter() < self.deadline:
                wide = self.scored_walls(s, m, dS, dO, p["TL"], kmax + 2)
                lst += wide[kmax:]
'''
PREDICT = '''
def learned_walls(engine, side, own_dist, enemy_dist, shortlist):
    rotate = engine.goals[side] == 8

    def slot(index):
        return (index & 64) + 63 - (index & 63) if rotate else index

    positions = [engine.pos[side], engine.pos[1 - side]]
    inputs = [(p * 81 + (80 - pos if rotate else pos), 1.0)
              for p, pos in enumerate(positions)]
    walls = engine.W
    while walls:
        wall = walls & -walls
        inputs.append((162 + slot(wall.bit_length() - 1), 1.0))
        walls ^= wall
    for index, value in enumerate((engine.barr[side] / 10, engine.barr[1 - side] / 10,
                                   own_dist / 8, enemy_dist / 8), 290):
        inputs.append((index, value))
    hidden = tuple(max(0, bias + sum(row[i] * v for i, v in inputs))
                   for row, bias in zip(WALL_INPUT, WALL_HIDDEN_BIAS))
    excluded = {index for _, index, _, _ in shortlist}
    candidates = [(sum(map(mul, hidden, WALL_OUTPUT[slot(i)])) + WALL_OUTPUT_BIAS[slot(i)], i)
                  for i in range(128) if i not in excluded and not engine.W & CONF[i]]
    candidates.sort(reverse=True)
    out = []
    for score, index in candidates:
        if perf_counter() >= engine.deadline:
            break
        updated = make_masks(engine.bD ^ WALL_D[index], engine.bR ^ WALL_R[index])
        n_own = dist(positions[0], engine.goals[side], updated)
        n_enemy = dist(positions[1], engine.goals[1 - side], updated)
        if max(n_own, n_enemy) < 999:
            out.append((score, index, n_enemy, n_own))
            if len(out) == 2:
                break
    return out
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    weights = json.loads(args.weights.read_text(encoding="utf-8"))["state_dict"]
    source = (ROOT / "submissions" / "24125015.py").read_text(encoding="utf-8")
    if source.count(ANCHOR) != 1:
        raise ValueError("Could not uniquely locate the wall candidate shortlist")
    constants = {"WALL_INPUT": weights["0.weight"], "WALL_HIDDEN_BIAS": weights["0.bias"],
                 "WALL_OUTPUT": weights["2.weight"], "WALL_OUTPUT_BIAS": weights["2.bias"]}
    learned = source.replace(ANCHOR, ANCHOR + LEARNED)
    learned += "\nfrom operator import mul\n"
    learned += "\n".join(f"{name} = {value!r}" for name, value in constants.items())
    learned += "\n" + PREDICT
    wider = source.replace(ANCHOR, ANCHOR + WIDER)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, code in (("wall_learned", learned), ("wall_wide", wider)):
        path = args.output / (name + ".py")
        compile(code, str(path), "exec")
        path.write_text(code, encoding="utf-8")


if __name__ == "__main__":
    main()
