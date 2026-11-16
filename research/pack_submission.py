"""Bake tuned parameters / evaluation weights into a single submission file.

    python pack_submission.py --agent quoridor_agent.py --params tuned_params.json \
        --eval eval_weights.json --out MSSV.py

Rewrites the two marked blocks in the agent file, byte-compiles the result, then runs a
smoke test in a fresh interpreter (start position + a mid-game position) and reports the
time per move and the file size.
"""

import argparse
import json
import re
import subprocess
import sys
import textwrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="quoridor_agent.py")
    ap.add_argument("--params", default=None)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--out", default="submission.py")
    a = ap.parse_args()

    src = open(a.agent, encoding="utf-8").read()
    if a.params:
        new_p = json.load(open(a.params))
        new_p = new_p.get("params", new_p)
        m0 = re.search(r"# <<PARAMS_BEGIN>>(.*?)# <<PARAMS_END>>", src, flags=re.S)
        assert m0, "PARAMS markers not found"
        ns = {}
        exec(m0.group(1), ns)                       # current PARAMS of the agent file
        merged = dict(ns["PARAMS"])
        merged.update(new_p)                        # tuned keys override, the rest are kept
        items = ", ".join('"%s": %r' % (k, v) for k, v in merged.items())
        block = "# <<PARAMS_BEGIN>>\nPARAMS = {%s}\n# <<PARAMS_END>>" % items
        src = re.sub(r"# <<PARAMS_BEGIN>>.*?# <<PARAMS_END>>", lambda m: block, src, flags=re.S)
    if a.eval:
        d = json.load(open(a.eval))
        w = d["EVAL_W"] if isinstance(d, dict) else d
        assert len(w) == 16, "EVAL_W must have 16 numbers"
        block = "# <<EVAL_BEGIN>>\nEVAL_W = [%s]\n# <<EVAL_END>>" % ", ".join(repr(float(x)) for x in w)
        src, n = re.subn(r"# <<EVAL_BEGIN>>.*?# <<EVAL_END>>", lambda m: block, src, flags=re.S)
        assert n == 1, "EVAL markers not found"
    open(a.out, "w", encoding="utf-8").write(src)
    compile(src, a.out, "exec")

    test = r'''
import importlib.util, sys, time
s = importlib.util.spec_from_file_location("sub", sys.argv[1]); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
def obs(me, op, h, v, wm, wo, you_goal=0):
    return {"player_id": 0, "turn": 10,
            "you": {"position": me, "goal_row": you_goal, "walls_remaining": wm},
            "opponent": {"position": op, "goal_row": 8 - you_goal, "walls_remaining": wo},
            "walls": {"horizontal": h, "vertical": v}}
cases = {"start": obs([8, 4], [0, 4], [], [], 10, 10),
         "mid": obs([5, 3], [3, 5], [[4, 3], [3, 5], [5, 6]], [[2, 2], [6, 4]], 8, 7),
         "flipped": obs([3, 3], [5, 5], [[4, 3], [3, 5]], [[2, 2]], 8, 8, you_goal=8)}
for name, o in cases.items():
    t = time.perf_counter(); act = m.choose_action(o); dt = time.perf_counter() - t
    info = getattr(m, "LAST_INFO", {})
    print("  %-8s -> %s   %.0f ms, depth %s" % (name, act, dt * 1000, info.get("depth")))
    assert "error" not in info, info
'''
    r = subprocess.run([sys.executable, "-I", "-c", test, a.out], capture_output=True, text=True)
    print(r.stdout, r.stderr)
    if r.returncode:
        sys.exit("smoke test FAILED")
    import os
    print("wrote %s (%.1f KB), smoke test OK" % (a.out, os.path.getsize(a.out) / 1024.0))


if __name__ == "__main__":
    main()
