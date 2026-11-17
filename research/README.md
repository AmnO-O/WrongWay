# Wrongway / Quoridor bot — train, gate and ship

## Current status

- **Official submission:** `submissions/24125015.py` — v3 engine (wider wall candidates,
  partial-iteration acceptance, faster time management). Promoted 2026-11-17 after a
  600-game real-time gate (`+33.1 Elo [+5.3, +61.3]`), the pool gauntlet and official
  compliance. Previous file: `runs/20261117_003637/previous_24125015.py`.
- **Next candidate:** `research/quoridor_agent_v6.py` (v3 + `TF=1.0` + partial-results
  merge). Not yet gated.
- **Strongest external reference:** `submissions/web_bot_hard.py` (wrongway.app Hard).
- Full experiment history and commands: `research/RESULTS.md`.
- Do not edit the official file until a candidate passes every gate.

Note: the 0.1 s gauntlet is a regression screen, not a strength ranking. At 0.75 s the
champion beats `alpha_beta_master` (+70 Elo) and `relative_hybrid_zip` (+127 Elo), both of
which beat it in the 0.1 s gauntlet. Never promote or reject on a fast-TC result alone.

## Recommended pipeline

`research/pipeline.py` is the single entry point. It runs:

1. **Fast gate** — 400 paired, colour-swapped games at 0.1 s/move, SPRT(0, 10).
2. **Real-time gate** — the same at 0.75 s/move (the submission's own budget).
3. **Gauntlet** — fixed opponent pool, scored with the tournament formula `3W + D`.
4. **Official compliance** — `arena.run_match` in subprocesses, 1.0 s deadline,
   500 turns, plus import/stdlib/latency checks.
5. **Promotion** — pack, back up the old file and install only if every gate passes.

```bash
# Final gate for the v6 challenger; installs only on a pass.
py -3 research/pipeline.py \
    --candidate research/quoridor_agent_v6.py \
    --champion submissions/24125015.py \
    --fast-games 400 --real-games 400 \
    --pool-games 20 --compliance-games 10 \
    --promote-on-pass
```

Fast iteration without promotion:

```bash
py -3 research/pipeline.py \
    --candidate research/quoridor_agent_v6.py \
    --champion submissions/24125015.py \
    --fast-games 200 --skip-real --skip-pool --skip-compliance
```

Time-budget candidates (for example a 0.85 s `TIME_HARD`) must be gated with
`--real-time 0`, so the harness uses each agent's own budget instead of forcing
both to 0.75 s. Use `--real-on-fast-fail` when a change is expected to help only
at the real budget:

```bash
py -3 research/pipeline.py \
    --candidate research/quoridor_agent_v4.py \
    --champion submissions/24125015.py \
    --real-time 0 --real-games 200 \
    --real-on-fast-fail --skip-fast --skip-pool --skip-compliance
```

Standalone official compliance check:

```bash
py -3 research/official_compliance.py \
    --agent submissions/24125015.py \
    --opponent submissions/web_bot_hard.py \
    --games 10 --workers 4
```

The compliance checker reports `max`/`p99` move latency, illegal/error/timeout counts,
import time and any non-standard-library imports. Exit code 0 means compliant.

## Training / tuning loop

The engine is a hand-written bitboard alpha-beta. Offline tuning is useful, but every
change still has to pass the pipeline gates.

```bash
# 1. Generate diverse data (self-play + a strong opponent).
py -3 research/gen_selfplay.py --agent research/quoridor_agent_v3.py \
    --opponent submissions/web_bot_hard.py --opp-ratio 0.5 \
    --games 3000 --workers 12 --time 0.1 --out data/sp_001.npz

# 2. Fit the 16 evaluation weights (Texel / logistic regression).
py -3 research/fit_eval.py --data "data/*.npz" \
    --agent research/quoridor_agent_v3.py --blend 0.5 --out data/eval.json

# 3. Tune search parameters with SPSA.
py -3 research/spsa_tune.py --agent research/quoridor_agent_v3.py \
    --eval data/eval.json --iters 120 --games 160 --workers 12 \
    --time 0.1 --max-turns 500 --out data/tuned_params.json

# 4. Package into a single file (also runs a fresh-process smoke test).
py -3 research/pack_submission.py --agent research/quoridor_agent_v3.py \
    --params data/tuned_params.json --eval data/eval.json --out runs/candidate.py
```

Only `gen_selfplay.py` and `fit_eval.py` need `numpy`; the submission itself never
imports anything outside the standard library.

## Files

```text
quoridor_agent_v3.py    challenger engine (single-file submission format)
quoridor_agent.py       previous engine
pipeline.py             champion-challenger gates, gauntlet, promotion
official_compliance.py  official subprocess timing / import / legality check
arena_match.py          fast in-process match harness (paired games, SPRT, Elo)
gen_selfplay.py         self-play position generation -> data/*.npz
fit_eval.py             Texel fit of EVAL_W -> eval JSON
spsa_tune.py            SPSA over search/root parameters -> params JSON
pack_submission.py      bake params/eval into one file + smoke test
bitboard_dist.py        standalone bitboard distance sanity checks
```

`overnight.sh` and `overnight_loop.py` are legacy orchestrators. Prefer
`pipeline.py`; it uses the official 500-turn limit, a real-time gate and the
compliance checker.

## Rules of thumb

- A better validation loss is not a better bot. Only gate wins count.
- Use paired games with colours swapped and random openings; never tune on one opponent.
- 200 games resolve only about ±50 Elo. Small gains need 400–1000 games or SPRT.
- The optimum at 0.1 s/move is not the optimum at 0.75 s/move. Confirm time-management
  and search-parameter changes at the real budget.
- Keep `TIME_HARD` at 0.75 s. The official deadline is 1.0 s including IPC; the
  compliance checker must show `max < 0.9 s` and `p99 < 0.85 s`.
- Never ship a change that introduces a loss/draw against the weak-bot pool for a
  few Elo against a strong bot. Tournament scoring is `3W + D`; a draw costs two points
  relative to a win.
