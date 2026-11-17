# Wrongway Arena — Quoridor agent

A single-file, pure-Python Quoridor agent for the Wrongway Arena assignment.
The engine is a bitboard alpha-beta search with iterative deepening, a
transposition table, critical-path wall generation and a tuned evaluation.
The submission itself imports only the Python standard library.

## Current state

| File | Role |
| --- | --- |
| `submissions/24125015.py` | Official submission — v3 engine |
| `research/quoridor_agent_v3.py` | Source of the official v3 engine |
| `research/quoridor_agent_v6.py` | Next candidate (partial-results merge, `TF=1.0`), not yet gated |
| `submissions/web_bot_hard.py` | Strong external reference (wrongway.app Hard, requires Node.js) |
| `submissions/relative_hybrid_zip.py` | Strong pool opponent |

v3 was promoted on 2026-11-17 after a 600-game real-time gate at 0.75 s
(**+33.1 Elo [+5.3, +61.3]** vs the previous file), the pool gauntlet (no weak-bot
regressions) and official compliance (max 766 ms, p99 766 ms, stdlib only).
At the real budget it also beat `alpha_beta_master` (+70 Elo) and
`relative_hybrid_zip` (+127 Elo) over 40 games each. The previous submission is backed
up at `runs/20261117_003637/previous_24125015.py`; see `research/RESULTS.md` for the
full experiment log.

Fast time controls (0.1 s) are a regression screen, not a strength ranking: both pool
bots above beat v3 at 0.1 s but lose clearly at 0.75 s.

## Quick start

```bash
# Play one game (official arena, 1 s/action, 500 turns).
py -3 arena.py --player1 submissions/24125015.py --player2 submissions/wall_builder.py --render

# Full champion-challenger pipeline: fast gate, real-time gate, gauntlet,
# official compliance, and promotion only on a pass.
py -3 research/pipeline.py \
    --candidate research/quoridor_agent_v6.py \
    --champion submissions/24125015.py \
    --fast-games 400 --real-games 400 \
    --pool-games 20 --compliance-games 10 \
    --promote-on-pass

# Standalone official compliance check.
py -3 research/official_compliance.py \
    --agent submissions/24125015.py \
    --opponent submissions/web_bot_hard.py \
    --games 10 --workers 4
```

See `research/README.md` for the training / tuning loop (self-play, Texel fit,
SPSA, packaging) and `STUDENT_GUIDE.md` for the assignment rules.

## Engine summary

`research/quoridor_agent_v3.py` / `submissions/24125015.py`:

- 9×9 board represented by two 81-bit wall masks; distances by bitboard BFS.
- Negamax alpha-beta with iterative deepening and a persistent transposition table.
- Wall candidates from the shortest-path DAG (critical-path interdiction), plus
  two-wall trap detection and prophylactic defence.
- Linear evaluation over 16 features, fitted offline; all weights are baked into
  the submission.
- `TIME_HARD = 0.75 s` from `choose_action` entry. The official deadline is 1.0 s;
  the compliance checker must show `max < 0.9 s` and `p99 < 0.85 s`.
- Any internal exception falls back to a shortest-path move, so a bug cannot
  crash the arena or forfeit a turn.

## Submission

For Moodle, submit exactly one file named after your student ID, e.g.
`24125015.py`. It must define `choose_action(observation)` and must not depend on
files outside the submission. Use `research/pack_submission.py` to bake tuned
parameters and evaluation weights into one file, then run the compliance check.

## Training (offline)

The older DAgger / RL experiments are not part of the runtime submission and are
not required for the current engine. The useful tuning loop lives in `research/`:

```bash
py -3 research/gen_selfplay.py --agent research/quoridor_agent_v3.py \
    --opponent submissions/web_bot_hard.py --opp-ratio 0.5 \
    --games 3000 --workers 12 --time 0.1 --max-turns 500 --out data/sp_001.npz
py -3 research/fit_eval.py --data "data/*.npz" \
    --agent research/quoridor_agent_v3.py --blend 0.5 --out data/eval.json
py -3 research/spsa_tune.py --agent research/quoridor_agent_v3.py \
    --eval data/eval.json --iters 120 --games 160 --workers 12 \
    --time 0.1 --max-turns 500 --out data/tuned_params.json
```

Always validate a tuned candidate with `research/pipeline.py`; a better
validation loss is not a better bot.
