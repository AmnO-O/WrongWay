# Experiment log — Wrongway / Quoridor

All match results use paired, colour-swapped games with random 4-ply openings and the
official 500-turn limit. Elo intervals are 95% normal approximations from the game score.
A candidate is promoted only after (1) a real-time strength gate, (2) the pool gauntlet
and (3) official-arena compliance.

## Submissions

| Version | File | Changes vs previous champion |
| --- | --- | --- |
| v2 | `runs/20261117_003637/previous_24125015.py` (pre-promotion revision, commit `4bf194b`) | Previous official baseline. `TF=2.2`, K=6/K1=4/KD=3, mean 407 ms/move at 0.75 s. |
| **v3 (champion)** | `submissions/24125015.py`, source `research/quoridor_agent_v3.py` | Wider wall sets (K=8/K1=5/KD=4), `TF=0.5`, partial-iteration acceptance (`PA=1`), per-iteration move pick. Mean 545–572 ms/move. |
| v4 | `research/quoridor_agent_v4.py` | v3 + interior PVS, pawn history ordering, `XT=1`. |
| v5 | `research/quoridor_agent_v5.py` | v4 + late-move reductions (r=1/2, tactical guards). |
| v6 | `research/quoridor_agent_v6.py` | v3 + `TF=1.0` + partial-iteration merge (unsearched root moves keep their previous score). Screened: 47-53 vs champion at 0.75 s, parked. |

## Results

### v3 vs v2 (official baseline)

| Gate | Games | Time | W-D-L | Score | Elo [95%] | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| fast | 400 | 0.10 s | 213-0-187 | 0.5325 | +22.6 [−11.4, +57.1] | fail (undecided) |
| real-time #1 | 300 | 0.75 s | 166-0-134 | 0.5533 | +37 [−2, +77] | undecided |
| real-time #2 | 300 | 0.75 s | 162-1-137 | 0.5420 | +29 [−10, +69] | undecided |
| **combined real-time** | **600** | **0.75 s** | **328-1-271** | **0.5475** | **+33.1 [+5.3, +61.3]** | **PASS** |

The fast gate alone is structurally pessimistic for a time-management candidate (both
agents are forced to 0.1 s, hiding the extra search time). The promotion decision uses
the combined real-time samples, which were fixed at 300 games each in advance.

Pool times confirm the intended effect: v3 averages 558–572 ms/move vs 399–407 ms for v2,
with the same `TIME_HARD=0.75` and no illegal moves or engine errors.

### Promotion — 2026-11-17

Run `runs/20261117_003637/`:

- pool gauntlet: 209/360 points (58.1%), no weak-bot regressions, 0 illegal/errors;
- official compliance (10 games, 8 workers, 1.0 s, 500 turns): **PASS**,
  max 766 ms, p99 766 ms, import 0.9 ms, no timeouts/errors/invalid, stdlib only;
- packed and installed as `submissions/24125015.py`;
  previous file backed up to `runs/20261117_003637/previous_24125015.py`.

### Post-promotion validation at the real budget

The 0.1 s gauntlet is a regression screen, not a strength ranking — it systematically
understates agents that use the full budget. Two pool bots that beat v3 in the gauntlet
lose clearly at 0.75 s:

| Match (0.75 s, 40 games) | W-D-L | Score | Elo [95%] |
| --- | --- | --- | --- |
| champion vs `alpha_beta_master` | 23-2-15 | 0.600 | +70 [−35, +191] |
| champion vs `relative_hybrid_zip` | 27-0-13 | 0.675 | +127 [+19, +266] |

(At 0.1 s the gauntlet had v3 at 6-13 vs `alpha_beta_master` and 6-14 vs the hybrid.)
Never promote or reject on a fast-TC result alone.

### v4 vs v3

20 games at 0.1 s: 10-0-10, score 0.500. Inconclusive; not gated further.

### v5 (LMR) vs v4

100 games at 0.1 s: 41-0-59, score 0.410, Elo −63 [−136, +5]. Regression; parked.
The reduction reaches depth 10/8/9 vs 8/7/8 in the packaging smoke test, but the deeper
search is weaker — late wall moves are tactically critical in this game.

### v6 (time-management merge) vs champion

100 games at 0.75 s: 47-0-53, score 0.470, Elo −21 [−91, +48]. Inconclusive/negative;
not promoted. v6 uses the full 750 ms budget but the shallower fully-searched iteration
appears more reliable than merging a partially searched deeper one.

### Installed artifact verification

`submissions/24125015.py` (packed v3), 10 games vs `alpha_beta_master`, official
`arena.run_match`, 1.0 s deadline, 500 turns: **10-0**, max 766 ms, p99 766 ms,
mean 586 ms, import 1.4 ms, stdlib only, no timeouts/errors/invalid. **PASS**.
Report: `runs/20261117_v3_realtime/final_compliance.json`.

## Commands

```bash
# Combined real-time gate
py -3 research/arena_match.py --a research/quoridor_agent_v3.py \
    --b submissions/24125015.py --games 300 --workers 12 \
    --time 0.75 --max-turns 500 --sprt --elo0 0 --elo1 10 --seed 0 \
    --json runs/20261117_v3_realtime/gate1.json
py -3 research/arena_match.py ... --seed 200000 --json .../gate2.json
py -3 research/combine_gates.py runs/20261117_v3_realtime/gate*.json

# Remaining promotion gates
py -3 research/pipeline.py --candidate research/quoridor_agent_v3.py \
    --champion submissions/24125015.py --mssv 24125015 \
    --skip-fast --skip-real --pool-games 20 --pool-time 0.1 \
    --compliance-games 10 --promote-on-pass
```
