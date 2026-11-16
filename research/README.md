# Wrongway / Quoridor bot — train & play kit

```
quoridor_agent.py   THE SUBMISSION (single file, pure Python, only `time` imported). Copy to MSSV.py.
arena_match.py      match harness: paired games, colour swap, random openings, SPRT, move-time stats
gen_selfplay.py     Stage 2a: self-play positions + results  -> data/*.npz
fit_eval.py         Stage 2b: Texel/logistic fit of the 16 evaluation weights -> eval_weights.json
spsa_tune.py        Stage 3 : SPSA over the search/root parameters            -> tuned_params.json
pack_submission.py  bakes params + weights into the agent file, smoke-tests it
```
Put all files in one folder next to `environment.py` (or its parent), or set `QUORIDOR_ENV_DIR`.
Only `gen_selfplay.py` / `fit_eval.py` need numpy; the agent itself never does.

## Play (what the arena runs)
`choose_action(observation)` exactly like TEMPLATE.py. Time: `TIME_HARD = 0.75` s from entry (hard abort;
measured max 751 ms in full-time games). Any internal exception falls back to a shortest-path step.

## Train — run in this order, gate every step
```bash
# 0. sanity on the REAL environment (must print illegal 0 / errors 0)
python arena_match.py --a quoridor_agent.py --b submissions/relative_hybrid_master.py --games 20 --time 0.1

# 1. is the new engine better than your current best?  (equal time, early stop with SPRT)
python arena_match.py --a quoridor_agent.py --b submissions/relative_hybrid_master.py \
       --games 400 --workers 12 --time 0.1 --sprt

# 2a. self-play data (~5-7k games/hour on 12 cores at 0.1 s/move; start with 3000+ games)
python gen_selfplay.py --games 3000 --workers 12 --time 0.1 --out data/sp_001.npz
# 2b. fit the evaluation (prints validation loss of prior vs fitted weights)
python fit_eval.py --data "data/*.npz" --out eval_weights.json
#     accept ONLY if it wins:
python arena_match.py --a quoridor_agent.py --a-eval eval_weights.json --b quoridor_agent.py \
       --games 600 --workers 12 --time 0.1 --sprt

# 3. SPSA on search parameters (~35 iterations/hour at 160 games each; let it run 3-5 h)
python spsa_tune.py --eval eval_weights.json --iters 150 --games 160 --workers 12 --time 0.1
python arena_match.py --a quoridor_agent.py --a-eval eval_weights.json --a-params tuned_params.json \
       --b quoridor_agent.py --b-eval eval_weights.json --games 600 --workers 12 --time 0.1 --sprt   # vs untuned

# 4. final check at the REAL time budget, against the pool (old bots + your friend's bot if you have it)
python arena_match.py --a quoridor_agent.py --a-eval eval_weights.json --a-params tuned_params.json \
       --b submissions/web_bot_hard.py --games 100 --workers 6

# 5. ship
python pack_submission.py --params tuned_params.json --eval eval_weights.json --out MSSV.py
```
Iterate: regenerate data with the newer engine (`gen_selfplay.py --agent MSSV.py`), refit, retune.

## Rules of thumb
* A better validation loss is not a better bot. Only SPRT wins count.
* Use workers <= physical cores; contention makes timed matches noisy. `--nodes N` gives deterministic matches.
* 200 games resolve only about +-50 Elo. Use SPRT with hundreds of games to decide small changes.
* Never tune against one opponent only; keep the pool of old bots in step 4.
* `TIME_HARD`: raise toward 0.85 only after measuring max move time on the grading machine.

## Verified here vs NOT verified
Verified (my sandbox, stand-in environment re-implemented from your scripts' API): primitives identical to your
engine's (pawn moves, critical walls, wall scoring, trap pairs, eval); 0 illegal moves / 0 errors; every script runs
end-to-end. Equal-time (0.1 s) match, new vs relative_hybrid_master: 38 W / 1 D / 21 L (score 0.64, ~+100 Elo,
95% CI +14..+203). NOT verified: anything on your real environment, at the full 1 s budget, or the fitted/tuned
weights (the pipeline was only smoke-tested on 60 games of data).

---
## Update: v3 (built from your strongest bot) + one-command loop
`quoridor_agent_v3.py` = your bot (your fitted EVAL_W kept) with three changes:
* wider wall candidates per node (K/K1/KD 6/4/3 -> 8/5/4)  <- the change that mattered in my tests
* a partly searched iteration is accepted once every forward pawn move was searched, and the next
  iteration starts when TF x (last iteration time) still fits (PA=1, TF=0.5)
* optional leaf threat extension (XT) - tested neutral/negative, so OFF (XT=0)

Quick check on your machine (real environment, real rules):
```bash
python arena_match.py --a quoridor_agent_v3.py --b <your current best>.py --games 400 --workers 12 --time 0.1 --sprt
```
Overnight loop (data -> refit eval -> SPSA -> gated at every step -> final check):
```bash
WORKERS=12 GAMES_DATA=3000 SPSA_ITERS=120 ./overnight.sh quoridor_agent_v3.py     # best file: run_*/best.py
```
Your bot's PARAMS were still the defaults, so SPSA has not been used on it yet.
`pack_submission.py` now MERGES tuned params into the existing PARAMS block (the first version replaced
the block and would have crashed the engine on keys it did not know - found by the smoke test, fixed).
