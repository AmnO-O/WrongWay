#!/bin/bash
# One-command improvement loop. Every stage is gated: a candidate only replaces the current
# bot if SPRT says it is better; otherwise the previous best file is kept.
#
#   ./overnight.sh quoridor_agent_v2.py            # starts from your current best file
#   WORKERS=12 GAMES_DATA=3000 SPSA_ITERS=120 ./overnight.sh my_best.py
#
# Needs: environment.py importable (same folder, parent, or QUORIDOR_ENV_DIR), numpy.
set -e
PY=${PY:-python}
BASE=${1:?usage: overnight.sh <agent.py>}
WORKERS=${WORKERS:-12}
T=${TIME:-0.1}                      # per-move time for training matches
GAMES_DATA=${GAMES_DATA:-3000}
SPSA_ITERS=${SPSA_ITERS:-120}
SPSA_GAMES=${SPSA_GAMES:-160}
GATE_GAMES=${GATE_GAMES:-600}
BLEND=${BLEND:-0.5}
FINAL_GAMES=${FINAL_GAMES:-100}
OUT=${OUT:-run_$(date +%Y%m%d_%H%M)}
mkdir -p "$OUT/data"
cp "$BASE" "$OUT/best.py"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/log.txt"; }

gate() {  # gate <candidate.py> <current.py>  -> returns 0 if candidate is accepted
  $PY arena_match.py --a "$1" --b "$2" --games "$GATE_GAMES" --workers "$WORKERS" --time "$T" \
         --sprt --elo0 0 --elo1 10 | tee -a "$OUT/log.txt" | grep "H1 accepted" > /dev/null
}

log "== stage A: self-play data with the current best ($GAMES_DATA games)"
$PY gen_selfplay.py --agent "$OUT/best.py" --games "$GAMES_DATA" --workers "$WORKERS" --time "$T" \
       --out "$OUT/data/sp.npz" | tail -2 | tee -a "$OUT/log.txt"

log "== stage B: refit evaluation (prior = current weights, blend=$BLEND)"
$PY fit_eval.py --data "$OUT/data/*.npz" --agent "$OUT/best.py" --blend "$BLEND" \
       --out "$OUT/eval_weights.json" | tail -25 | tee -a "$OUT/log.txt"
$PY pack_submission.py --agent "$OUT/best.py" --eval "$OUT/eval_weights.json" --out "$OUT/cand_eval.py" > /dev/null
if gate "$OUT/cand_eval.py" "$OUT/best.py"; then
  log "refit evaluation ACCEPTED"; cp "$OUT/cand_eval.py" "$OUT/best.py"
else
  log "refit evaluation rejected - keeping previous weights"
fi

log "== stage C: SPSA on search/root parameters ($SPSA_ITERS iterations)"
$PY spsa_tune.py --agent "$OUT/best.py" --iters "$SPSA_ITERS" --games "$SPSA_GAMES" --workers "$WORKERS" \
       --time "$T" --eval-every 40 --eval-games 200 --state "$OUT/spsa_state.json" \
       --out "$OUT/tuned_params.json" | tee -a "$OUT/log.txt"
$PY pack_submission.py --agent "$OUT/best.py" --params "$OUT/tuned_params.json" --out "$OUT/cand_params.py" > /dev/null
if gate "$OUT/cand_params.py" "$OUT/best.py"; then
  log "tuned parameters ACCEPTED"; cp "$OUT/cand_params.py" "$OUT/best.py"
else
  log "tuned parameters rejected - keeping previous parameters"
fi

log "== final check at the real time budget vs the starting bot ($FINAL_GAMES games, no early stop)"
$PY arena_match.py --a "$OUT/best.py" --b "$BASE" --games "$FINAL_GAMES" --workers "$((WORKERS/2 > 0 ? WORKERS/2 : 1))" \
       | tee -a "$OUT/log.txt"
log "done. Candidate to submit: $OUT/best.py   (copy it to MSSV.py)"
