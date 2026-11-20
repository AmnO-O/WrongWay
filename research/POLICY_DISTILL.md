# Champion policy distillation for `trong_mcts`

This pipeline labels positions with `nn_frontier/champion.pt`, trains a tiny
state-action policy scorer, and embeds the scorer into a standalone,
standard-library-only MCTS agent.

The first milestone deliberately changes only action ordering/progressive
widening. The existing rollout, exact pawn endgame and tactical guard remain in
place. This makes an A/B result easy to attribute and keeps a safe fallback.

## 0. Quick smoke run

Run these commands from the `WrongWay` root. On Windows use `python`; if the
Python launcher is installed, `py -3` is equivalent.

```powershell
python research/collect_policy_states.py --games 4 --time 0.02 `
  --out data/policy_states_smoke.jsonl.gz

python research/label_policy_teacher.py `
  --states data/policy_states_smoke.jsonl.gz `
  --model ..\nn_frontier\champion.pt --limit 40 `
  --mode proposal --teacher-top-walls 12 --random-walls 12 `
  --out data/policy_teacher_smoke.npz

python research/train_policy_student.py `
  --data data/policy_teacher_smoke.npz --epochs 3 `
  --out data/policy_student_smoke.json

python research/export_student_mcts.py `
  --student data/policy_student_smoke.json `
  --allow-small --mode proposal --proposals 2 `
  --out submissions/trong_mcts_v2_smoke.py
```

## 1. Collect useful positions

If `data/policy_states_001.jsonl.gz` already exists, reuse it and continue at
step 2. Proposal distillation needs new teacher labels, not new game states.

```powershell
python research/collect_policy_states.py --games 1000 --workers 8 --time 0.05 `
  --agent submissions/trong_mcts_v1.py `
  --opponent submissions/trong_alpha_beta_v1.py `
  --sample-every 2 --out data/policy_states_001.jsonl.gz
```

Alternate opponents/seeds in additional files if desired. The collector swaps
colors every game and uses random opening actions.

## 2. Label with the champion

```powershell
python research/label_policy_teacher.py `
  --states data/policy_states_001.jsonl.gz `
  --model ..\nn_frontier\champion.pt --batch-size 32 --threads 4 `
  --mode proposal --teacher-top-walls 12 --random-walls 12 `
  --out data/policy_teacher_proposal_001.npz
```

The labeler deduplicates states, builds the champion's canonical 20 planes,
masks to the MCTS candidate set and saves teacher logits plus 36 cheap
state-action features.

## 3. Train the embedded student

```powershell
python research/train_policy_student.py `
  --data data/policy_teacher_proposal_001.npz --hidden 24 --epochs 25 `
  --temperature 1.75 --out data/policy_student_proposal_001.json
```

Watch validation `top3` and `top8`. For progressive widening, `top8` is more
important than exact top-1 agreement. A useful first target is top8 >= 0.90.

## 4. Export a standalone agent

```powershell
python research/export_student_mcts.py `
  --student data/policy_student_proposal_001.json `
  --base submissions/trong_mcts_v1.py `
  --mode proposal --proposals 2 --out submissions/trong_mcts_v3_proposal.py
```

`trong_mcts_v3_proposal.py` contains all student weights as Python constants and
does not import NumPy, Torch, or any external model. The student scores legal
walls that the heuristic did not select and inserts at most two novel walls at
the root. Existing candidate order, heuristic scores, MCTS priors, rollout
evaluation and tactical guards keep their proven numeric scale.

## 5. A/B gate

Start small:

```powershell
python research/arena_match.py --a submissions/trong_mcts_v3_proposal.py `
  --b submissions/trong_mcts_v1.py --games 100 --workers 4 --time 0.1
```

Then run the real-time gate before treating v2 as an improvement:

```powershell
python research/arena_match.py --a submissions/trong_mcts_v3_proposal.py `
  --b submissions/trong_mcts_v1.py --games 300 --workers 4 --time 0.75
```

Finally use `research/pipeline.py` and the official compliance checker. Do not
replace a champion based only on validation accuracy or a small fast match.

## Notes

- Teacher labeling and training are offline and may use PyTorch/NumPy.
- The exported agent remains standard-library-only.
- Full 20-plane encoding is intentionally offline; runtime uses 36 compact
  features already supported by the MCTS bitboard primitives.
- This milestone distills policy over the current candidate generator. A later
  experiment can add a cheap all-wall prefilter so the student can introduce
  walls that the original heuristic never proposed.
