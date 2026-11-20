# Champion value distillation for `trong_mcts`

Run from the `WrongWay` root. Existing collected states can be reused.

## 1. Label champion values

```powershell
python research\label_value_teacher.py `
  --states data\policy_states_001.jsonl.gz `
  --model ..\nn_frontier\champion.pt `
  --batch-size 32 --threads 4 `
  --out data\value_teacher_001.npz
```

## 2. Train a compact value student

```powershell
python research\train_value_student.py `
  --data data\value_teacher_001.npz `
  --hidden1 32 --hidden2 16 --epochs 40 `
  --out data\value_student_001.json
```

Validation reports MAE, RMSE, sign accuracy and Pearson correlation. Correlation
and sign accuracy are more useful than tiny MAE changes.

## 3. Export three blend ablations

```powershell
python research\export_student_value_mcts.py --student data\value_student_001.json `
  --blend 0.10 --out submissions\trong_mcts_value_b10.py

python research\export_student_value_mcts.py --student data\value_student_001.json `
  --blend 0.25 --out submissions\trong_mcts_value_b25.py

python research\export_student_value_mcts.py --student data\value_student_001.json `
  --blend 0.50 --out submissions\trong_mcts_value_b50.py
```

The student is used only at TreeNode initialization and search/rollout cutoffs
where the actual side to move is known. Terminal values, exact pawn endgames,
tactical guard and candidate generation remain unchanged.

## 4. Fast regression screen

```powershell
python research\arena_match.py --a submissions\trong_mcts_value_b25.py `
  --b submissions\trong_mcts_v1.py --games 100 --workers 4 `
  --time 0.1 --max-turns 500
```

## 5. Real-time gate

```powershell
python research\arena_match.py --a submissions\trong_mcts_value_b25.py `
  --b submissions\trong_mcts_v1.py --games 300 --workers 4 `
  --time 0.75 --max-turns 500 --sprt `
  --json data\value_b25_vs_v1_real300.json
```

Test blends independently; do not combine proposal policy and value changes
until one value blend beats v1 on its own.
