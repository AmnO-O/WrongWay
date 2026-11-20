# P1 improvement pipeline

The production candidate is `submissions/trong_mcts_frontier_combined_v5_p1.py`.
It keeps the v4 search core and adds five P1 corrections:

1. Frontier response-book entries for the first state outside the old book.
2. Dual students: the proven fixed models for P0 and P1-specialist policy and
   visit/Q models for P1.
3. Exact 180-degree colour augmentation for the search dataset.
4. P1 wall urgency plus a bounded structural-wall proposal quota.
5. Longer anti-loop history and P1 stagnation penalties.

## One-command rebuild

From the repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File research/run_p1_pipeline.ps1 -Device cpu -Threads 4
```

CUDA is optional. If PyTorch sees an NVIDIA GPU, use:

```powershell
powershell -ExecutionPolicy Bypass -File research/run_p1_pipeline.ps1 -Device cuda -Threads 4
```

GPU mainly accelerates Frontier inference and training. Arena play remains a
standard-library-only embedded agent and needs no GPU or PyTorch.

The slowest stage is Frontier relabelling. `-SearchSimulations 64` is the
quality/runtime default; `32` is useful only for a smoke run. Do not lower the
response-book search below `-BookSimulations 256` for the production export.

## Verification and benchmarks

Verify the four repeated P1 failure states:

```powershell
python research/check_played_response_book.py
```

Run unit tests:

```powershell
python -m pytest -q
```

Run a paired-colour benchmark at the real time control:

```powershell
python research/arena_match.py `
  --a submissions/trong_mcts_frontier_combined_v5_p1.py `
  --b submissions/trong_mcts_frontier_combined_v4_fixed.py `
  --games 40 --workers 8 --time 0.75 --open-plies 4 `
  --json data/v5p1_vs_v4_real40.json
```

Always read the `A by colour` line. Aggregate W/L can conceal another P1
regression. Use at least 100 games before treating a small Elo difference as a
release decision.
