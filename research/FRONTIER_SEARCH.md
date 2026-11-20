# Frontier MCTS visit/Q distillation and opening book

## A. Generate search-improved records

Small CPU smoke test:

```powershell
python research\generate_frontier_search.py --mode relabel `
  --states data\policy_states_001.jsonl.gz --limit 10 `
  --model ..\nn_frontier\champion.pt --simulations 16 `
  --out data\frontier_search_smoke.jsonl.gz
```

Production relabeling (start with 2,000 hard/current-agent states):

```powershell
python research\generate_frontier_search.py --mode relabel `
  --states data\policy_states_001.jsonl.gz --limit 2000 `
  --model ..\nn_frontier\champion.pt --simulations 64 `
  --out data\frontier_search_relabel_001.jsonl.gz
```

Frontier self-play for expert trajectories and opening-book positions:

```powershell
python research\generate_frontier_search.py --mode selfplay `
  --games 100 --simulations 64 --sample-every 2 --max-turns 160 `
  --model ..\nn_frontier\champion.pt `
  --out data\frontier_selfplay_001.jsonl.gz
```

By default every ply through ply 16 is recorded, then later samples are
staggered by game across both ply parities. This is required for an exact-state
book to cover the agent when moving second. Use `--record-all-through -1` only
for non-book datasets.

CPU search is expensive. Use `--simulations 16` to validate first. CUDA can be
selected with `--device cuda`; the current Python teacher is synchronous, so a
GPU helps but does not yet exploit cross-root batching.

## B. Train and export a visit/Q student

Before training, optionally re-search the hardest low-confidence 32-simulation
states with a larger budget. The trainer deduplicates exact states and keeps the
record with the highest simulation count:

```powershell
python research\generate_frontier_search.py --mode refine `
  --search-records data\frontier_search_relabel_001.jsonl.gz `
  --limit 500 --simulations 64 --hard-max-share 0.55 `
  --hard-max-q-margin 0.10 --model ..\nn_frontier\champion.pt `
  --out data\frontier_search_refined_64.jsonl.gz
```

For CPU parallelism, run non-overlapping shards with `--offset 0`, `125`,
`250`, ... and the same `--limit 125`; pass the resulting glob to the trainer.
Exact-state deduplication keeps the highest-simulation record automatically.
The same `--offset`/`--limit` sharding also applies to `--mode relabel`.

```powershell
python research\train_frontier_search_student.py `
  --data data\frontier_search_relabel_001.jsonl.gz `
         data\frontier_search_refined_64.jsonl.gz `
         data\frontier_selfplay_001.jsonl.gz `
  --hidden 32 --epochs 40 --min-q-visits 2 `
  --out data\frontier_search_student_v2.json

python research\export_frontier_search_student.py `
  --student data\frontier_search_student_v2.json `
  --policy-blend 0.25 --q-blend 0.05 `
  --out submissions\trong_mcts_frontier_search_v2.py
```

The policy head learns normalized root visits; the Q head learns root action Q.
Both are applied only at the root. Test against v1 before combining with value
distillation or the opening book.

## C. Build and embed an opening book

Use self-play records so book states follow expert trajectories:

```powershell
python research\build_frontier_opening_book.py `
  --data data\frontier_selfplay_001.jsonl.gz `
  --max-ply 14 --min-simulations 64 --min-visit-share 0.35 --mirror `
  --out data\frontier_opening_book_v2.json

python research\export_frontier_opening_book.py `
  --book data\frontier_opening_book.json `
  --base submissions\trong_mcts_v1.py `
  --out submissions\trong_mcts_frontier_book.py
```

The book is zlib/Base85-compressed inside the single submission file. Runtime
lookup happens only after immediate-win checking and validates the action
against official root legality.
