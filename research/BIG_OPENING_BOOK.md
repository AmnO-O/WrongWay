# Champion self-play opening book

The production command is:

```powershell
powershell -ExecutionPolicy Bypass -File research/run_big_opening_book.ps1
```

It runs batched Frontier PUCT self-play from `nn_frontier/champion.pt`, mirrors
every state horizontally, then relabels each unique root with a noise-free
64-simulation search. It aggregates visits for duplicate roots, validates all
book actions, preserves the 121 previously tested v4 entries, and replaces the
embedded book in `v4_fixed` with the merged result.

P0 uses a 0.35 minimum visit share. P1 uses 0.20 because Champion's P1 visits
are substantially more diffuse; using the same threshold makes the book nearly
blind for the second player.

The current production build contains 797 legal entries through ply 16. In the
initial screen it scored 15-15 at 0.1 s and 13-11 at 0.75 s against `v4_fixed`.

Output agent:

```text
submissions/trong_mcts_frontier_combined_v4_bigbook.py
```

Output book and raw records:

```text
data/frontier_opening_book_champion_big.json
data/frontier_book_champion_48g_s32.jsonl.gz
```

CUDA can be selected with `-Device cuda`. The embedded submission remains
standard-library-only and does not need PyTorch or a GPU at match time.

Benchmark with paired colours:

```powershell
python research/arena_match.py `
  --a submissions/trong_mcts_frontier_combined_v4_bigbook.py `
  --b submissions/trong_mcts_frontier_combined_v4_fixed.py `
  --games 100 --workers 8 --time 0.75 --open-plies 0 `
  --json data/v4_bigbook_vs_v4_fixed_real100.json
```

Use `--open-plies 0` when measuring exact-book benefit. A random opening skips
many exact keys and mostly measures the identical post-book MCTS core.
