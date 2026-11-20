param(
    [ValidateSet("cpu", "cuda")][string]$Device = "cpu",
    [int]$Threads = 4,
    [int]$Games = 48,
    [int]$BatchGames = 16,
    [int]$Simulations = 32,
    [int]$Seed = 12001
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Records = "data/frontier_book_champion_${Games}g_s${Simulations}.jsonl.gz"
$CleanRecords = "data/frontier_book_champion_clean_s64.jsonl.gz"
$Book = "data/frontier_opening_book_champion_big.json"
$GeneratedBook = "data/frontier_opening_book_champion_generated.json"
$Agent = "submissions/trong_mcts_frontier_combined_v4_bigbook.py"

Push-Location $Repo
try {
    & python research/generate_frontier_search.py --mode selfplay `
        --games $Games --batch-games $BatchGames --max-turns 17 `
        --simulations $Simulations --noise-plies 17 --temperature-plies 17 `
        --record-all-through 16 --sample-every 1 --noise-frac 0.15 `
        --dirichlet-alpha 0.3 --device $Device --threads $Threads `
        --seed $Seed --out $Records
    if ($LASTEXITCODE) { throw "Frontier self-play failed" }

    & python research/generate_frontier_search.py --mode relabel-records `
        --search-records $Records --record-max-ply 16 --simulations 64 `
        --batch-games $BatchGames --device $Device --threads $Threads `
        --out $CleanRecords
    if ($LASTEXITCODE) { throw "Noise-free Frontier relabelling failed" }

    & python research/build_frontier_opening_book.py --data $CleanRecords `
        --max-ply 16 --min-simulations 64 --min-visit-share 0.35 `
        --min-visit-share-odd 0.20 --mirror --out $GeneratedBook
    if ($LASTEXITCODE) { throw "Opening-book build failed" }

    & python research/merge_frontier_books.py --books `
        data/frontier_opening_book_fixed_p10.json $GeneratedBook --out $Book
    if ($LASTEXITCODE) { throw "Opening-book merge failed" }

    & python research/analyze_opening_book.py --book $Book
    if ($LASTEXITCODE) { throw "Opening-book validation failed" }

    & python research/export_frontier_opening_book.py --book $Book `
        --base submissions/trong_mcts_frontier_combined_v4_fixed.py --out $Agent
    if ($LASTEXITCODE) { throw "Opening-book export failed" }

    & python -m py_compile $Agent
    if ($LASTEXITCODE) { throw "Exported agent does not compile" }
}
finally {
    Pop-Location
}
