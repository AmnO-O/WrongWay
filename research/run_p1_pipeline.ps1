param(
    [ValidateSet("cpu", "cuda")][string]$Device = "cpu",
    [int]$Threads = 4,
    [int]$SearchSimulations = 64,
    [int]$BookSimulations = 256
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Push-Location $Repo
try {
    & python research/collect_played_states.py --games "played_games/*.json" --side 1 --min-ply 7 --max-ply 40 --sample-every 1 --out data/played_p1_states.jsonl.gz
    if ($LASTEXITCODE) { throw "collect_played_states failed" }

    & python research/build_played_response_book.py --games "played_games/*.json" --base-book data/frontier_opening_book_fixed_p10.json --simulations $BookSimulations --threads $Threads --device $Device --out data/played_p1_response_book_256.json
    if ($LASTEXITCODE) { throw "build_played_response_book failed" }

    & python research/merge_frontier_books.py --books data/frontier_opening_book_fixed_p10.json data/played_p1_response_book_256.json --out data/frontier_opening_book_p1_v5.json
    if ($LASTEXITCODE) { throw "merge_frontier_books failed" }

    & python research/label_policy_teacher.py --states data/played_p1_states.jsonl.gz --model ../nn_frontier/champion.pt --batch-size 32 --threads $Threads --device $Device --mode proposal --teacher-top-walls 16 --random-walls 16 --out data/policy_teacher_played_p1.npz
    if ($LASTEXITCODE) { throw "label_policy_teacher failed" }

    & python research/generate_frontier_search.py --mode relabel --states data/played_p1_states.jsonl.gz --model ../nn_frontier/champion.pt --simulations $SearchSimulations --threads $Threads --device $Device --out data/frontier_played_p1_all.jsonl.gz
    if ($LASTEXITCODE) { throw "generate_frontier_search failed" }

    & python research/train_policy_student.py --data data/policy_teacher_proposal_fixed.npz data/policy_teacher_played_p1.npz --last-source-repeat 20 --hidden 24 --epochs 25 --temperature 1.75 --device $Device --out data/policy_student_p1_v5.json
    if ($LASTEXITCODE) { throw "train_policy_student failed" }

    & python research/train_frontier_search_student.py --data "data/frontier_search_fixed_s*.jsonl.gz" "data/frontier_selfplay_fixed_s*.jsonl.gz" data/frontier_played_p1_all.jsonl.gz --augment-color --hidden 32 --epochs 40 --min-q-visits 2 --q-weight 0.5 --prior-target-blend 0.15 --device $Device --out data/frontier_search_student_p1_v5.json
    if ($LASTEXITCODE) { throw "train_frontier_search_student failed" }

    & python research/export_frontier_search_student.py --student data/frontier_search_student_fixed.json --p1-student data/frontier_search_student_p1_v5.json --base submissions/trong_mcts_v1.py --policy-blend 0.25 --q-blend 0.0 --p1-policy-blend 0.45 --p1-q-blend 0.08 --out submissions/trong_mcts_frontier_search_p1_v5.py
    if ($LASTEXITCODE) { throw "export_frontier_search_student failed" }

    & python research/export_student_mcts.py --student data/policy_student_proposal_fixed.json --p1-student data/policy_student_p1_v5.json --base submissions/trong_mcts_frontier_search_p1_v5.py --mode proposal --proposals 2 --out submissions/trong_mcts_frontier_search_proposal_p1_v5.py
    if ($LASTEXITCODE) { throw "export_student_mcts failed" }

    & python research/export_frontier_opening_book.py --book data/frontier_opening_book_p1_v5.json --base submissions/trong_mcts_frontier_search_proposal_p1_v5.py --out submissions/trong_mcts_frontier_combined_v5_p1.py
    if ($LASTEXITCODE) { throw "export_frontier_opening_book failed" }

    & python research/check_played_response_book.py
    if ($LASTEXITCODE) { throw "response-book verification failed" }

    & python -m pytest -q
    if ($LASTEXITCODE) { throw "pytest failed" }
}
finally {
    Pop-Location
}
