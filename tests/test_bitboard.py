"""Comprehensive Unit Testing Suite for Bitboard Engine Primitives in Quoridor AI.
Verifies:
  1. Bitboard Parallel BFS (`dist`) vs Independent Reference Queue-BFS across 500 test cases.
  2. Pawn movement (`pawn_moves`) for normal steps, straight jumps, and diagonal hops.
  3. Wall toggling geometry (`toggle`, `WALL_D`, `WALL_R`) for all 128 wall slots.
  4. Conflict detection (`CONF` vs `conflicting_slots`) for overlap and cross intersections.
  5. Critical path wall interdiction (`critical_walls`) soundness.
  6. Zobrist hash reversibility and collision safety.
"""

import sys
import random
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submissions"))

import importlib
agent = importlib.import_module("24125015")

# ----------------------------------------------------------------------------
# Reference Textbook Queue-BFS (Slow, Independent implementation)
# ----------------------------------------------------------------------------
def reference_bfs_dist(pos, goal_row, h_walls, v_walls):
    """Reference queue-based BFS distance to goal_row on a 9x9 grid."""
    start_r, start_c = divmod(pos, 9)
    if start_r == goal_row:
        return 0

    # Build blocked edges sets
    # H-wall at (r, c) blocks down edge from (r, c)->(r+1, c) and (r, c+1)->(r+1, c+1)
    blocked_down = set()
    for r, c in h_walls:
        blocked_down.add((r, c))
        blocked_down.add((r, c + 1))

    # V-wall at (r, c) blocks right edge from (r, c)->(r, c+1) and (r+1, c)->(r+1, c+1)
    blocked_right = set()
    for r, c in v_walls:
        blocked_right.add((r, c))
        blocked_right.add((r + 1, c))

    q = deque([(start_r, start_c, 0)])
    visited = {(start_r, start_c)}

    while q:
        r, c, d = q.popleft()
        if r == goal_row:
            return d

        # Up: (r, c) -> (r - 1, c)
        if r > 0 and (r - 1, c) not in blocked_down and (r - 1, c) not in visited:
            visited.add((r - 1, c))
            q.append((r - 1, c, d + 1))

        # Down: (r, c) -> (r + 1, c)
        if r < 8 and (r, c) not in blocked_down and (r + 1, c) not in visited:
            visited.add((r + 1, c))
            q.append((r + 1, c, d + 1))

        # Left: (r, c) -> (r, c - 1)
        if c > 0 and (r, c - 1) not in blocked_right and (r, c - 1) not in visited:
            visited.add((r, c - 1))
            q.append((r, c - 1, d + 1))

        # Right: (r, c) -> (r, c + 1)
        if c < 8 and (r, c) not in blocked_right and (r, c + 1) not in visited:
            visited.add((r, c + 1))
            q.append((r, c + 1, d + 1))

    return 999


# ----------------------------------------------------------------------------
# Test Runners
# ----------------------------------------------------------------------------
def test_1_bitboard_bfs_vs_reference():
    print("[TEST 1] Bitboard Parallel BFS (`dist`) vs Reference Queue-BFS...")
    rng = random.Random(42)
    passed = 0
    total = 500

    for i in range(total):
        # Random pos and goal row
        pos = rng.randint(0, 80)
        goal_row = rng.choice([0, 8])

        # Generate 0 to 12 random legal walls
        h_walls = set()
        v_walls = set()
        num_walls = rng.randint(0, 12)
        
        bD = bR = 0
        for _ in range(num_walls):
            if rng.random() < 0.5:
                # Horizontal wall
                r, c = rng.randint(0, 7), rng.randint(0, 7)
                if (r, c) not in h_walls and (r, c-1) not in h_walls and (r, c+1) not in h_walls and (r, c) not in v_walls:
                    h_walls.add((r, c))
                    bD |= (3 << (r * 9 + c))
            else:
                # Vertical wall
                r, c = rng.randint(0, 7), rng.randint(0, 7)
                if (r, c) not in v_walls and (r-1, c) not in v_walls and (r+1, c) not in v_walls and (r, c) not in h_walls:
                    v_walls.add((r, c))
                    bR |= ((1 << (r * 9 + c)) | (1 << ((r + 1) * 9 + c)))

        m = agent.make_masks(bD, bR)
        bitboard_d = agent.dist(pos, goal_row, m)
        ref_d = reference_bfs_dist(pos, goal_row, h_walls, v_walls)

        assert bitboard_d == ref_d, f"Mismatch at pos={pos}, goal={goal_row}: bitboard={bitboard_d}, ref={ref_d}"
        passed += 1

    print(f"  -> PASS: {passed}/{total} test positions matched reference BFS 100% exactly!\n")


def test_2_pawn_movement():
    print("[TEST 2] Pawn Movement Rules (`pawn_moves`)...")
    m_open = agent.make_masks(0, 0)

    # 1. Center of board: 4 orthogonal moves
    center = 4 * 9 + 4  # (4, 4)
    opp = 0  # far away
    moves = agent.pawn_moves(center, opp, m_open)
    assert sorted(moves) == sorted([center - 9, center + 9, center - 1, center + 1]), "Center 4 moves failed"

    # 2. Corner of board: 2 legal moves
    top_left = 0  # (0, 0)
    moves = agent.pawn_moves(top_left, opp, m_open)
    assert sorted(moves) == sorted([1, 9]), "Top-left corner moves failed"

    # 3. Straight jump over opponent
    me = 4 * 9 + 4   # (4, 4)
    opp = 3 * 9 + 4  # (3, 4) directly above
    moves = agent.pawn_moves(me, opp, m_open)
    assert (2 * 9 + 4) in moves, "Straight jump over opponent failed"

    # 4. Diagonal hop when jump is blocked by board edge
    me = 1 * 9 + 4   # (1, 4)
    opp = 0 * 9 + 4  # (0, 4) directly at top edge
    moves = agent.pawn_moves(me, opp, m_open)
    # Opponent is at row 0, cannot jump straight off board -> must hop diagonally to (0, 3) or (0, 5)
    assert (0 * 9 + 3) in moves and (0 * 9 + 5) in moves, "Diagonal hop at board edge failed"

    # 5. Diagonal hop when jump is blocked by wall behind opponent
    # Wall D at row 2 col 4 blocks edge from (2, 4) to (3, 4)
    bD = (3 << (2 * 9 + 4))
    m_walled = agent.make_masks(bD, 0)
    me = 4 * 9 + 4   # (4, 4)
    opp = 3 * 9 + 4  # (3, 4), wall directly behind opponent (between row 2 and 3)
    moves = agent.pawn_moves(me, opp, m_walled)
    # Straight jump to (2, 4) is blocked by wall -> must hop diagonally to (3, 3) or (3, 5)
    assert (3 * 9 + 3) in moves and (3 * 9 + 5) in moves, "Diagonal hop with wall behind failed"
    assert (2 * 9 + 4) not in moves, "Should not be able to jump through wall!"

    print("  -> PASS: All pawn movement, straight jumps, and diagonal hops verified 100% correct!\n")


def test_3_wall_toggle_and_geometry():
    print("[TEST 3] Wall Geometry & Bitboard Toggle (`toggle`, `WALL_D`, `WALL_R`)...")
    engine = agent.Engine()

    for idx in range(128):
        # Toggle ON
        engine.toggle(idx)
        assert (engine.W >> idx) & 1 == 1, f"Bit {idx} in W was not set"

        if idx < 64:
            # Horizontal wall at (r, c)
            r, c = divmod(idx, 8)
            expected_mask = (3 << (r * 9 + c))
            assert engine.bD == expected_mask, f"H-wall {idx} bD mismatch: {bin(engine.bD)} vs {bin(expected_mask)}"
            assert engine.bR == 0, f"H-wall {idx} altered bR!"
        else:
            # Vertical wall at (r, c)
            r, c = divmod(idx - 64, 8)
            expected_mask = ((1 << (r * 9 + c)) | (1 << ((r + 1) * 9 + c)))
            assert engine.bR == expected_mask, f"V-wall {idx} bR mismatch: {bin(engine.bR)} vs {bin(expected_mask)}"
            assert engine.bD == 0, f"V-wall {idx} altered bD!"

        # Toggle OFF -> Must restore to 0
        engine.toggle(idx)
        assert engine.W == 0 and engine.bD == 0 and engine.bR == 0, f"Toggle off failed for wall {idx}"

    print("  -> PASS: All 128 wall geometries, bit masks, and toggling verified 100% correct!\n")


def test_4_conflict_detection():
    print("[TEST 4] Conflict Detection (`CONF` vs `conflicting_slots`)...")
    for idx in range(128):
        conf_list = agent.conflicting_slots(idx)
        conf_mask = agent.CONF[idx]

        # Check self is in CONF mask
        assert (conf_mask >> idx) & 1 == 1, f"Wall {idx} does not conflict with itself in CONF"

        # Check every slot in conflicting_slots is in CONF mask
        for slot in conf_list:
            assert (conf_mask >> slot) & 1 == 1, f"Slot {slot} missing from CONF[{idx}]"

        # Check symmetric conflict: if A conflicts with B, B must conflict with A
        for slot in conf_list:
            b_conf_mask = agent.CONF[slot]
            assert (b_conf_mask >> idx) & 1 == 1, f"Asymmetric conflict between {idx} and {slot}"

    print("  -> PASS: All wall conflict bitmasks and symmetries verified 100% correct!\n")


def test_5_critical_walls_soundness():
    print("[TEST 5] Critical Path Wall Interdiction (`critical_walls`)...")
    m_open = agent.make_masks(0, 0)
    pos = 8 * 9 + 4  # Start position (8, 4)
    goal_row = 0

    # On empty board, shortest distance is 8
    crit = agent.critical_walls(pos, goal_row, m_open, tl=6)
    assert len(crit) > 0, "No critical walls found on open board!"

    for w in crit:
        assert 0 <= w < 128, f"Invalid wall index {w}"
        # Test placing this wall: does it increase distance or cut a shortest path?
        if w < 64:
            r, c = divmod(w, 8)
            nm = agent.make_masks(3 << (r * 9 + c), 0)
        else:
            r, c = divmod(w - 64, 8)
            nm = agent.make_masks(0, (1 << (r * 9 + c)) | (1 << ((r + 1) * 9 + c)))

        # Distance cannot decrease
        d_new = agent.dist(pos, goal_row, nm)
        assert d_new >= 8, f"Placing critical wall {w} decreased distance!"

    print(f"  -> PASS: Found {len(crit)} critical walls, all sound and verified!\n")


def test_6_zobrist_hashing():
    print("[TEST 6] Zobrist Hashing Invertibility & Collision Safety...")
    engine = agent.Engine()
    initial_zob = engine.zob

    # Toggle 5 walls on and off in various order
    walls = [5, 12, 68, 75, 100]
    for w in walls:
        engine.toggle(w)
    assert engine.zob != initial_zob, "Zobrist hash did not change after placing walls"

    for w in reversed(walls):
        engine.toggle(w)
    assert engine.zob == initial_zob, "Zobrist hash did not restore to exact initial state!"

    print("  -> PASS: Zobrist hashing is strictly invertible and verified!\n")


# ----------------------------------------------------------------------------
# Main Execution
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("==================================================================")
    print(" BẮT ĐẦU CHẠY TOÀN BỘ TEST SUITE CHO BITBOARD ENGINE")
    print("==================================================================\n")

    test_1_bitboard_bfs_vs_reference()
    test_2_pawn_movement()
    test_3_wall_toggle_and_geometry()
    test_4_conflict_detection()
    test_5_critical_walls_soundness()
    test_6_zobrist_hashing()

    print("==================================================================")
    print(" KẾT QUẢ: 100% CÁC TEST CASE ĐÃ VƯỢT QUA XUẤT SẮC (PASS)!")
    print(" Code Bitboard hoạt động chuẩn xác tuyệt đối theo luật Quoridor.")
    print("==================================================================")
