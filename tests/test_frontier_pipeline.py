import numpy as np
import importlib.util
from pathlib import Path

from research.policy_distill_common import _canonical_plane, canonical_action
from research.train_frontier_search_student import rotate_record


ROOT = Path(__file__).resolve().parent.parent


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cell_and_wall_planes_use_different_180_degree_frames():
    plane = np.zeros((9, 9), dtype=np.float32)
    plane[0, 0] = 1.0

    cell = _canonical_plane(plane, rotate=True, slot_plane=False)
    slot = _canonical_plane(plane, rotate=True, slot_plane=True)

    assert cell[8, 8] == 1.0
    assert slot[7, 7] == 1.0
    assert not slot[8, :].any()
    assert not slot[:, 8].any()


def test_rotated_wall_plane_matches_canonical_action_slot():
    for action in (81, 81 + 7, 81 + 56, 145, 145 + 63):
        wall = action - 81
        plane = np.zeros((9, 9), dtype=np.float32)
        slot = wall & 63
        plane[slot // 8, slot % 8] = 1.0
        rotated = _canonical_plane(plane, rotate=True, slot_plane=True)
        canonical = canonical_action(action, rotate=True) - 81
        canonical_slot = canonical & 63
        assert rotated[canonical_slot // 8, canonical_slot % 8] == 1.0


def test_search_record_color_augmentation_round_trips_exactly():
    agent = _load("mcts_v1_rotate_test", "submissions/trong_mcts_v1.py")
    walls = (0, 7, 64 + 56, 64 + 63)
    used = bd = br = 0
    for wall in walls:
        used |= 1 << wall
        bd |= agent.WD[wall]
        br |= agent.WR[wall]
    record = {
        "st": [4, 76, 8, 7, bd, br, used],
        "goals": [0, 8],
        "actions": [
            {"action": 3, "visits": 5, "q": 0.2, "prior": 0.4},
            {"action": 81 + 7, "visits": 2, "q": -0.1, "prior": 0.1},
            {"action": 145 + 56, "visits": 1, "q": 0.0, "prior": 0.05},
        ],
    }
    twice = rotate_record(rotate_record(record, agent), agent)
    assert twice["st"] == record["st"]
    assert twice["goals"] == record["goals"]
    assert twice["actions"] == record["actions"]


def test_proposals_keep_slots_and_prior_floor_after_frontier_rank():
    import environment

    agent = _load("combined_v4_order_test",
                  "submissions/trong_mcts_frontier_combined_v4_fixed.py")
    obs = environment.Environment().get_observation()
    st, goals = agent.parse(obs)
    legal, allowed = agent.root_legal(obs)
    ranked = agent.ranked_actions(st, 0, goals, 16, True, allowed)
    ranked = [(h, a) for h, a in ranked
              if (a in legal if a < 81 else a - 81 in allowed)]
    base_h = {a: h for h, a in ranked}
    frontier, _ = agent._fs_rank(st, 0, goals, ranked, base_h)
    existing = {a for _, a in frontier}
    combined = agent._student_add_proposals(st, 0, goals, frontier, allowed, 2)
    added = [(i, h, a) for i, (h, a) in enumerate(combined) if a not in existing]

    assert [i for i, _, _ in added] == [2, 3]
    assert all(h >= frontier[2][0] - 10.000001 for _, h, _ in added)
    assert len(agent._student_prefilter_walls(st, 0, goals, allowed)) <= 24


def test_value_deep_calls_are_disabled_at_fast_budget():
    import environment

    agent = _load("combined_v4_value_gate_test",
                  "submissions/trong_mcts_frontier_combined_v4_value_gated.py")
    st, goals = agent.parse(environment.Environment().get_observation())
    agent.TIME_BUDGET = 0.1
    agent._student_value = lambda *args: (_ for _ in ()).throw(
        AssertionError("fast cutoff should not call the value MLP")
    )
    value = agent._budgeted_value(st, 0, goals, 520.0)
    assert -1.0 <= value <= 1.0
