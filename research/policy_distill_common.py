"""Shared state encoding and feature extraction for policy distillation.

This module is research-only and may use NumPy.  The exported student agent
contains a small standard-library-only copy of ``action_features``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


N_FEATURES = 36


def load_agent(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("policy_distill_agent", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compact_observation(obs):
    """Keep only fields needed to reconstruct a training position."""
    return {
        "turn": int(obs.get("turn", 0)),
        "max_turns": int(obs.get("max_turns", 500)),
        "you": {
            "position": list(obs["you"]["position"]),
            "goal_row": int(obs["you"]["goal_row"]),
            "walls_remaining": int(obs["you"]["walls_remaining"]),
        },
        "opponent": {
            "position": list(obs["opponent"]["position"]),
            "goal_row": int(obs["opponent"]["goal_row"]),
            "walls_remaining": int(obs["opponent"]["walls_remaining"]),
        },
        "walls": {
            "horizontal": [list(x) for x in obs["walls"]["horizontal"]],
            "vertical": [list(x) for x in obs["walls"]["vertical"]],
        },
        "legal_moves": [list(x) for x in obs.get("legal_moves", [])],
        "legal_walls": [dict(x) for x in obs.get("legal_walls", [])],
    }


def legal_wall_set(obs):
    return {
        (0 if w["orientation"] == "H" else 64) + 8 * w["row"] + w["col"]
        for w in obs.get("legal_walls", [])
    }


def _field(agent, bd, br, sources):
    """Multi-source bitboard BFS returning the 81-cell distance field."""
    mD, mU, mR, mL = agent._mask_cached(bd, br)
    front = seen = sources
    out = np.full(81, 255, dtype=np.uint8)
    depth = 0
    while front:
        x = front
        while x:
            bit = x & -x
            out[bit.bit_length() - 1] = depth
            x ^= bit
        nxt = (((front & mD) << 9) | ((front & mU) >> 9) |
               ((front & mR) << 1) | ((front & mL) >> 1)) & ~seen
        seen |= nxt
        front = nxt
        depth += 1
    return out


def _goal_bits(row):
    return ((1 << 9) - 1) << (9 * row)


SLOT_PLANES = frozenset((2, 3, 11, 12, 16, 17, 18, 19))


def _canonical_plane(values, rotate, slot_plane=False):
    plane = np.asarray(values, dtype=np.float32).reshape(9, 9)
    if not rotate:
        return plane
    if not slot_plane:
        return plane[::-1, ::-1].copy()
    # Wall features are 8x8 slot planes embedded in the top-left of a 9x9
    # tensor.  Rust encode.rs canonicalizes slot s as 63-s, i.e. (r,c) ->
    # (7-r,7-c); rotating the full 9x9 grid would incorrectly shift every
    # wall by (+1,+1) and leak row/column 0 into the unused border.
    out = np.zeros_like(plane)
    out[:8, :8] = plane[:8, :8][::-1, ::-1]
    return out


def canonical_action(action, rotate):
    if not rotate:
        return action
    if action < 81:
        return 80 - action
    w = action - 81
    return 81 + (64 if w >= 64 else 0) + (63 - (w & 63))


def encode20(agent, obs, st, goals, side=0, force_recompute_legal=False):
    """Encode one WrongWay position in the champion's canonical 20-plane frame.

    This mirrors the Rust encoder semantically.  It favors clarity over speed;
    teacher labeling is batched and offline.
    """
    p = st[side]
    op = st[1 - side]
    wme = st[2 + side]
    wop = st[2 + (1 - side)]
    bd, br, used = st[4], st[5], st[6]
    rotate = goals[side] == 0

    own_goal = goals[side]
    opp_goal = goals[1 - side]
    own_df = _field(agent, bd, br, _goal_bits(own_goal))
    opp_df = _field(agent, bd, br, _goal_bits(opp_goal))
    own_from = _field(agent, bd, br, 1 << p)
    opp_from = _field(agent, bd, br, 1 << op)
    dme = int(own_df[p])
    dop = int(opp_df[op])

    own_path = ((own_from.astype(np.int16) + own_df.astype(np.int16)) == dme).astype(np.float32)
    opp_path = ((opp_from.astype(np.int16) + opp_df.astype(np.int16)) == dop).astype(np.float32)

    legal = set() if force_recompute_legal else (legal_wall_set(obs) if side == 0 else set())
    # Observation legality is reserve-dependent. Recompute when it is absent,
    # and also for non-root uses where the observation describes the other side.
    if force_recompute_legal or (not legal and (wme == 0 or side != 0)):
        for wall in range(128):
            if not (used & agent.CONF[wall]) and agent.wall_legal(st, wall, goals):
                legal.add(wall)

    hwall = np.zeros(81, np.float32)
    vwall = np.zeros(81, np.float32)
    legal_h = np.zeros(81, np.float32)
    legal_v = np.zeros(81, np.float32)
    for wall in range(128):
        slot = wall & 63
        pos = (slot // 8) * 9 + slot % 8
        if used >> wall & 1:
            (vwall if wall >= 64 else hwall)[pos] = 1.0
        if wall in legal:
            (legal_v if wall >= 64 else legal_h)[pos] = 1.0

    own_threat = own_df.copy()
    opp_threat = opp_df.copy()
    attack_h = np.zeros(81, np.float32)
    attack_v = np.zeros(81, np.float32)
    threat_h = np.zeros(81, np.float32)
    threat_v = np.zeros(81, np.float32)

    own_critical = set(agent.critical(bd, br, p, own_goal, 99))
    opp_critical = set(agent.critical(bd, br, op, opp_goal, 99))
    for wall in legal:
        bd2, br2 = bd | agent.WD[wall], br | agent.WR[wall]
        slot = wall & 63
        pos = (slot // 8) * 9 + slot % 8
        if wme > 0:
            nd = agent.dcalc(bd2, br2, op, opp_goal)
            delta = max(0, nd - dop)
            if delta:
                (attack_v if wall >= 64 else attack_h)[pos] = min(delta, 8) / 8.0
            if wall in opp_critical and delta:
                opp_threat = np.maximum(opp_threat, _field(agent, bd2, br2, _goal_bits(opp_goal)))
        if wop > 0:
            nd = agent.dcalc(bd2, br2, p, own_goal)
            delta = max(0, nd - dme)
            if delta:
                (threat_v if wall >= 64 else threat_h)[pos] = min(delta, 8) / 8.0
            if wall in own_critical and delta:
                own_threat = np.maximum(own_threat, _field(agent, bd2, br2, _goal_bits(own_goal)))

    pawn_me = np.zeros(81, np.float32); pawn_me[p] = 1.0
    pawn_op = np.zeros(81, np.float32); pawn_op[op] = 1.0
    ones = np.ones(81, np.float32)
    planes = [
        pawn_me, pawn_op, hwall, vwall,
        ones * (wme / 10.0), ones * (wop / 10.0), ones,
        np.minimum(own_df, 20).astype(np.float32) / 20.0,
        np.minimum(opp_df, 20).astype(np.float32) / 20.0,
        own_path, opp_path, legal_h, legal_v,
        ones * max(-1.0, min(1.0, (dop - dme) / 20.0)),
        np.minimum(own_threat, 20).astype(np.float32) / 20.0,
        np.minimum(opp_threat, 20).astype(np.float32) / 20.0,
        attack_h, attack_v, threat_h, threat_v,
    ]
    return np.stack([
        _canonical_plane(x, rotate, plane_id in SLOT_PLANES)
        for plane_id, x in enumerate(planes)
    ]), rotate


def candidate_actions(agent, obs, st, goals, wall_k=16):
    cells = {r * 9 + c for r, c in obs.get("legal_moves", [])}
    allowed = legal_wall_set(obs)
    ranked = agent.ranked_actions(st, 0, goals, wall_k=wall_k, root=True, allow=allowed)
    return [(score, action) for score, action in ranked
            if (action in cells if action < 81 else action - 81 in allowed)]


def proposal_wall_score(agent, st, side, goals, action):
    """Put a novel teacher-proposed wall onto the engine's heuristic scale."""
    wall = action - 81
    bd, br = st[4], st[5]
    p, op = st[side], st[1 - side]
    dme = agent.dcalc(bd, br, p, goals[side])
    dop = agent.dcalc(bd, br, op, goals[1 - side])
    gain, harm, new_op, new_me = agent.wall_profile(
        st, side, wall, goals, (dme, dop)
    )
    if new_op >= 999 or new_me >= 999:
        return None
    value = 90.0 * (gain - harm - 1) - 21.0
    if gain >= 2:
        value += 12.0
    if gain >= 4:
        value += min(35.0, 4.0 * (gain - 3))
    if st[6]:
        links = sum(1 for x in agent.NEAR[wall] if st[6] >> x & 1)
        value += min(16.0, 6.0 * links)
    if st[2 + (1 - side)] == 0 and dme <= dop and gain <= 1:
        value -= 170.0
    if dme <= 3 and dme <= dop and gain < 2:
        value -= 90.0
    return value


def action_features(agent, st, side, goals, action, heuristic_score=0.0):
    """Cheap fixed-width features used by the embedded policy student."""
    p, op = st[side], st[1 - side]
    wme, wop = st[2 + side], st[2 + (1 - side)]
    bd, br, used = st[4], st[5], st[6]
    dme = agent.dcalc(bd, br, p, goals[side])
    dop = agent.dcalc(bd, br, op, goals[1 - side])
    pr, pc = divmod(p, 9); orow, oc = divmod(op, 9)
    rotate = goals[side] == 0
    cpr = 8 - pr if rotate else pr
    cor = 8 - orow if rotate else orow
    cpc = 8 - pc if rotate else pc
    coc = 8 - oc if rotate else oc
    adjacent = abs(pr - orow) + abs(pc - oc) == 1
    f = [
        1.0, dme / 20.0, dop / 20.0, (dop - dme) / 20.0,
        wme / 10.0, wop / 10.0, used.bit_count() / 20.0,
        float(adjacent), cpr / 8.0, cor / 8.0,
        (cpc - 4) / 4.0, (coc - 4) / 4.0,
        max(-3.0, min(3.0, heuristic_score / 220.0)),
        float(action < 81), float(81 <= action < 145), float(action >= 145),
    ]
    extra = [0.0] * 20
    if action < 81:
        nr, nc = divmod(action, 9)
        nd = agent.dcalc(bd, br, action, goals[side])
        moves_opp = agent.pawn_moves(op, action, agent._mask_cached(bd, br))
        gives_jump = any(agent.dcalc(bd, br, x, goals[1 - side]) <= dop - 2 for x in moves_opp)
        extra[0] = max(-2.0, min(2.0, dme - nd)) / 2.0
        extra[1] = nd / 20.0
        extra[2] = float(abs(nr - pr) + abs(nc - pc) > 1)
        extra[3] = float(nr == goals[side])
        extra[4] = float(nc in (0, 8))
        extra[5] = 1.0 - abs(nc - 4) / 4.0
        extra[6] = float(gives_jump)
        extra[7] = ((8 - nr if rotate else nr) - cpr) / 2.0
    else:
        wall = action - 81
        gain, harm, new_op, new_me = agent.wall_profile(st, side, wall, goals, (dme, dop))
        slot = wall & 63
        wr, wc = divmod(slot, 8)
        links = sum(1 for x in agent.NEAR[wall] if used >> x & 1)
        extra[8] = min(gain, 8) / 8.0
        extra[9] = min(harm, 8) / 8.0
        extra[10] = max(-8, min(8, gain - harm)) / 8.0
        extra[11] = min(new_op, 20) / 20.0
        extra[12] = min(new_me, 20) / 20.0
        extra[13] = (abs(wr + 0.5 - orow) + abs(wc + 0.5 - oc)) / 16.0
        extra[14] = (abs(wr + 0.5 - pr) + abs(wc + 0.5 - pc)) / 16.0
        extra[15] = min(links, 4) / 4.0
        extra[16] = float(wall >= 64)
        extra[17] = float(gain >= 2)
        extra[18] = float(harm == 0)
        extra[19] = (wme - 1) / 10.0
    f.extend(extra)
    assert len(f) == N_FEATURES
    return f
