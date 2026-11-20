"""Cheap state features for champion value distillation.

The feature definition is intentionally standard-library friendly. Keep this
file and the copy emitted by ``export_student_value_mcts.py`` in sync.
"""

from __future__ import annotations


N_VALUE_FEATURES = 32


def value_features(agent, st, side, goals):
    p, op = st[side], st[1 - side]
    wme, wop = st[2 + side], st[2 + (1 - side)]
    bd, br, used = st[4], st[5], st[6]
    dme = agent.dcalc(bd, br, p, goals[side])
    dop = agent.dcalc(bd, br, op, goals[1 - side])
    pr, pc = divmod(p, 9)
    rr, rc = divmod(op, 9)
    rotate = goals[side] == 0
    cpr = 8 - pr if rotate else pr
    crr = 8 - rr if rotate else rr
    cpc = 8 - pc if rotate else pc
    crc = 8 - rc if rotate else rc
    m = agent._mask_cached(bd, br)
    own_moves = agent.pawn_moves(p, op, m)
    opp_moves = agent.pawn_moves(op, p, m)
    own_jump = any(abs((q // 9) - pr) + abs((q % 9) - pc) > 1 for q in own_moves)
    opp_jump = any(abs((q // 9) - rr) + abs((q % 9) - rc) > 1 for q in opp_moves)
    diff = dop - dme
    wd = wme - wop
    feats = [
        1.0,
        dme / 20.0,
        dop / 20.0,
        diff / 20.0,
        wme / 10.0,
        wop / 10.0,
        wd / 10.0,
        used.bit_count() / 20.0,
        cpr / 8.0,
        crr / 8.0,
        (cpc - 4) / 4.0,
        (crc - 4) / 4.0,
        (cpr - crr) / 8.0,
        abs(pc - rc) / 8.0,
        (abs(pr - rr) + abs(pc - rc)) / 16.0,
        float(abs(pr - rr) + abs(pc - rc) == 1),
        len(own_moves) / 4.0,
        len(opp_moves) / 4.0,
        float(own_jump),
        float(opp_jump),
        float(pc in (0, 8)),
        float(rc in (0, 8)),
        float(dme <= 3),
        float(dop <= 3),
        float(wme == 0 and wop == 0),
        float(wop == 0),
        float(wme == 0),
        float(dme <= dop),
        diff * (wme + wop) / 400.0,
        (min(wme, dop) - min(wop, dme)) / 20.0,
        (dme + dop) / 40.0,
        wd * min(dme, dop) / 200.0,
    ]
    assert len(feats) == N_VALUE_FEATURES
    return feats
