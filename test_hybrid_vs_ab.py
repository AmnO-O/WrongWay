import environment
import submissions.alpha_beta_master as ab
import submissions.relative_hybrid_master as hybrid

for is_p0 in [True, False]:
    env = environment.Environment(starting_player=0)
    obs = env.get_observation()
    while not env.done and env.turn_count < 150:
        p = env.current_player
        is_hybrid = (p == 0 and is_p0) or (p == 1 and not is_p0)
        act = hybrid.choose_action(obs) if is_hybrid else ab.choose_action(obs)
        env.step(act)
        obs = env.get_observation()
    hybrid_won = (env.winner == 0 and is_p0) or (env.winner == 1 and not is_p0)
    side = "P0" if is_p0 else "P1"
    res = "WIN" if hybrid_won else "LOSS"
    print(f"Hybrid as {side} vs AlphaBeta => {res} in {env.turn_count} turns")
