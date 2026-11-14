import numpy as np

d_46k = np.load('training/backup_all/mega_dagger_46k.npz')
d_300 = np.load('training/pure_web_dagger_300.npz')

s = np.concatenate([d_46k['states'], d_300['states']], axis=0)
a = np.concatenate([d_46k['actions'], d_300['actions']], axis=0)
v = np.concatenate([d_46k['values'], d_300['values']], axis=0)

print(f"46k champion: {len(d_46k['states'])} | 300 fresh: {len(d_300['states'])} | Total: {len(s)}")

# Consensus Majority Filter to resolve any identical-state action ambiguities
state_dict = {}
for i in range(len(s)):
    s_bytes = s[i].tobytes()
    act = int(a[i])
    if s_bytes not in state_dict:
        state_dict[s_bytes] = {}
    state_dict[s_bytes][act] = state_dict[s_bytes].get(act, 0) + 1

consensus_act = {sb: max(counts.items(), key=lambda x: x[1])[0] for sb, counts in state_dict.items()}
for i in range(len(s)):
    s_bytes = s[i].tobytes()
    a[i] = consensus_act[s_bytes]

out_path = 'training/grandmaster_ultimate_85k.npz'
np.savez_compressed(out_path, states=s, actions=a, values=v)
print(f"Saved {len(s)} ultimate consensus samples to '{out_path}'!")
