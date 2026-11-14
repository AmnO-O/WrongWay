import numpy as np

data_200 = np.load('training/pure_web_dagger_200.npz')
data_prev = np.load('training/pure_web_dagger_combined.npz')

s = np.concatenate([data_prev['states'], data_200['states']], axis=0)
a = np.concatenate([data_prev['actions'], data_200['actions']], axis=0)
v = np.concatenate([data_prev['values'], data_200['values']], axis=0)

print(f"Previous: {len(data_prev['states'])} | Fresh 200: {len(data_200['states'])} | Total: {len(s)}")

# Consensus Filter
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

np.savez_compressed('training/mega_dagger_46k.npz', states=s, actions=a, values=v)
print("Saved 45,996 aggregated samples to training/mega_dagger_46k.npz!")
