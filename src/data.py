"""Load the NLB MC_RTT recording (O'Doherty et al., monkey Indy, M1 Utah array),
stitch its 600 ms segments back into a continuous stream, rebin to the decision interval."""
import h5py, numpy as np

def load_rtt(path, verbose=False):
    with h5py.File(path, 'r') as h:
        tb = h['train_behavior'][:].astype(np.float64); vb = h['valid_behavior'][:].astype(np.float64)
        tr = h['train_recon_data'][:, :120].astype(np.float32); vr = h['valid_recon_data'][:, :120].astype(np.float32)
        # forward-prediction tails (next 200 ms) let us verify adjacency exactly
        tf = h['train_recon_data'][:, 120:].astype(np.float32); vf = h['valid_recon_data'][:, 120:].astype(np.float32)
    beh = np.concatenate([tb, vb]); spk = np.concatenate([tr, vr]); fwd = np.concatenate([tf, vf])
    n = len(beh)
    # successor of segment i = segment j whose first 40 bins equal i's forward tail (exact spike match)
    key_head = {spk[j, :40].tobytes(): j for j in range(n)}
    succ = np.full(n, -1); 
    for i in range(n):
        j = key_head.get(fwd[i].tobytes(), -1)
        if j != i: succ[i] = j
    has_pred = np.zeros(n, bool); has_pred[succ[succ >= 0]] = True
    chains = []
    for s in np.where(~has_pred)[0]:
        c = [s]
        while succ[c[-1]] >= 0: c.append(succ[c[-1]])
        chains.append(c)
    chains.sort(key=lambda c: c[0] if c[0] < len(tb) else 1e9)
    if verbose: print('segments', n, 'chains', len(chains), 'lens', sorted([len(c) for c in chains])[::-1][:15])
    return beh, spk, chains

def rebin(spk5, beh5, k=10):
    T = (len(spk5) // k) * k
    s = spk5[:T].reshape(-1, k, spk5.shape[1]).sum(1)
    v = beh5[:T].reshape(-1, k, 2).mean(1)
    return s, v

def build_streams(path, k=10, verbose=False):
    beh, spk, chains = load_rtt(path, verbose)
    out = []
    for c in chains:
        s5 = np.concatenate([spk[i] for i in c]); b5 = np.concatenate([beh[i] for i in c])
        s, v = rebin(s5, b5, k); out.append((s, v, c[0]))
    return out

if __name__ == '__main__':
    import sys
    st = build_streams(sys.argv[1], verbose=True)
    print([len(s) for s, _, _ in st][:20], sum(len(s) for s, _, _ in st))
