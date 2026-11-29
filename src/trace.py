"""Short replay with belief recording, for the trace figure and policy maps."""
import numpy as np, json, pickle
from pipeline import get_folds, QS, QC
from pomdp import *
from sim import compose
from experiments import streams, GAMMA
from paths import RESULTS

def replay(F, tst, M, al, ac, cost, t0, n):
    b = M['b0'] / M['b0'].sum(); m = 0; age = 0; out = dict(a=[], b=[], err=[], pw=[], lab=[], spd=[], dec=[], sS=[])
    tab = F.test
    for t in range(t0 + n):
        a = int(ac[np.argmax(al @ b)]); j = tst[0][t]
        if a == 0: age = 0; err = tab['e0'][j]; o = tab['oS'][j]; dec = 0.0
        else:
            age += 1; k = min(age, 16) - 1; err = (tab['eL'] if a == 1 else tab['eM'])[j, k]; o = tab['oA'][j, min(age, 4) - 1]
            dec = float(np.linalg.norm(tab['PLw'][j] if a == 1 else tab['PMw'][j]))
        if t >= t0:
            for k_, v in zip(out, [a, b.reshape(NG, NM).sum(1), err, cost[m, a], tst[1][t], float(np.linalg.norm(tab['V'][j])), dec, tab['sS'][j]]): out[k_].append(v)
        nb_ = M['O'][a][:, o] * (M['T'][a].T @ b); b = nb_ / nb_.sum(); m = a
    return {k: np.array(v) for k, v in out.items()}

if __name__ == '__main__':
    folds = get_folds(); F = folds[0]; en = Energy(); cal, tst = streams(F, 'intermittent'); est = estimate(cal[1], cal[0], F.calib)
    res = {}
    for lam in (0.003, 0.03):
        M = build(est, en, lam, 1.0); al, ac, info = sarsop(M, GAMMA, timeout=8); qa, qc = qmdp(M, GAMMA)
        # pick a window with two bursts
        lab = tst[1]; starts = np.flatnonzero((lab[1:] >= 2) & (lab[:-1] == 0)); t0 = int(starts[3]) - 60
        res[lam] = dict(tr=replay(F, tst, M, al, ac, en.cost(), t0, 420), al=al, ac=ac, qa=qa, qc=qc, M=M)
    pickle.dump(res, open(RESULTS / 'trace.pkl', 'wb')); print('ok', t0)
