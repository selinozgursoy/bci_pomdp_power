"""POMCP (Silver & Veness 2010; Kochenderfer et al. 2022, ch. 22) on the generative model, run online inside the trace-driven simulator.
Root states are sampled from the exact filtered belief; leaves are evaluated with the fully-observable MDP value."""
import numpy as np, numba as nb
from pomdp import NS, NA, NO, NM
from pipeline import QS, QC

@nb.njit(cache=True)
def _sample(cdf, u):
    for i in range(len(cdf)):
        if u <= cdf[i]: return i
    return len(cdf) - 1

@nb.njit(cache=True)
def _plan(b, Tc, Oc, R, Vmdp, gamma, nsims, depth, c, N, Na, Q, child):
    nn = 1; N[0] = 0
    for a in range(NA): Na[0, a] = 0; Q[0, a] = 0.0; child[0, a, :] = -1
    bc = np.cumsum(b)
    path_n = np.zeros(depth, np.int64); path_a = np.zeros(depth, np.int64); path_r = np.zeros(depth)
    for it in range(nsims):
        s = _sample(bc, np.random.random()); node = 0; d = 0; leaf = 0.0
        while True:
            if d == depth: leaf = Vmdp[s]; break
            # UCB1
            best = -1e18; a = 0
            for aa in range(NA):
                if Na[node, aa] == 0: v = 1e9 + np.random.random()
                else: v = Q[node, aa] + c * np.sqrt(np.log(N[node] + 1.0) / Na[node, aa])
                if v > best: best = v; a = aa
            s2 = _sample(Tc[a, s], np.random.random()); o = _sample(Oc[a, s2], np.random.random())
            path_n[d] = node; path_a[d] = a; path_r[d] = R[s, a]; d += 1
            nxt = child[node, a, o]; s = s2
            if nxt == -1:
                if nn < N.shape[0]:
                    child[node, a, o] = nn; N[nn] = 0
                    for aa in range(NA): Na[nn, aa] = 0; Q[nn, aa] = 0.0; child[nn, aa, :] = -1
                    nn += 1
                leaf = Vmdp[s]; break
            node = nxt
        G = leaf
        for i in range(d - 1, -1, -1):
            G = path_r[i] + gamma * G; n_ = path_n[i]; a_ = path_a[i]
            N[n_] += 1; Na[n_, a_] += 1; Q[n_, a_] += (G - Q[n_, a_]) / Na[n_, a_]
    best = -1e18; a = 0
    for aa in range(NA):
        if Na[0, aa] > 0 and Q[0, aa] > best: best = Q[0, aa]; a = aa
    return a

@nb.njit(cache=True)
def simulate_pomcp(idx, lab, e0, eL, eM, oS, oA, T, O, R, b0, cost, Vmdp, gamma, nsims, depth, c, seed):
    np.random.seed(seed)
    n = len(idx); A = np.zeros(n, np.int64); ERR = np.zeros(n); PW = np.zeros(n)
    Tc = np.zeros_like(T); Oc = np.zeros_like(O)
    for a in range(NA):
        for s in range(NS): Tc[a, s] = np.cumsum(T[a, s]); Oc[a, s] = np.cumsum(O[a, s])
    maxn = nsims * 2 + 2
    N = np.zeros(maxn); Na = np.zeros((maxn, NA)); Q = np.zeros((maxn, NA)); child = np.full((maxn, NA, NO), -1, np.int64)
    b = b0.copy(); m = 0; age = 0
    for t in range(n):
        a = _plan(b, Tc, Oc, R, Vmdp, gamma, nsims, depth, c, N, Na, Q, child)
        j = idx[t]; PW[t] = cost[m, a]
        if a == 0: age = 0; ERR[t] = e0[j]; o = oS[j]
        else:
            age += 1; k = min(age, eL.shape[1]) - 1
            ERR[t] = eL[j, k] if a == 1 else eM[j, k]; o = oA[j, min(age, oA.shape[1]) - 1]
        A[t] = a
        nbel = np.zeros(NS); tot = 0.0
        for s2 in range(NS):
            v = 0.0
            for s in range(NS): v += T[a, s, s2] * b[s]
            nbel[s2] = v * O[a, s2, o]; tot += nbel[s2]
        if tot <= 0:
            for s2 in range(NS):
                v = 0.0
                for s in range(NS): v += T[a, s, s2] * b[s]
                nbel[s2] = v; tot += v
        for s2 in range(NS): b[s2] = nbel[s2] / tot
        m = a
    return A, ERR, PW
