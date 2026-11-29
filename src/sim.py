"""Trace-driven simulator: every observation and decoding error is a real held-out bin; usage profiles only
decide how real rest and movement segments are ordered."""
import numpy as np, numba as nb
from pipeline import QS, QA, QC, LW
from decoders import W
from pomdp import NG, NM, NA, NS, NO

def segments(g):
    """native rest runs (trimmed: 'deep rest') and movement bouts (prep+active run) of a block."""
    T = len(g); act = g == 2; ch = np.flatnonzero(np.diff(act.astype(int))) + 1
    bounds = np.r_[0, ch, T]; runs = [(bounds[i], bounds[i + 1], act[bounds[i]]) for i in range(len(bounds) - 1)]
    deep = [(a + 2, b - 3) for a, b, isact in runs if not isact and b - 3 - (a + 2) >= 1]
    onsets = [a for a, b, isact in runs if isact and a >= 2]            # active run starts
    ends = {a: b for a, b, isact in runs if isact}
    return deep, onsets, ends

def compose(g4, idle_mean_s, burst_bouts, n_steps, rng):
    """Returns (idx, lab5): native bin index per step and 5-state label.  idle_mean_s=None -> native replay."""
    T = len(g4)
    if idle_mean_s is None:
        idx = np.arange(W, T); lab = g4[idx] + 1; return idx, lab
    g = np.minimum(g4, 2); deep, onsets, ends = segments(g); onsets = np.array(onsets)
    idx, lab = [], []
    while len(idx) < n_steps:
        L = max(4, int(rng.exponential(idle_mean_s / 0.05)))
        while L > 0:                                                   # idle = real deep-rest runs, tiled
            a, b = deep[rng.integers(len(deep))]; n = min(L, b - a)
            idx.extend(range(a, a + n)); lab.extend([0] * n); L -= n
        o = onsets[rng.integers(len(onsets))]; k = max(1, rng.geometric(1.0 / burst_bouts))
        later = onsets[onsets >= o][:k]; end = min(ends[later[-1]] + 1, T - 1)
        s = max(o - 2, W)
        if end <= s: continue
        idx.extend(range(s, end)); lab.extend(list(g4[s:end] + 1))      # 1 pause, 2 prep, 3 easy, 4 hard
    return np.array(idx[:n_steps]), np.array(lab[:n_steps])

@nb.njit(cache=True)
def _tree_predict(feat, tl, tr, tf, tt, tv):
    n = 0
    while tl[n] != -1:
        n = tl[n] if feat[tf[n]] <= tt[n] else tr[n]
    return tv[n]

@nb.njit(cache=True)
def simulate(kind, idx, lab, e0, eL, eM, oS, oA, T, O, b0, cost,
             alphas, acts, rule, tl, tr, tf, tt, tv, exp_alphas, exp_acts, record):
    """kind: 0 alpha-vector policy on belief; 1 threshold rule; 2 fixed action (rule[0]); 3 tree classifier;
    4 oracle (alpha policy on the true previous engagement).  Returns per-step action, error, power (+features)."""
    n = len(idx); A = np.zeros(n, np.int64); ERR = np.zeros(n); PW = np.zeros(n)
    FE = np.zeros((n if record else 1, 8)); EX = np.zeros(n if record else 1, np.int64)
    b = b0.copy(); m = 0; age = 0; cnt = 0; ema1 = 0.0; ema2 = 0.0; ema3 = 0.0; last_sb = 0.0; last_cb = -1.0; since = 50.0
    feat = np.zeros(8)
    for t in range(n):
        feat[0] = m; feat[1] = last_sb; feat[2] = last_cb; feat[3] = ema1; feat[4] = ema2; feat[5] = ema3; feat[6] = min(since, 50.0); feat[7] = min(age, 20)
        if kind == 0 or kind == 4:
            best = -1e18; a = 0
            for i in range(alphas.shape[0]):
                v = 0.0
                for s in range(NS): v += alphas[i, s] * b[s]
                if v > best: best = v; a = acts[i]
        elif kind == 1:
            if m == 0: a = int(rule[3]) if last_sb >= rule[0] else 0
            else: a = 0 if cnt >= rule[2] else int(rule[3])
        elif kind == 2: a = int(rule[0])
        else: a = _tree_predict(feat, tl, tr, tf, tt, tv)
        if record:
            FE[t] = feat; best = -1e18
            for i in range(exp_alphas.shape[0]):
                v = 0.0
                for s in range(NS): v += exp_alphas[i, s] * b[s]
                if v > best: best = v; EX[t] = exp_acts[i]
        j = idx[t]; PW[t] = cost[m, a]
        if a == 0:
            age = 0; ERR[t] = e0[j]; o = oS[j]; sb = float(o); cb = -1.0
        else:
            age += 1; k = min(age, eL.shape[1]) - 1
            ERR[t] = eL[j, k] if a == 1 else eM[j, k]
            o = oA[j, min(age, oA.shape[1]) - 1]; sb = float((o - QS) // QC); cb = float((o - QS) % QC)
            if sb < rule[1]: cnt += 1
            else: cnt = 0
        if a == 0: cnt = 0
        last_sb = sb; last_cb = cb; ema1 = 0.5 * ema1 + 0.5 * sb; ema2 = 0.8 * ema2 + 0.2 * sb; ema3 = 0.95 * ema3 + 0.05 * sb
        since = 0.0 if sb >= 4 else since + 1
        A[t] = a
        # belief update  b'(s') ∝ O(o|a,s') Σ_s T(s'|s,a) b(s)
        nbel = np.zeros(NS); tot = 0.0
        for s2 in range(NS):
            if O[a, s2, o] > 0:
                v = 0.0
                for s in range(NS): v += T[a, s, s2] * b[s]
                nbel[s2] = v * O[a, s2, o]; tot += nbel[s2]
        if kind == 4:
            for s2 in range(NS): nbel[s2] = 0.0
            nbel[lab[t] * NM + a] = 1.0; tot = 1.0
        if tot <= 0:
            for s2 in range(NS):
                v = 0.0
                for s in range(NS): v += T[a, s, s2] * b[s]
                nbel[s2] = v; tot += v
        for s2 in range(NS): b[s2] = nbel[s2] / tot
        m = a
    return A, ERR, PW, FE, EX

EMPTY_F = np.zeros((1, NS)); EMPTY_I = np.zeros(1, np.int64); EMPTY_T = (np.array([-1]), np.array([-1]), np.array([0]), np.array([0.]), np.array([0]))

def run(kind, stream, tab, M, cost, alphas=None, acts=None, rule=(0, 0, 0, 0), tree=None, expert=None, record=False):
    idx, lab = stream
    al = EMPTY_F if alphas is None else np.ascontiguousarray(alphas); ac = EMPTY_I if acts is None else acts.astype(np.int64)
    tl, tr, tf, tt, tv = EMPTY_T if tree is None else tree
    ea, ec = (EMPTY_F, EMPTY_I) if expert is None else (np.ascontiguousarray(expert[0]), expert[1].astype(np.int64))
    return simulate(kind, idx, lab, tab['e0'], tab['eL'], tab['eM'], tab['oS'], tab['oA'], M['T'], M['O'], M['b0'] / M['b0'].sum(), cost,
                    al, ac, np.array(rule, float), tl, tr, tf, tt, tv, ea, ec, record)

def metrics(A, ERR, PW, lab, idx=None):
    act = lab >= 3; rest = lab <= 1
    on = np.flatnonzero(act[1:] & ~act[:-1]) + 1
    lat = []
    for o in on:
        k = o
        while k < len(A) and A[k] == 0 and act[k]: k += 1
        lat.append(k - o)
    lat = np.array(lat) if len(on) else np.zeros(1)
    return dict(power=float(PW.mean()), err_active=float(ERR[act].mean()), err_rest=float(ERR[rest].mean()), err_all=float(ERR.mean()),
                frac=[float((A == a).mean()) for a in range(3)], frac_active=[float((A[act] == a).mean()) for a in range(3)],
                miss=float((lat > 0).mean()), latency_ms=float(lat.mean() * 50), n_onsets=int(len(on)), active_share=float(act.mean()))
