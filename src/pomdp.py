"""POMDP construction (standard form), QMDP / fully-observable MDP solutions, SARSOP wrapper."""
import numpy as np, subprocess, os, re, tempfile, hashlib
from pipeline import QS, QA, QC, LW
from decoders import W
NG, NM, NA = 5, 3, 3            # engagement {idle, pause, prep, active-easy, active-hard} x mode {S, L, M}; actions {SLEEP, LOCAL, MAIN}
NS, NO = NG * NM, QS + QA * QC
DT = 0.05
from paths import SARSOP as _SARSOP
SARSOP = str(_SARSOP)

class Energy:
    """Mode powers in mW, built from per-component figures (see paper Table 1)."""
    def __init__(self, p_ch=0.010, n_ch=96, n_mon=8, p_static=0.10, p_dec=0.20, p_cmd=0.05, p_radio=17.0, wake_bins=1.0, link_bins=1.0):
        self.__dict__.update(locals()); del self.__dict__['self']
        self.P = np.array([n_mon * p_ch + p_static, n_ch * p_ch + p_static + p_dec + p_cmd, n_ch * p_ch + p_static + p_dec + p_radio])
        afe = (n_ch - n_mon) * p_ch
        # extra energy (expressed as mW over one interval) for mode switches: front-end settling on wake, link set-up into MAIN
        self.SW = np.zeros((NM, NA)); self.SW[0, 1] = wake_bins * afe; self.SW[0, 2] = wake_bins * afe + link_bins * p_radio; self.SW[1, 2] = link_bins * p_radio
    def cost(self): return self.P[None, :] + self.SW          # [mode_prev, action] mW for this interval

def estimate(lab, idx, tab, smooth=0.5):
    """HMM + observation + error statistics from a labelled (composed) calibration stream."""
    Tg = np.full((NG, NG), 1e-4)
    np.add.at(Tg, (lab[:-1], lab[1:]), 1.0); present = np.bincount(lab, minlength=NG) > 0
    for g in range(NG):
        if not present[g]: Tg[g] = 0; Tg[g, g] = 1
    Tg /= Tg.sum(1, keepdims=True)
    OS = np.full((NG, QS), smooth); OA = np.full((NG, QA * QC), smooth)
    np.add.at(OS, (lab, tab['oS'][idx]), 1.0); np.add.at(OA, (lab, tab['oA'][idx, -1] - QS), 1.0)
    OS /= OS.sum(1, keepdims=True); OA /= OA.sum(1, keepdims=True)
    e = np.zeros((NG, NA, 2))                                   # [g, action, cold]
    for g in range(NG):
        m = lab == g
        if not m.any(): continue
        ii = idx[m]; e[g, 0, :] = tab['e0'][ii].mean()
        e[g, 1, 0] = tab['eL'][ii, -1].mean(); e[g, 1, 1] = tab['eL'][ii, 0].mean()
        e[g, 2, 0] = tab['eM'][ii, -1].mean(); e[g, 2, 1] = tab['eM'][ii, 0].mean()
    pi = np.bincount(lab, minlength=NG) / len(lab)
    return dict(Tg=Tg, OS=OS, OA=OA, e=e, pi=pi)

def build(est, en, lam, kappa=1.0, w=(1, 1, 1, 1, 1)):
    Tg, e = est['Tg'], est['e']; cost = en.cost(); w = np.asarray(w, float)
    T = np.zeros((NA, NS, NS)); O = np.zeros((NA, NS, NO)); R = np.zeros((NS, NA))
    for a in range(NA):
        for g in range(NG):
            for m in range(NM):
                s = g * NM + m
                for g2 in range(NG): T[a, s, g2 * NM + a] = Tg[g, g2]
                cold = int(m == 0)
                err = (Tg[g] * w * e[:, a, cold]).sum()
                lag = kappa * Tg[g, 3:].sum() if m == 0 else 0.0
                R[s, a] = -err - lag - lam * cost[m, a]
        for g2 in range(NG):
            for m2 in range(NM):
                s2 = g2 * NM + m2
                if a == 0: O[a, s2, :QS] = est['OS'][g2]
                else: O[a, s2, QS:] = est['OA'][g2]
    b0 = np.zeros(NS); b0[np.arange(NG) * NM] = est['pi']
    return dict(T=T, O=O, R=R, b0=b0)

def mdp_q(M, gamma, iters=3000):
    T, R = M['T'], M['R']; Q = np.zeros((NS, NA))
    for _ in range(iters):
        V = Q.max(1); Qn = R + gamma * np.einsum('asj,j->sa', T, V)
        if np.abs(Qn - Q).max() < 1e-9: Q = Qn; break
        Q = Qn
    return Q

def qmdp(M, gamma):
    Q = mdp_q(M, gamma); return Q.T.copy(), np.arange(NA)     # one alpha vector per action

def write_pomdp(M, gamma, path):
    T, O, R = M['T'], M['O'], M['R']
    with open(path, 'w') as f:
        f.write(f'discount: {gamma}\nvalues: reward\nstates: {NS}\nactions: {NA}\nobservations: {NO}\n')
        f.write('start: ' + ' '.join(f'{x:.8f}' for x in M['b0'] / M['b0'].sum()) + '\n')
        for a in range(NA):
            f.write(f'T: {a}\n' + '\n'.join(' '.join(f'{x:.8f}' for x in row / row.sum()) for row in T[a]) + '\n')
            f.write(f'O: {a}\n' + '\n'.join(' '.join(f'{x:.8f}' for x in row / row.sum()) for row in O[a]) + '\n')
        for a in range(NA):
            for s in range(NS): f.write(f'R: {a} : {s} : * : * {R[s, a]:.8f}\n')

def sarsop(M, gamma, timeout=10, precision=1e-3, tag=None):
    d = tempfile.mkdtemp(prefix='sarsop_'); mp, pp = d + '/m.pomdp', d + '/m.policy'
    write_pomdp(M, gamma, mp)
    out = subprocess.run([SARSOP, mp, '--timeout', str(timeout), '--precision', str(precision), '--output', pp], capture_output=True, text=True).stdout
    txt = open(pp).read()
    acts = np.array([int(a) for a in re.findall(r'<Vector action="(\d+)"', txt)])
    al = np.array([np.array(v.split(), float) for v in re.findall(r'<Vector[^>]*>([^<]*)</Vector>', txt)])
    lines = [l for l in out.splitlines() if re.match(r'^\s*[\d.]+\s+\d+\s+\d+', l)]
    info = dict(n_alpha=len(acts))
    if lines:
        x = lines[-1].split(); info.update(time=float(x[0]), lower=float(x[3]), upper=float(x[4]), gap=float(x[5]))
    subprocess.run(['rm', '-rf', d])
    return al, acts, info
