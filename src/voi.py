"""Explicit value of information (Kochenderfer et al. 2022, value of information; POMDP value functions).
For an asleep implant with belief b, compare the expected value-to-go after receiving the awake observation
versus the sleep observation, holding the mode fixed at SLEEP so that only the information differs:
    VOI(b) = sum_o P_A(o|b) V(b'_{A,o}) - sum_o P_S(o|b) V(b'_{S,o}),   V(b) = max_alpha alpha.b  (SARSOP)
Dividing by lambda expresses it in mW, directly comparable to the extra power of one wake-up."""
import json, numpy as np
from pipeline import get_folds, QS
from pomdp import Energy, estimate, build, sarsop, qmdp, NG, NM, NS
from experiments import streams, GAMMA
from paths import RESULTS

def voi(b, M, al):
    bbar = M['T'][0].T @ b                                   # predicted next state if we keep sleeping (mode S)
    out = []
    for a in (0, 1):                                         # observation channel of SLEEP vs awake
        O = M['O'][a][:, QS:] if a else M['O'][a][:, :QS]   # [NS, n_obs]
        joint = bbar[:, None] * O                            # P(s', o)
        po = joint.sum(0); keep = po > 1e-12
        post = joint[:, keep] / po[keep]                     # columns are posteriors b'_o (already mode S)
        out.append(float(po[keep] @ (al @ post).max(0)))
    return out[1] - out[0]

def belief_family(p, pi):
    """mass p on engaged states (pause, prep, active) in stationary proportion, 1-p on idle; mode = SLEEP."""
    b = np.zeros(NS); w = pi[1:] / pi[1:].sum()
    b[0 * NM + 0] = 1 - p
    for g in range(1, NG): b[g * NM + 0] = p * w[g - 1]
    return b

def look_cost(b, M, lam):
    """immediate cost (mW-equivalent) of waking for one interval instead of sleeping: extra power plus the extra
    decoding error an awake decoder adds (jitter at rest, cold start), net of any decoding benefit. Cheapest awake mode."""
    R = b @ M['R']; return float((R[0] - max(R[1], R[2])) / lam)

def replay_beliefs(tst, tab, M, al, ac):
    """SARSOP policy on a test stream; returns beliefs at steps where the implant is asleep."""
    b = M['b0'] / M['b0'].sum(); m = 0; age = 0; out = []
    for t in range(len(tst[0])):
        if m == 0: out.append(b.copy())
        a = int(ac[np.argmax(al @ b)]); j = tst[0][t]
        if a == 0: age = 0; o = tab['oS'][j]
        else: age += 1; o = tab['oA'][j, min(age, 4) - 1]
        nb = M['O'][a][:, o] * (M['T'][a].T @ b); b = nb / nb.sum(); m = a
    return np.array(out)

if __name__ == '__main__':
    folds = get_folds(); NF = len({b['f'] for b in json.load(open(RESULTS / 'baselines.json'))})
    ps = np.linspace(0, 1, 41); res = {}
    for n_mon in (1, 8):
        for lam in (0.003, 0.03):
            curves, fr, med, auc, frc, dis, cost_med, ccurves = [], [], [], [], [], [], [], []
            for F in folds[:NF]:
                ctab, ttab = F.monitor_variant(n_mon); en = Energy(n_mon=n_mon)
                cal, tst = streams(F, 'intermittent', calib_tab=ctab, test_tab=ttab)
                est = estimate(cal[1], cal[0], ctab); M = build(est, en, lam, 1.0)
                al, ac, info = sarsop(M, GAMMA, timeout=5)
                wake_mW = en.cost()[0, 1] - en.cost()[0, 0]
                curves.append([voi(belief_family(p, est['pi']), M, al) / lam for p in ps]); ccurves.append([look_cost(belief_family(p, est['pi']), M, lam) for p in ps])
                B = replay_beliefs(tst, ttab, M, al, ac); v = np.array([voi(b, M, al) for b in B]) / lam
                c = np.array([look_cost(b, M, lam) for b in B]); qa, qc = qmdp(M, GAMMA)
                a_s = ac[np.argmax(B @ al.T, 1)]; a_q = qc[np.argmax(B @ qa.T, 1)]
                fr.append(float((v > wake_mW).mean())); med.append(float(np.median(v))); auc.append(float(ttab['auc_mon']))
                frc.append(float((v > c).mean())); dis.append(float((a_s != a_q).mean())); cost_med.append(float(np.median(c)))
            res[f'{n_mon}_{lam}'] = dict(ps=ps.tolist(), voi_mW=np.mean(curves, 0).tolist(), voi_sd=np.std(curves, 0).tolist(), wake_mW=float(wake_mW),
                                        frac_pays=fr, median_voi_mW=med, auc=auc, peak=float(np.max(np.mean(curves, 0))),
                                        frac_pays_full=frc, disagree=dis, median_look_cost_mW=cost_med,
                                        look_cost_curve=np.mean(ccurves, 0).tolist())
            print(n_mon, lam, 'peak VOI %.3f mW (wake %.2f mW)' % (res[f'{n_mon}_{lam}']['peak'], wake_mW), 'frac asleep steps where VOI>wake', np.round(fr, 3), 'median', np.round(med, 4), 'auc', np.round(auc, 3), '| VOI>full look cost', np.round(frc, 3), 'median look cost', np.round(cost_med, 2), 'SARSOP!=QMDP asleep', np.round(dis, 3))
    json.dump(res, open(RESULTS / 'voi.json', 'w'))
