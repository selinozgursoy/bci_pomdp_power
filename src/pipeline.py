"""Per-fold preparation: decoders, detectors, per-bin error tables at every wake age, discrete observations."""
import numpy as np, pickle, os, sys
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score
from data import build_streams
from decoders import GRUDecoder, W, r2

from paths import DATA, RESULTS
RTT = str(DATA)
LW = 4            # Wiener taps
SPEED_THR = 10.0  # mm/s
NMON = 8
QS, QA, QC = 6, 6, 3

def lagmat_age(Z, age):
    """Wiener design matrix when only the most recent `age` bins exist (older taps = 0 = mean-imputed)."""
    cols = [(Z if l == 0 else np.vstack([np.zeros((l, Z.shape[1]), dtype=Z.dtype), Z[:-l]])) if l < age else np.zeros_like(Z) for l in range(LW)]
    return np.concatenate(cols, 1)

def labels_from_speed(V):
    act = np.linalg.norm(V, axis=1) > SPEED_THR
    # fill single-bin gaps inside movement
    a = act.copy(); a[1:-1] |= (act[:-2] & act[2:])
    g = np.where(a, 2, 0)
    on = np.flatnonzero(a[1:] & ~a[:-1]) + 1
    for o in on:
        for j in (o - 1, o - 2):
            if j >= 0 and g[j] == 0: g[j] = 1
    return g  # 0 rest, 1 prep, 2 active

def perturb(S, sigma, drop, rng):
    """simulated recording drift on raw spike counts: per-unit gain change + unit loss."""
    n = S.shape[1]; gain = np.exp(rng.normal(0, sigma, n)); gain[rng.random(n) < drop] = 0
    out = np.empty_like(S)
    for c in range(n):
        x = S[:, c].astype(np.int64)
        out[:, c] = rng.binomial(x, gain[c]) if gain[c] <= 1 else x + rng.poisson((gain[c] - 1) * x)
    return out

class Fold:
    def __init__(self, f, streams, seed=0):
        self.f = f; S = [s for s, _, _ in streams]; V = [v for _, v, _ in streams]
        self.te, self.ca = f, (f + 1) % 4; self.tr = [i for i in range(4) if i not in (self.te, self.ca)]
        Ytr = np.sqrt(np.concatenate([S[i] for i in self.tr])); Vtr = np.concatenate([V[i] for i in self.tr])
        self.mu, self.sd = Ytr.mean(0), Ytr.std(0) + 1e-6
        Ztr = (Ytr - self.mu) / self.sd; gtr = labels_from_speed(Vtr); acttr = gtr == 2
        self.s2 = (Vtr ** 2).sum(1)[acttr].mean()               # error normaliser: mean squared speed while active
        # LOCAL: Wiener filter
        self.wiener = Ridge(alpha=1000.).fit(lagmat_age(Ztr, LW)[LW:], Vtr[LW:])
        imp = np.abs(self.wiener.coef_).reshape(2, LW, -1).sum((0, 1)); self.order = np.argsort(-imp)
        self.pruned = {}
        for k in (8, 16, 32, 64):
            cols = np.concatenate([self.order[:k] + l * Ztr.shape[1] for l in range(LW)])
            self.pruned[k] = (cols, Ridge(alpha=1000. * k / Ztr.shape[1]).fit(lagmat_age(Ztr, LW)[LW:, cols], Vtr[LW:]))
        # MAIN: GRU
        self.gru = GRUDecoder(96, seed=seed + f).fit(Ztr, Vtr, epochs=14)
        # engagement detectors (cheap, always computable): full-array score and 8-unit monitor score
        aucs = np.array([roc_auc_score(acttr, Ztr[:, c]) for c in range(Ztr.shape[1])])
        self.mon = np.argsort(-np.abs(aucs - .5))[:NMON]
        self.det_all = LogisticRegression(C=0.1, max_iter=3000).fit(Ztr, acttr)
        self.det_mon = LogisticRegression(C=1.0, max_iter=3000).fit(Ztr[:, self.mon], acttr)
        self.Ztr, self.acttr, self.auc_order = Ztr.astype(np.float32), acttr, np.argsort(-np.abs(aucs - .5))
        self.S, self.V = S, V
        self.calib = self.block_tables(S[self.ca], V[self.ca])
        # confidence model + discretisation fitted on the calibration block only
        c = self.calib; act = c['g'] == 2
        gap = c['eL'][:, -1] - c['eM'][:, -1]; gs = np.convolve(gap, [.25, .5, .25], 'same')
        self.gap_thr = np.median(gs[act]); hard = gs > self.gap_thr
        F = self.conf_feats(c, LW)
        self.conf = LogisticRegression(C=1.0, max_iter=2000).fit(F[act], hard[act])
        cs = self.conf.decision_function(F)
        self.edges_S = np.quantile(c['sS'], np.linspace(0, 1, QS + 1)[1:-1])
        self.edges_A = np.quantile(c['sA'], np.linspace(0, 1, QA + 1)[1:-1])
        self.edges_C = np.quantile(cs[act], np.linspace(0, 1, QC + 1)[1:-1])
        self.conf_auc_cal = roc_auc_score(hard[act], cs[act])
        self.finish(self.calib); self.test = self.finish(self.block_tables(S[self.te], V[self.te]))

    def conf_feats(self, t, age):
        spd = t['spdL'][:, min(age, LW) - 1]
        return np.c_[spd, np.roll(spd, 1) if age > 1 else spd, t['sA']]

    def block_tables(self, Sraw, V):
        Z = (np.sqrt(Sraw) - self.mu) / self.sd; T = len(Z)
        PL = np.stack([self.wiener.predict(lagmat_age(Z, k)) for k in range(1, LW + 1)], 1)       # [T, LW, 2]
        PM = self.gru.run_ages(Z)                                                                 # [T, W, 2]
        eL = ((PL - V[:, None]) ** 2).sum(-1) / self.s2; eL = np.concatenate([eL, np.repeat(eL[:, -1:], W - LW, 1)], 1)
        eM = ((PM - V[:, None]) ** 2).sum(-1) / self.s2
        e0 = (V ** 2).sum(1) / self.s2
        t = dict(V=V, PLw=PL[:, -1], PMw=PM[:, -1], eL=eL, eM=eM, e0=e0, g=labels_from_speed(V),
                 spdL=np.linalg.norm(PL, axis=-1), sA=self.det_all.decision_function(Z), sS=self.det_mon.decision_function(Z[:, self.mon]))
        t['ePr'] = {k: ((m.predict(lagmat_age(Z, LW)[:, cols]) - V) ** 2).sum(1) / self.s2 for k, (cols, m) in self.pruned.items()}
        return t

    def finish(self, t):
        act = t['g'] == 2
        gap = t['eL'][:, -1] - t['eM'][:, -1]; gs = np.convolve(gap, [.25, .5, .25], 'same')
        t['hard'] = act & (gs > self.gap_thr)
        t['g4'] = np.where(act, np.where(t['hard'], 3, 2), t['g'])       # 0 rest, 1 prep, 2 active-easy, 3 active-hard
        t['oS'] = np.digitize(t['sS'], self.edges_S)                     # obs index when asleep: 0..QS-1
        oA = []
        for age in range(1, LW + 1):
            cs = self.conf.decision_function(self.conf_feats(t, age))
            oA.append(QS + np.digitize(t['sA'], self.edges_A) * QC + np.digitize(cs, self.edges_C))
        t['oA'] = np.stack(oA, 1)                                        # [T, LW]
        t['conf_auc'] = roc_auc_score(t['hard'][act], self.conf.decision_function(self.conf_feats(t, LW))[act])
        return t

    def monitor_variant(self, n):
        """calibration/test tables when the SLEEP monitor has n units instead of NMON."""
        mon = self.auc_order[:n]; det = LogisticRegression(C=1.0, max_iter=3000).fit(self.Ztr[:, mon], self.acttr)
        out = []
        for which, blk in (('calib', self.ca), ('test', self.te)):
            t = dict(getattr(self, which)); Z = (np.sqrt(self.S[blk]) - self.mu) / self.sd
            t['sS'] = det.decision_function(Z[:, mon]); out.append(t)
        edges = np.quantile(out[0]['sS'], np.linspace(0, 1, QS + 1)[1:-1])
        for t in out: t['oS'] = np.digitize(t['sS'], edges); t['auc_mon'] = roc_auc_score(t['g'] == 2, t['sS'])
        return out

    def drifted_test(self, sigma, drop, seed):
        rng = np.random.default_rng(seed)
        return self.finish(self.block_tables(perturb(self.S[self.te], sigma, drop, rng), self.V[self.te]))

def get_folds():
    p = RESULTS / 'folds.pkl'
    if p.exists(): return pickle.load(open(p, 'rb'))
    if not DATA.exists(): raise FileNotFoundError(f'{DATA} not found: run scripts/get_data.sh or set BCI_RTT_FILE')
    st = build_streams(RTT); folds = [Fold(f, st) for f in range(4)]
    pickle.dump(folds, open(p, 'wb')); return folds

if __name__ == '__main__':
    import pipeline  # import by module name so the cached Fold objects unpickle from other scripts
    folds = pipeline.get_folds()
    for F in folds:
        t = F.test; act = t['g'] == 2
        print('fold', F.f, 'R2 L/M %.3f %.3f' % (r2(t['V'], t['PLw']), r2(t['V'], t['PMw'])),
              'act err L/M/0 %.3f %.3f %.3f' % (t['eL'][act, -1].mean(), t['eM'][act, -1].mean(), t['e0'][act].mean()),
              'rest err L/M %.3f %.3f' % (t['eL'][t['g'] == 0, -1].mean(), t['eM'][t['g'] == 0, -1].mean()),
              'cold(age1) act err L/M %.3f %.3f' % (t['eL'][act, 0].mean(), t['eM'][act, 0].mean()),
              'AUC det all/mon %.3f %.3f' % (roc_auc_score(act, t['sA']), roc_auc_score(act, t['sS'])),
              'conf AUC cal/test %.3f %.3f' % (F.conf_auc_cal, t['conf_auc']), 'frac g', np.bincount(t['g4'], minlength=4) / len(act),
              'pruned act err', {k: round(float(v[act].mean()), 3) for k, v in t['ePr'].items()})
