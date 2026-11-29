import numpy as np, json, os, sys, time, pickle, itertools
from multiprocessing import Pool
from sklearn.tree import DecisionTreeClassifier
from pipeline import get_folds, QS, QA, QC
from pomdp import *
from sim import *
from pomcp import simulate_pomcp
from paths import RESULTS
OUT = str(RESULTS)
GAMMA = 0.97
LAMS = [0.0001, 0.001, 0.002, 0.003, 0.005, 0.01, 0.03, 0.1, 0.3]
KAPPAS = [1.0]
PROFILES = {'native': (None, 0), 'intermittent': (5.0, 4), 'sparse': (30.0, 4)}
NSTEP = int(os.environ.get('NSTEP', 20000))   # steps per test stream
NF = int(os.environ.get('NF', 4))               # number of block rotations (max 4)
TO = float(os.environ.get('SARSOP_TIMEOUT', 15)) # SARSOP time budget per problem, seconds
FOLDS = None

def streams(F, prof, seed=0, calib_tab=None, test_tab=None, idle=None):
    idle_, nb_ = PROFILES[prof]; idle_ = idle if idle is not None else idle_
    rng = np.random.default_rng(1000 * F.f + seed)
    cal = compose((calib_tab or F.calib)['g4'], idle_, nb_, NSTEP, rng); tst = compose((test_tab or F.test)['g4'], idle_, nb_, NSTEP, rng)
    return cal, tst

def J(A, ERR, PW, lab, lam, kappa):
    lag = (lab >= 3) & (np.r_[0, A[:-1]] == 0)
    return float(ERR.mean() + kappa * lag.mean() + lam * PW.mean())

def tree_arrays(clf):
    t = clf.tree_; val = clf.classes_[t.value[:, 0, :].argmax(1)].astype(np.int64)
    return (t.children_left.astype(np.int64), t.children_right.astype(np.int64), np.maximum(t.feature, 0).astype(np.int64), t.threshold.astype(np.float64), val)

def distill(cal, tab, M, cost, al, ac, depth=6):
    r = run(0, cal, tab, M, cost, alphas=al, acts=ac, expert=(al, ac), record=True); X, y = [r[3]], [r[4]]
    clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=0).fit(X[0], y[0])
    for it in range(2):       # DAgger: relabel the states the student actually visits
        r = run(3, cal, tab, M, cost, tree=tree_arrays(clf), expert=(al, ac), record=True); X.append(r[3]); y.append(r[4])
        clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=0).fit(np.concatenate(X), np.concatenate(y))
    return clf

def solve_task(args):
    f, prof, lam, kappa, timeout = args; F = FOLDS[f]; en = Energy()
    cal, tst = streams(F, prof); est = estimate(cal[1], cal[0], F.calib); M = build(est, en, lam, kappa); cost = en.cost()
    al, ac, info = sarsop(M, GAMMA, timeout=timeout); qa, qc = qmdp(M, GAMMA)
    res = dict(f=f, prof=prof, lam=lam, kappa=kappa, sarsop_info=info)
    for name, kind, (a_, c_) in [('sarsop', 0, (al, ac)), ('qmdp', 0, (qa, qc)), ('oracle', 4, (qa, qc))]:
        r = run(kind, tst, F.test, M, cost, alphas=a_, acts=c_); res[name] = metrics(*r[:3], tst[1]); res[name]['J'] = J(*r[:3], tst[1], lam, kappa)
        if name == 'sarsop':
            act = tst[1] >= 3; res[name]['main_given_hard'] = float((r[0][tst[1] == 4] == 2).mean()); res[name]['main_given_easy'] = float((r[0][tst[1] == 3] == 2).mean())
    clf = distill(cal, F.calib, M, cost, al, ac); r = run(3, tst, F.test, M, cost, tree=tree_arrays(clf))
    res['tree'] = metrics(*r[:3], tst[1]); res['tree']['J'] = J(*r[:3], tst[1], lam, kappa); res['tree']['n_nodes'] = int(clf.tree_.node_count)
    rs = run(0, tst, F.test, M, cost, alphas=al, acts=ac); res['tree']['agree'] = float((rs[0] == r[0]).mean())
    return res

def baseline_task(args):
    f, prof = args; F = FOLDS[f]; en = Energy(); cal, tst = streams(F, prof); est = estimate(cal[1], cal[0], F.calib); M = build(est, en, 0.0); cost = en.cost()
    res = dict(f=f, prof=prof, rules=[], est=dict(Tg=est['Tg'].tolist(), e=est['e'].tolist(), OS=est['OS'].tolist(), OA=est['OA'].tolist(), pi=est['pi'].tolist()))
    for name, a in [('always_main', 2), ('always_local', 1)]:
        r = run(2, tst, F.test, M, cost, rule=(a, 0, 0, 0)); res[name] = metrics(*r[:3], tst[1])
    act = tst[1] >= 3; res['pruned'] = {}
    for k, e in F.test['ePr'].items():
        res['pruned'][k] = dict(power=k / 130 * en.n_ch * en.p_ch + en.p_static + en.p_dec + en.p_cmd, err_active=float(e[tst[0]][act].mean()), err_rest=float(e[tst[0]][tst[1] <= 1].mean()))
    for tw, ts, N, mode in itertools.product(range(1, 6), range(1, 5), [1, 2, 4, 8, 16, 32, 64], [1, 2]):
        r = run(1, tst, F.test, M, cost, rule=(tw, ts, N, mode)); m = metrics(*r[:3], tst[1]); m['rule'] = [tw, ts, N, mode]; res['rules'].append(m)
        rc = run(1, cal, F.calib, M, cost, rule=(tw, ts, N, mode)); mc = metrics(*rc[:3], cal[1]); m['cal_power'] = mc['power']; m['cal_err_active'] = mc['err_active']
    return res

def pomcp_task(args):
    f, prof, lam, nsims = args; F = FOLDS[f]; en = Energy(); cal, tst = streams(F, prof); est = estimate(cal[1], cal[0], F.calib); M = build(est, en, lam, 1.0)
    tst = (tst[0][:2000], tst[1][:2000]); V = mdp_q(M, GAMMA).max(1); t0 = time.time()
    r = simulate_pomcp(tst[0], tst[1], F.test['e0'], F.test['eL'], F.test['eM'], F.test['oS'], F.test['oA'], M['T'], M['O'], M['R'], M['b0'] / M['b0'].sum(), en.cost(), V, GAMMA, nsims, 8, 0.5, f)
    dt = time.time() - t0; res = dict(f=f, prof=prof, lam=lam, nsims=nsims, pomcp=metrics(*r, tst[1]), ms_per_step=1000 * dt / len(tst[0])); res['pomcp']['J'] = J(*r, tst[1], lam, 1.0)
    al, ac, info = sarsop(M, GAMMA, timeout=TO); qa, qc = qmdp(M, GAMMA)
    for name, (a_, c_) in [('sarsop', (al, ac)), ('qmdp', (qa, qc))]:
        rr = run(0, tst, F.test, M, en.cost(), alphas=a_, acts=c_); res[name] = metrics(*rr[:3], tst[1]); res[name]['J'] = J(*rr[:3], tst[1], lam, 1.0)
    return res

def monitor_task(args):
    f, n, lam = args; F = FOLDS[f]; ctab, ttab = F.monitor_variant(n); en = Energy(n_mon=n)
    cal, tst = streams(F, 'sparse', calib_tab=ctab, test_tab=ttab); est = estimate(cal[1], cal[0], ctab); M = build(est, en, lam, 1.0); cost = en.cost()
    al, ac, info = sarsop(M, GAMMA, timeout=TO); qa, qc = qmdp(M, GAMMA); res = dict(f=f, n=n, lam=lam, auc=float(ttab['auc_mon']), info=info)
    for name, (a_, c_) in [('sarsop', (al, ac)), ('qmdp', (qa, qc))]:
        r = run(0, tst, ttab, M, cost, alphas=a_, acts=c_); res[name] = metrics(*r[:3], tst[1]); res[name]['J'] = J(*r[:3], tst[1], lam, 1.0)
    return res

def misspec_task(args):
    f, idle_true, idle_hat, lam = args; F = FOLDS[f]; en = Energy(); cost = en.cost()
    cal_h, _ = streams(F, 'intermittent', idle=idle_hat); _, tst = streams(F, 'intermittent', idle=idle_true)
    est = estimate(cal_h[1], cal_h[0], F.calib); M = build(est, en, lam, 1.0); al, ac, info = sarsop(M, GAMMA, timeout=TO)
    r = run(0, tst, F.test, M, cost, alphas=al, acts=ac); m = metrics(*r[:3], tst[1]); m['J'] = J(*r[:3], tst[1], lam, 1.0)
    return dict(f=f, idle_true=idle_true, idle_hat=idle_hat, lam=lam, sarsop=m)

def drift_task(args):
    f, sigma, drop, lam = args; F = FOLDS[f]; en = Energy(); cost = en.cost()
    cal, tst = streams(F, 'intermittent'); est = estimate(cal[1], cal[0], F.calib); M = build(est, en, lam, 1.0); al, ac, info = sarsop(M, GAMMA, timeout=TO)
    ttab = F.test if (sigma == 0 and drop == 0) else F.drifted_test(sigma, drop, 7 + f)
    res = dict(f=f, sigma=sigma, drop=drop, lam=lam)
    r = run(0, tst, ttab, M, cost, alphas=al, acts=ac); res['sarsop'] = metrics(*r[:3], tst[1]); res['sarsop']['J'] = J(*r[:3], tst[1], lam, 1.0)
    for name, a in [('always_main', 2), ('always_local', 1)]:
        r = run(2, tst, ttab, M, cost, rule=(a, 0, 0, 0)); res[name] = metrics(*r[:3], tst[1]); res[name]['J'] = J(*r[:3], tst[1], lam, 1.0)
    return res

def energy_task(args):
    f, p_radio, p_ch, lam = args; F = FOLDS[f]; en = Energy(p_radio=p_radio, p_ch=p_ch); cost = en.cost()
    cal, tst = streams(F, 'intermittent'); est = estimate(cal[1], cal[0], F.calib); M = build(est, en, lam, 1.0); al, ac, info = sarsop(M, GAMMA, timeout=TO)
    res = dict(f=f, p_radio=p_radio, p_ch=p_ch, lam=lam, P=en.P.tolist())
    r = run(0, tst, F.test, M, cost, alphas=al, acts=ac); res['sarsop'] = metrics(*r[:3], tst[1])
    for name, a in [('always_main', 2), ('always_local', 1)]:
        r = run(2, tst, F.test, M, cost, rule=(a, 0, 0, 0)); res[name] = metrics(*r[:3], tst[1])
    return res

def init():
    global FOLDS; FOLDS = get_folds()

def runset(name, fn, tasks, procs=2):
    p = f'{OUT}/{name}.json'
    if os.path.exists(p): print(name, 'cached'); return
    t0 = time.time()
    with Pool(procs, initializer=init) as pool: res = pool.map(fn, tasks, chunksize=1)
    json.dump(res, open(p, 'w')); print(name, len(tasks), 'tasks', round(time.time() - t0), 's', flush=True)

if __name__ == '__main__':
    init(); which = sys.argv[1:] or ['all']
    R = lambda n: 'all' in which or n in which
    FR = range(NF)
    if R('baselines'): runset('baselines', baseline_task, [(f, p) for f in FR for p in PROFILES])
    if R('main'): runset('main', solve_task, [(f, p, l, k, TO) for f in FR for p in PROFILES for l in LAMS for k in KAPPAS])
    if R('pomcp'): runset('pomcp', pomcp_task, [(f, 'intermittent', l, n) for f in FR for l in [0.003, 0.03] for n in [100, 1000, 5000]])
    if R('monitor'): runset('monitor', monitor_task, [(f, n, 0.03) for f in FR for n in [1, 2, 8, 32]])
    if R('misspec'): runset('misspec', misspec_task, [(f, 5.0, ih, l) for f in FR for l in [0.003, 0.03] for ih in [1.0, 5.0, 30.0, 120.0]])
    if R('drift'): runset('drift', drift_task, [(f, s, d, l) for f in FR for l in [0.003, 0.03] for (s, d) in [(0, 0), (0.2, 0), (0.5, 0), (0, 0.2), (0.3, 0.2)]])
    if R('energy'): runset('energy', energy_task, [(f, pr, 0.010, l) for f in FR for pr in [1.0, 3.0, 17.0] for l in [0.003, 0.03, 0.3]])
