import json, numpy as np, pickle, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pipeline import get_folds
from paths import RESULTS, FIGURES
O = str(RESULTS) + '/'; FG = str(FIGURES) + '/'; L = lambda n: json.load(open(O + n + '.json'))
C = dict(sarsop='#2a78d6', qmdp='#eb6834', rule='#1baf7a', tree='#eda100', pomcp='#e87ba4', oracle='#6250d6', fixed='#0b0b0b', pruned='#52514e')
MC = ['#b9b8b1', '#2a78d6', '#eb6834']   # SLEEP, LOCAL, MAIN
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b',
                     'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'legend.frameon': False, 'figure.facecolor': 'white', 'savefig.dpi': 200, 'lines.linewidth': 2})
def save(fig, name): fig.savefig(FG + name + '.png', bbox_inches='tight'); fig.savefig(FG + name + '.pdf', bbox_inches='tight'); plt.close(fig)
def pareto(P, E):
    o = np.argsort(P); out = []; best = 9
    for i in o:
        if E[i] < best - 1e-5: best = E[i]; out.append(i)
    return out
B, Mn = L('baselines'), L('main'); NUM = {}
PROF = [('native', 'Native replay (59% active)'), ('intermittent', 'Intermittent use (25% active)'), ('sparse', 'Sparse use (6% active)')]
# ---- Fig 1 frontier
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
for a, (p, title) in zip(ax, PROF):
    bs = [b for b in B if b['prof'] == p]; nr = len(bs[0]['rules'])
    P = np.array([[b['rules'][i]['power'] for b in bs] for i in range(nr)]).mean(1); E = np.array([[b['rules'][i]['err_active'] for b in bs] for i in range(nr)]).mean(1)
    pi = pareto(P, E); a.plot(P[pi], E[pi], '-', color=C['rule'], marker='o', ms=3, lw=1.5, label='Threshold rule (Pareto set)')
    pk = sorted(bs[0]['pruned'], key=int); a.plot([np.mean([b['pruned'][k]['power'] for b in bs]) for k in pk], [np.mean([b['pruned'][k]['err_active'] for b in bs]) for k in pk], '--', color=C['pruned'], marker='s', ms=4, lw=1.2, label='Static pruning (always LOCAL)')
    lams = sorted(set(m['lam'] for m in Mn))
    for k, lab, mk in [('oracle', 'Hindsight oracle', 'v'), ('qmdp', 'QMDP', 'D'), ('tree', 'Distilled tree', '^'), ('sarsop', 'SARSOP', 'o')]:
        pts = np.array([[np.mean([m[k]['power'] for m in Mn if m['prof'] == p and m['lam'] == l]), np.mean([m[k]['err_active'] for m in Mn if m['prof'] == p and m['lam'] == l])] for l in lams])
        a.plot(pts[:, 0], pts[:, 1], '-' if k != 'oracle' else ':', color=C[k], marker=mk, ms=5 if k == 'sarsop' else 4, lw=2 if k == 'sarsop' else 1.3, label=lab, mec='white', mew=0.6)
        if k == 'sarsop':
            sdp = [np.std([m[k]['power'] for m in Mn if m['prof'] == p and m['lam'] == l]) for l in lams]; sde = [np.std([m[k]['err_active'] for m in Mn if m['prof'] == p and m['lam'] == l]) for l in lams]
            a.errorbar(pts[:, 0], pts[:, 1], xerr=sdp, yerr=sde, fmt='none', ecolor=C[k], elinewidth=0.8, capsize=0, alpha=0.6)
    for k, lab, off in [('always_local', 'Always LOCAL', (6, -11)), ('always_main', 'Always MAIN', (-64, -4))]:
        x, y = np.mean([b[k]['power'] for b in bs]), np.mean([b[k]['err_active'] for b in bs]); a.plot(x, y, '*', color=C['fixed'], ms=11, mec='white', mew=0.8, zorder=5); a.annotate(lab, (x, y), xytext=off, textcoords='offset points', fontsize=8)
    a.set_xscale('log'); a.set_title(title, fontsize=9.5, loc='left'); a.set_xlabel('Average implant power (mW, log scale)'); a.set_ylim(0.36, 0.76)
ax[0].set_ylabel('Active-control error\n(normalised squared velocity error)'); ax[2].legend(fontsize=7.5, loc='upper right')
save(fig, 'fig_frontier')
# ---- Fig 2 trace
tr = pickle.load(open(O + 'trace.pkl', 'rb'))[0.003]['tr']; n = len(tr['a']); t = np.arange(n) * 0.05
fig, ax = plt.subplots(4, 1, figsize=(9, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1.1, 1.3, 0.45]))
ax[0].plot(t, tr['spd'], color='#0b0b0b', lw=1.2, label='true finger speed'); ax[0].plot(t, tr['dec'], color=C['sarsop'], lw=1.2, label='decoded speed (active decoder)'); ax[0].set_ylabel('mm/s'); ax[0].legend(fontsize=7.5, ncol=2, loc='upper left')
ax[1].plot(t, tr['sS'], color='#52514e', lw=1); ax[1].set_ylabel('monitor score\n(8 units)')
bel = tr['b']; ax[2].stackplot(t, bel[:, 0], bel[:, 1], bel[:, 2], bel[:, 3] + bel[:, 4], colors=['#e6e5e0', '#b9b8b1', '#eda100', '#6250d6'], labels=['idle', 'pause', 'prep', 'active'], lw=0); ax[2].set_ylabel('belief'); ax[2].set_ylim(0, 1); ax[2].legend(fontsize=7.5, ncol=4, loc='upper left'); ax[2].grid(False)
truth = (tr['lab'] >= 3).astype(float); ax[2].plot(t, truth * 0.02 + 1.0, color='#0b0b0b', lw=0)
for a_ in range(3): ax[3].bar(t[tr['a'] == a_], 1, 0.05, color=MC[a_], lw=0, label=['SLEEP', 'LOCAL', 'MAIN'][a_])
ax[3].bar(t[tr['lab'] >= 3], 0.4, 0.05, bottom=1.1, color='#0b0b0b', lw=0, label='truly active')
NUM['trace_frac'] = [float((tr['a'] == k).mean()) for k in range(3)]; ax[3].set_yticks([]); ax[3].set_ylim(0, 1.5); ax[3].grid(False); ax[3].legend(fontsize=7.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.9)); ax[3].set_ylabel('mode'); ax[3].set_xlabel('time (s)')
save(fig, 'fig_trace')
# ---- Fig 3 what the data say: error by state/mode, cold start, detectability
folds = get_folds()[:len({b['f'] for b in B})]; fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
est = np.mean([np.array(b['est']['e']) for b in B if b['prof'] == 'intermittent'], 0); names = ['idle', 'pause', 'prep', 'active\n(easy)', 'active\n(hard)']; w = 0.26
for a_ in range(3): ax[0].bar(np.arange(5) + (a_ - 1) * (w + 0.02), est[:, a_, 0], w, color=MC[a_], label=['SLEEP (no output)', 'LOCAL (Wiener)', 'MAIN (GRU)'][a_])
ax[0].set_xticks(range(5)); ax[0].set_xticklabels(names, fontsize=8); ax[0].set_ylabel('mean error per bin'); ax[0].set_title('Decoding error by hidden state and mode', fontsize=9.5, loc='left'); ax[0].legend(fontsize=7.5); ax[0].grid(axis='x', visible=False)
ages = np.arange(1, 17); eL = np.mean([F.test['eL'][F.test['g'] == 2].mean(0) for F in folds], 0); eM = np.mean([F.test['eM'][F.test['g'] == 2].mean(0) for F in folds], 0)
ax[1].plot(ages * 50, eL, color=MC[1], marker='o', ms=3, label='LOCAL'); ax[1].plot(ages * 50, eM, color=MC[2], marker='o', ms=3, label='MAIN'); ax[1].set_xlabel('time since wake (ms)'); ax[1].set_ylabel('active-control error'); ax[1].set_title('Cold start after SLEEP', fontsize=9.5, loc='left'); ax[1].legend(fontsize=7.5)
OSm = np.mean([np.array(b['est']['OS']) for b in B if b['prof'] == 'intermittent'], 0)
for g, col, nm in [(0, '#b9b8b1', 'idle'), (2, '#eda100', 'prep'), (3, '#6250d6', 'active')]: ax[2].plot(range(1, 7), OSm[g], color=col, marker='o', ms=4, label=nm)
ax[2].set_xlabel('monitor score bin (asleep)'); ax[2].set_ylabel('P(observation | state)'); ax[2].set_title('What the 8-unit monitor can tell', fontsize=9.5, loc='left'); ax[2].legend(fontsize=7.5)
save(fig, 'fig_model'); NUM['cold'] = dict(eL=eL.tolist(), eM=eM.tolist()); NUM['est_e'] = est.tolist(); NUM['OS'] = OSm.tolist()
from decoders import r2
from sklearn.metrics import roc_auc_score
NUM['r2L'] = [float(r2(F.test['V'], F.test['PLw'])) for F in folds]; NUM['r2M'] = [float(r2(F.test['V'], F.test['PMw'])) for F in folds]
NUM['auc_all'] = [float(roc_auc_score(F.test['g'] == 2, F.test['sA'])) for F in folds]; NUM['auc_mon'] = [float(roc_auc_score(F.test['g'] == 2, F.test['sS'])) for F in folds]; NUM['conf_auc'] = [float(F.test['conf_auc']) for F in folds]
NUM['auc_prep'] = [float(roc_auc_score((F.test['g'] == 1)[F.test['g'] <= 1], F.test['sA'][F.test['g'] <= 1])) for F in folds]
# ---- Fig 4 stress tests
m = lambda rs, k, q: float(np.mean([r[k][q] for r in rs])); fig, ax = plt.subplots(1, 4, figsize=(12, 2.9))
R = L('monitor'); ns = [1, 2, 8, 32]
NUM['monitor'] = {n: dict(auc=float(np.mean([r['auc'] for r in R if r['n'] == n])), sarsop=m([r for r in R if r['n'] == n], 'sarsop', 'J'), qmdp=m([r for r in R if r['n'] == n], 'qmdp', 'J')) for n in ns}
V = json.load(open(O + 'voi.json')); NUM['voi'] = V
for key, col, nm in [('8_0.03', C['sarsop'], 'VOI, 8-unit monitor'), ('1_0.03', C['oracle'], 'VOI, 1-unit monitor')]:
    ps_, mu_, sd_ = np.array(V[key]['ps']), np.array(V[key]['voi_mW']), np.array(V[key]['voi_sd'])
    ax[0].plot(ps_, mu_, color=col, label=nm); ax[0].fill_between(ps_, mu_ - sd_, mu_ + sd_, color=col, alpha=0.15, lw=0)
ax[0].plot(V['8_0.03']['ps'], V['8_0.03']['look_cost_curve'], color='#0b0b0b', ls='--', lw=1.5, label='cost of one look')
ax[0].set_xlabel('belief that the user is engaged'); ax[0].set_ylabel('mW-equivalent'); ax[0].set_title('Value of information', fontsize=9.5, loc='left'); ax[0].legend(fontsize=7); ax[0].set_ylim(-1.5, 3.5); ax[0].axhline(0, color='#52514e', lw=0.8)
R = L('misspec'); ih = [1, 5, 30, 120]; Jm = [m([r for r in R if r['idle_hat'] == i], 'sarsop', 'J') for i in ih]
rel = np.array([[100 * (r['sarsop']['J'] / [q for q in R if q['f'] == r['f'] and q['idle_hat'] == 5.0][0]['sarsop']['J'] - 1) for r in R if r['idle_hat'] == i] for i in ih]); ax[1].errorbar(ih, rel.mean(1), yerr=rel.std(1), color=C['sarsop'], marker='o', capsize=3); NUM['misspec_rel'] = dict(zip(map(str, ih), zip(rel.mean(1).tolist(), rel.std(1).tolist()))); ax[1].axvline(5, color='#52514e', lw=1, ls=':'); ax[1].annotate('true value', (5, float(rel.mean(1).max())), xytext=(4, -2), textcoords='offset points', fontsize=7.5); ax[1].set_xscale('log'); ax[1].set_xlabel('assumed mean idle time (s)'); ax[1].set_ylabel('cost increase vs. correct model (%)'); ax[1].set_title('Wrong usage profile', fontsize=9.5, loc='left')
NUM['misspec'] = dict(zip(map(str, ih), Jm)); NUM['misspec_detail'] = {str(i): dict(power=m([r for r in R if r['idle_hat'] == i], 'sarsop', 'power'), err=m([r for r in R if r['idle_hat'] == i], 'sarsop', 'err_active')) for i in ih}
R = L('drift'); conds = [(0, 0), (0.2, 0), (0.5, 0), (0, 0.2), (0.3, 0.2)]; labs = ['none', 'gain\nσ=0.2', 'gain\nσ=0.5', '20%\nlost', 'σ=0.3 +\n20% lost']; x = np.arange(5); NUM['drift'] = {}
for k, col, nm, dx in [('sarsop', C['sarsop'], 'SARSOP', -0.27), ('always_local', '#52514e', 'Always LOCAL', 0), ('always_main', '#0b0b0b', 'Always MAIN', 0.27)]:
    v = [m([r for r in R if r['sigma'] == s and r['drop'] == d], k, 'err_active') for s, d in conds]; sdv = [float(np.std([r[k]['err_active'] for r in R if r['sigma'] == s and r['drop'] == d])) for s, d in conds]; ax[2].bar(x + dx, v, 0.25, color=col, label=nm, yerr=sdv, error_kw=dict(lw=0.8, capsize=1.5, ecolor='#52514e')); NUM['drift'][k] = dict(err=v, power=[m([r for r in R if r['sigma'] == s and r['drop'] == d], k, 'power') for s, d in conds])
ax[2].set_xticks(x); ax[2].set_xticklabels(labs, fontsize=7.5); ax[2].set_ylabel('active-control error'); ax[2].set_ylim(0.4, 0.8); ax[2].set_title('Simulated recording drift', fontsize=9.5, loc='left'); ax[2].legend(fontsize=7, ncol=3, loc='upper left', columnspacing=0.8, handlelength=1.2); ax[2].grid(axis='x', visible=False)
R = L('pomcp'); NUM['pomcp'] = {}
for lam, ls in [(0.003, '-'), (0.03, '--')]:
    v = [m([r for r in R if r['lam'] == lam and r['nsims'] == n], 'pomcp', 'J') for n in [100, 1000, 5000]]; s = m([r for r in R if r['lam'] == lam], 'sarsop', 'J')
    rs_ = [np.std([r['pomcp']['J'] / r['sarsop']['J'] for r in R if r['lam'] == lam and r['nsims'] == n]) for n in [100, 1000, 5000]]
    ax[3].errorbar([100, 1000, 5000], np.array(v) / s, yerr=rs_, ls=ls, color=C['pomcp'], marker='o', capsize=3, label=f'POMCP, λ={lam}'); NUM['pomcp'][str(lam)] = dict(pomcp=v, sarsop=s, qmdp=m([r for r in R if r['lam'] == lam], 'qmdp', 'J'), ms=[float(np.mean([r['ms_per_step'] for r in R if r['lam'] == lam and r['nsims'] == n])) for n in [100, 1000, 5000]])
ax[3].axhline(1, color=C['sarsop'], lw=1.5); ax[3].annotate('SARSOP', (100, 1), xytext=(0, 3), textcoords='offset points', fontsize=7.5); ax[3].set_xscale('log'); ax[3].set_xlabel('simulations per decision'); ax[3].set_ylabel('cost relative to SARSOP'); ax[3].set_title('Online planning (POMCP)', fontsize=9.5, loc='left'); ax[3].legend(fontsize=7.5); ax[3].set_ylim(0.95, 1.4)
fig.tight_layout(); save(fig, 'fig_stress')
# ---- Fig 5 mode share vs radio power
R = L('energy'); fig, ax = plt.subplots(1, 3, figsize=(9, 2.6), sharey=True); NUM['energy'] = {}
for a, lam in zip(ax, [0.003, 0.03, 0.3]):
    fr = np.array([np.mean([r['sarsop']['frac'] for r in R if r['p_radio'] == pr and r['lam'] == lam], 0) for pr in [1, 3, 17]]); bot = np.zeros(3)
    for k in range(3): a.bar(range(3), fr[:, k], 0.6, bottom=bot, color=MC[k], label=['SLEEP', 'LOCAL', 'MAIN'][k], edgecolor='white', lw=1.5); bot += fr[:, k]
    a.set_xticks(range(3)); a.set_xticklabels(['1 mW', '3 mW', '17 mW']); a.set_xlabel('MAIN radio power'); a.set_title(f'λ = {lam} per mW', fontsize=9.5, loc='left'); a.grid(False)
    for pr in [1, 3, 17]: NUM['energy'][f'{pr}_{lam}'] = dict(frac=np.mean([r['sarsop']['frac'] for r in R if r['p_radio'] == pr and r['lam'] == lam], 0).tolist(), power=m([r for r in R if r['p_radio'] == pr and r['lam'] == lam], 'sarsop', 'power'), err=m([r for r in R if r['p_radio'] == pr and r['lam'] == lam], 'sarsop', 'err_active'), main=m([r for r in R if r['p_radio'] == pr and r['lam'] == lam], 'always_main', 'power'))
ax[0].set_ylabel('share of time in mode'); ax[2].legend(fontsize=7.5, loc='center left', bbox_to_anchor=(1, 0.5)); save(fig, 'fig_energy')
# ---- tables of numbers
NUM['main'] = {p: {str(l): {k: dict(power=m([x for x in Mn if x['prof'] == p and x['lam'] == l], k, 'power'), err=m([x for x in Mn if x['prof'] == p and x['lam'] == l], k, 'err_active'), J=m([x for x in Mn if x['prof'] == p and x['lam'] == l], k, 'J'), miss=m([x for x in Mn if x['prof'] == p and x['lam'] == l], k, 'miss'), lat=m([x for x in Mn if x['prof'] == p and x['lam'] == l], k, 'latency_ms'), rest=m([x for x in Mn if x['prof'] == p and x['lam'] == l], k, 'err_rest')) for k in ['sarsop', 'qmdp', 'tree', 'oracle']} for l in sorted(set(x['lam'] for x in Mn))} for p, _ in PROF}
NUM['tree_nodes'] = float(np.mean([x['tree']['n_nodes'] for x in Mn])); NUM['tree_agree'] = float(np.mean([x['tree']['agree'] for x in Mn])); NUM['sarsop_alpha'] = float(np.mean([x['sarsop_info']['n_alpha'] for x in Mn]))
NUM['hard_easy'] = {str(l): [m([x for x in Mn if x['prof'] == 'intermittent' and x['lam'] == l], 'sarsop', 'main_given_hard'), m([x for x in Mn if x['prof'] == 'intermittent' and x['lam'] == l], 'sarsop', 'main_given_easy')] for l in [0.002, 0.003, 0.005]}
NUM['fixed'] = {p: {k: dict(power=m([b for b in B if b['prof'] == p], k, 'power'), err=m([b for b in B if b['prof'] == p], k, 'err_active'), rest=m([b for b in B if b['prof'] == p], k, 'err_rest')) for k in ['always_main', 'always_local']} for p, _ in PROF}
NUM['Tg'] = np.mean([np.array(b['est']['Tg']) for b in B if b['prof'] == 'intermittent'], 0).tolist()
json.dump(NUM, open(O + 'numbers.json', 'w'), indent=1)
print({k: np.round(v, 3).tolist() for k, v in NUM.items() if k in ('r2L', 'r2M', 'auc_all', 'auc_mon', 'conf_auc', 'auc_prep')}, NUM['tree_nodes'], NUM['tree_agree'], NUM['sarsop_alpha'], NUM['hard_easy'])
print(np.round(NUM['cold']['eL'][:5], 3), np.round(NUM['cold']['eM'], 3)); print(np.round(est[:, :, 0], 3))
