"""Plain-style figures for the course paper (default matplotlib look, titled panels)."""
import json, pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paths import RESULTS, FIGURES
plt.style.use('default')
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.grid': True, 'grid.alpha': 0.3, 'legend.fontsize': 6, 'lines.linewidth': 1.2, 'lines.markersize': 3, 'savefig.dpi': 300})
SUP = dict(fontweight='bold', fontsize=8)
L = lambda n: json.load(open(RESULTS / f'{n}.json'))
def save(fig, name):
    fig.savefig(FIGURES / f'{name}.pdf', bbox_inches='tight'); fig.savefig(FIGURES / f'{name}.png', bbox_inches='tight'); plt.close(fig)

# ---------- Figure 1: accuracy-power frontier
B, Mn = L('baselines'), L('main'); lams = sorted({m['lam'] for m in Mn})
fig, axs = plt.subplots(1, 3, figsize=(5.4, 1.85), sharey=True)
for ax, (p, t) in zip(axs, [('native', 'Native replay (59% active)'), ('intermittent', 'Intermittent use (25% active)'), ('sparse', 'Sparse use (6% active)')]):
    bs = [b for b in B if b['prof'] == p]; nr = len(bs[0]['rules'])
    P = np.array([[b['rules'][i]['power'] for b in bs] for i in range(nr)]).mean(1); E = np.array([[b['rules'][i]['err_active'] for b in bs] for i in range(nr)]).mean(1)
    o = np.argsort(P); par = []; best = 9
    for i in o:
        if E[i] < best - 1e-5: best = E[i]; par.append(i)
    ax.plot(P[par], E[par], color='tab:green', marker='.', label='Threshold rule (best of 280)')
    for k, lab, st in [('qmdp', 'QMDP', dict(color='tab:orange', ls='--', marker='s', ms=3)), ('sarsop', 'SARSOP', dict(color='tab:blue', marker='o', ms=4)), ('oracle', 'Hindsight oracle', dict(color='gray', ls=':', marker='v', ms=3))]:
        x = [np.mean([m[k]['power'] for m in Mn if m['prof'] == p and m['lam'] == l]) for l in lams]; y = [np.mean([m[k]['err_active'] for m in Mn if m['prof'] == p and m['lam'] == l]) for l in lams]
        ax.plot(x, y, label=lab, **st)
    for k, lab in [('always_local', 'Always LOCAL'), ('always_main', 'Always MAIN')]:
        x, y = np.mean([b[k]['power'] for b in bs]), np.mean([b[k]['err_active'] for b in bs])
        ax.plot(x, y, 'k*', ms=6, label='Fixed mode' if k == 'always_local' else None); ax.annotate(lab.replace('Always ', ''), (x, y), xytext=(0, -9), textcoords='offset points', fontsize=5.5, ha='center')
    ax.set_xscale('log'); ax.set_title(t); ax.set_xlabel('Average power (mW)')
axs[0].set_ylabel('Active-control error'); axs[0].legend(loc='lower left', handlelength=1.5, borderpad=0.3, labelspacing=0.2, fontsize=5.5); axs[0].set_ylim(0.36, 0.72)
fig.suptitle('Accuracy-Power Frontier', **SUP); fig.tight_layout(pad=0.4); save(fig, 'plain_frontier')

# ---------- Figure 2: example episode
tr = pickle.load(open(RESULTS / 'trace.pkl', 'rb'))[0.003]['tr']; t = np.arange(len(tr['a'])) * 0.05
fig, axs = plt.subplots(2, 1, figsize=(4.3, 1.95), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 0.8]))
act = tr['lab'] >= 3; pa = tr['b'][:, 3] + tr['b'][:, 4]; pe = 1 - tr['b'][:, 0]
for ax in axs:
    ax.fill_between(t, 0, 1, where=act, transform=ax.get_xaxis_transform(), color='tab:purple', alpha=0.13, lw=0, step='mid')
axs[0].plot(t, pe, color='tab:orange', label='P(engaged)'); axs[0].plot(t, pa, color='tab:purple', label='P(active)'); axs[0].set_ylim(0, 1.05); axs[0].set_ylabel('Belief')
axs[0].legend(loc='upper left', ncol=2, handlelength=1.5, borderpad=0.3); axs[0].set_title('Belief (shading: user is moving)')
axs[1].step(t, tr['a'], where='mid', color='tab:blue', lw=1); axs[1].set_yticks([0, 1, 2]); axs[1].set_yticklabels(['SLEEP', 'LOCAL', 'MAIN']); axs[1].set_ylim(-0.3, 2.3); axs[1].set_title('Chosen mode'); axs[1].set_xlabel('Time (s)')
fig.suptitle('Example Episode under the SARSOP Policy', **SUP); fig.tight_layout(pad=0.4, h_pad=0.3); save(fig, 'plain_episode')

# ---------- Figure 3: value of information
V = L('voi'); fig, axs = plt.subplots(1, 2, figsize=(4.4, 1.6), sharey=False)
for ax, lam in zip(axs, ['0.003', '0.03']):
    for nmon, col in [('8', 'tab:blue'), ('1', 'tab:red')]:
        v = V[f'{nmon}_{lam}']; ps = np.array(v['ps']); mu = np.array(v['voi_mW']); sd = np.array(v['voi_sd'])
        ax.plot(ps, mu, color=col, label=f'VOI, {nmon}-unit monitor'); ax.fill_between(ps, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
    ax.plot(ps, V[f'8_{lam}']['look_cost_curve'], 'k--', label='Cost of one look')
    ax.axhline(0, color='gray', lw=0.8); ax.set_title(f'$\\lambda$ = {lam} per mW'); ax.set_xlabel('Belief user is engaged'); ax.set_ylabel('mW-equivalent')
axs[0].set_ylim(-4, 13); axs[1].set_ylim(-1.5, 3.5); axs[0].legend(loc='upper right', handlelength=1.5, borderpad=0.3, labelspacing=0.25)
fig.suptitle('Value of Information vs. Cost of Looking', **SUP); fig.tight_layout(pad=0.4); save(fig, 'plain_voi')
print('ok')
