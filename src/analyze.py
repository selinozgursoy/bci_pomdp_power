"""Summaries used by the paper and blog. Everything printed/saved here is computed from the experiment outputs."""
import json, numpy as np, pickle
from paths import RESULTS
OUT = str(RESULTS)
L = lambda n: json.load(open(f'{OUT}/{n}.json'))
PROFS = ['native', 'intermittent', 'sparse']

def min_power_at(points, budget):
    """cheapest operating point (power, err) with err <= budget; None if unreachable"""
    ok = [p for p, e in points if e <= budget]
    return min(ok) if ok else np.nan

def summary():
    B, Mn = L('baselines'), L('main'); S = {}; NF = len({b['f'] for b in B})
    for prof in PROFS:
        rows = {k: [] for k in ['always_main', 'always_local', 'rule', 'rule_cal', 'qmdp', 'sarsop', 'tree', 'oracle']}; S[prof] = {}
        for tol in (0.05,):
            for target in ('main', 'local'):
                acc = {k: [] for k in rows}
                for f in range(NF):
                    b = [x for x in B if x['f'] == f and x['prof'] == prof][0]
                    fixed = b['always_' + target]; budget = fixed['err_active'] * (1 + tol)
                    acc['always_main'].append(b['always_main']['power'] if b['always_main']['err_active'] <= budget else np.nan)
                    acc['always_local'].append(b['always_local']['power'] if b['always_local']['err_active'] <= budget else np.nan)
                    acc['rule'].append(min_power_at([(r['power'], r['err_active']) for r in b['rules']], budget))
                    # rule chosen on calibration data, evaluated on test
                    cb = [r for r in b['rules'] if r['cal_err_active'] <= [x for x in B if x['f'] == f and x['prof'] == prof][0]['always_' + target]['err_active'] * (1 + tol)]
                    acc['rule_cal'].append(min(cb, key=lambda r: r['cal_power'])['power'] if cb else np.nan)
                    for k in ('qmdp', 'sarsop', 'tree', 'oracle'):
                        acc[k].append(min_power_at([(m[k]['power'], m[k]['err_active']) for m in Mn if m['f'] == f and m['prof'] == prof], budget))
                S[prof][target] = {k: (float(np.nanmean(v)) if not np.all(np.isnan(v)) else None, float(np.nanstd(v)) if not np.all(np.isnan(v)) else None, int(np.sum(~np.isnan(v)))) for k, v in acc.items()}
                S[prof][target]['budget_err'] = float(np.mean([[x for x in B if x['f'] == f and x['prof'] == prof][0]['always_' + target]['err_active'] for f in range(NF)]))
                S[prof][target]['per_fold'] = {k: [None if np.isnan(x) else float(x) for x in v] for k, v in acc.items()}
    return S

if __name__ == '__main__':
    S = summary(); json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1)
    for prof in PROFS:
        for tg in ('main', 'local'):
            s = S[prof][tg]; print(prof, 'target=always-' + tg, 'err budget %.3f(+5%%)' % s['budget_err'], {k: (None if v[0] is None else round(v[0], 2), v[2]) for k, v in s.items() if k not in ('budget_err', 'per_fold', 'rule_cal')})
    Mn = L('main')
    for prof in PROFS:
        print(prof)
        for lam in sorted(set(m['lam'] for m in Mn)):
            ms = [m for m in Mn if m['prof'] == prof and m['lam'] == lam and m['kappa'] == 1.0]
            g = lambda k, q: np.mean([m[k][q] for m in ms])
            print('  lam %.4f  sarsop P %.2f eA %.3f J %.4f | qmdp J %.4f | tree P %.2f eA %.3f J %.4f agree %.3f | oracle P %.2f eA %.3f | MAIN|hard %.2f easy %.2f miss %.2f gap %.3f' % (lam, g('sarsop', 'power'), g('sarsop', 'err_active'), g('sarsop', 'J'), g('qmdp', 'J'), g('tree', 'power'), g('tree', 'err_active'), g('tree', 'J'), g('tree', 'agree'), g('oracle', 'power'), g('oracle', 'err_active'), g('sarsop', 'main_given_hard'), g('sarsop', 'main_given_easy'), g('sarsop', 'miss'), np.mean([m['sarsop_info'].get('gap', np.nan) for m in ms])))
