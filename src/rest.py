"""Drift experiment. Runs in-process: the drifted tables are rebuilt from raw spikes, which is slow under a worker pool."""
import json, os, time
import experiments as E
E.init(); t0 = time.time(); NF = int(os.environ.get('NF', 4))
res = [E.drift_task((f, s, d, l)) for f in range(NF) for l in [0.003, 0.03] for (s, d) in [(0, 0), (0.2, 0), (0.5, 0), (0, 0.2), (0.3, 0.2)]]
json.dump(res, open(E.OUT + '/drift.json', 'w')); print('drift', len(res), 'tasks', round(time.time() - t0), 's')
