# cell_gains.py (2026-11-30): per-cell headline scores (mean over seeds of the stored r_seed) of selected arms, for the Perturb-seq (q8) and
# THINGS (q7) runs, to relate cell-level gains to the training-data spectrum statistics.  usage: python3 -I cell_gains.py OUT.json
import json, os, sys
import numpy as np
P0 = '${PROJECT}'
out = {}
ARMS_P = ['mse', 'pw16', 'pw32', 'pw64', 'pw128', 'snr16', 'snr32', 'snr64']
ARMS_T = ['mse', 'pw16', 'pw32', 'pw64', 'pw128', 'snr16', 'snr32', 'snr128']
for line in ['hepg2', 'jurkat', 'k562', 'rpe1']:
    for f in range(5):
        for src in ('esm2', 'genept'):
            d = {}
            for arm in ARMS_P:
                z = np.load('%s/outputs/perturb/q8/%s_%s_f%d_%s.npz' % (P0, src, line, f, arm))
                d[arm] = float(np.mean(z['r_seed']))
            out['perturb|%s|%d|%s' % (line, f, src)] = d
for sub in ['01', '02', '03', '06']:
    for f in range(5):
        for src in ('clipL', 'dinov2L'):
            d = {}
            for arm in ARMS_T:
                z = np.load('%s/outputs/things/q7/%s_sub-%s_f%d_%s.npz' % (P0, src, sub, f, arm))
                d[arm] = float(np.mean(z['r_seed']))
            out['things|%s|%d|%s' % (sub, f, src)] = d
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print('CELL_GAINS_DONE', len(out))
