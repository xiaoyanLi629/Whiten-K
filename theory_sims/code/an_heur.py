# -*- coding: utf-8 -*-
"""an_heur.py: heuristic 'learnable share of the loss': PW-K should beat MSE when the K whitened directions (top-K PCs) carry a larger true predictable
fraction (M_K, from results_basis.json) than the MSE loss does (V = sum lam rho2 / sum lam).  Checked against the observed PW-K gains of the named worlds."""
import json
import sys

sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/code')
import numpy as np
from scipy.stats import spearmanr, pearsonr
import synlib as S
from mkjobs_worlds import W
from ana_lib import SIM

b = json.load(open(SIM + '/out/results_basis.json'))
e1 = json.load(open(SIM + '/out/results_E1.json'))
xs, ys, rows, agree = [], [], [], 0
for w in ['T', 'P', 'S0', 'S2', 'Sx']:
    cfg = S.get_cfg(**W[w]); st = S.build_struct(cfg)
    V = float((st['lam'] * st['rho2']).sum() / st['lam'].sum())
    for K in ['8', '16', '32', '64', '128']:
        M = b[w][K]['dir_r2']['pw']
        g = e1[w]['arms']['pw' + K]['gain_big']['mean']
        xs.append(M - V); ys.append(g)
        rows.append(dict(world=w, K=int(K), M_K=M, V=V, gain=g))
        agree += int(np.sign(M - V) == np.sign(g))
# out-of-sample check on the random-world ensemble (K = 32 and 128): M_K approximated by the mean predictability of the first K modes
from ana_lib import load_rows, index
idx9 = index(load_rows([SIM + '/out/E9_*.jsonl']))
ex, ey, erows, eagree = [], [], [], 0
for (tag, n, lr), cell in sorted(idx9.items()):
    if 'mse' not in cell or 0 not in cell['mse']:
        continue
    line = None
    for fn in ['jobs_main.txt', 'jobs_Tseeds.txt']:
        for l in open(SIM + '/code/' + fn):
            if '--tag %s ' % tag in l:
                line = l; break
        if line:
            break
    cfgd = json.loads(line.split("--cfg '")[1].split("' --seed")[0])
    st = S.build_struct(S.get_cfg(**cfgd))
    V = float((st['lam'] * st['rho2']).sum() / st['lam'].sum())
    for K in [32, 128]:
        arm = 'pw%d' % K
        if arm not in cell or 0 not in cell[arm]:
            continue
        M = float(st['rho2'][:K].mean())
        g = cell[arm][0]['sel']['big'] - cell['mse'][0]['sel']['big']
        ex.append(M - V); ey.append(g); erows.append(dict(world=tag, K=K, M_K=M, V=V, gain=g)); eagree += int(np.sign(M - V) == np.sign(g))
out = dict(cells=rows, ensemble_cells=erows, ensemble_sign_agreement='%d of %d' % (eagree, len(ex)),
           ensemble_spearman=float(spearmanr(ex, ey)[0]) if len(ex) > 3 else None, ensemble_pearson=float(pearsonr(ex, ey)[0]) if len(ex) > 3 else None, sign_agreement='%d of %d' % (agree, len(xs)), spearman=float(spearmanr(xs, ys)[0]), pearson=float(pearsonr(xs, ys)[0]))
json.dump(out, open(SIM + '/out/results_heuristic.json', 'w'), indent=1)
print('named worlds: sign agreement %s, Spearman %.2f, Pearson %.2f over %d (world, K) cells' % (out['sign_agreement'], out['spearman'], out['pearson'], len(xs)))
print('random-world ensemble (K=32,128): sign agreement %s, Spearman %s, Pearson %s' % (out['ensemble_sign_agreement'], out['ensemble_spearman'], out['ensemble_pearson']))
