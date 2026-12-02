# -*- coding: utf-8 -*-
"""q12_analyze.py (2026-11-30): analysis of q12, Perturb-seq with an extended epoch grid (pre-specification log).

Settings: (main) learning rates of the main run (ESM2 1e-3, GenePT 3e-4): capped run q8 (epochs <= 100) versus extended run q12_main (epochs <= 400);
          (lo)   both sources at 1e-4: capped run q8_alt_lo versus extended run q12_lo.
For every setting and both caps: the pooled score (mean over the 40 cells of the mean over seeds of the mean-over-genes r) of mse, pw8, ..., pw128 and of pw_cv
(K in {8, 16, 32, 64} chosen per cell by the mean inner-validation r, ties: the smaller K), the gains pw_K - mse and pw_cv - mse with percentile intervals of the same
cluster bootstrap as the main analysis (one draw shared by everything), the share of (cell, seed) runs whose selected epoch is the largest of the grid, and the paired
effect of extending the grid (extended minus capped) for every arm.  Refuses to run when a cell or an arm is missing.
usage: python3 -I q12_analyze.py OUT.json [--reps 10000]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nfrac_analyze import Scorer, perturb_setup, DEV            # noqa: E402

P0 = '${PROJECT}'
ARMS = ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128']
KCV = (8, 16, 32, 64)
SETTINGS = {'main': ('%s/outputs/perturb/q8' % P0, '%s/outputs/perturb/q12_main/perturb' % P0, 100, 400),
            'lo': ('%s/outputs/perturb/q8_alt_lo' % P0, '%s/outputs/perturb/q12_lo/perturb' % P0, 100, 400)}


if os.environ.get('Q12_TEST'):                 # smoke test of the code path only: the extended runs are replaced by the capped runs
    SETTINGS = {k: (v[0], v[0], v[2], v[2]) for k, v in SETTINGS.items()}


def pooled_for(dirpath, CW, Y, C, units, sources, cap):
    """returns pooled bootstrap arrays per arm (incl. pw_cv), the K choices, and the share of runs at the grid cap"""
    cells = []
    for src in sources:
        for unit in units:
            for f in range(5):
                cells.append((src, unit, f))
    per_arm = {a: [] for a in ARMS + ['pw_cv']}
    kch, at_cap, n_runs = [], {a: 0 for a in ARMS}, {a: 0 for a in ARMS}
    for src, unit, f in cells:
        sc, idx0 = None, None
        cell_boot, cell_inner = {}, {}
        for arm in ARMS:
            p = '%s/%s_%s_f%d_%s.npz' % (dirpath, src, unit, f, arm)
            if not os.path.exists(p):
                raise SystemExit('missing output %s' % p)
            z = np.load(p)
            if idx0 is None:
                idx0 = z['test_idx']
                sc = Scorer(Y[unit][idx0], CW[:, C[unit][idx0]])
            assert np.array_equal(z['test_idx'], idx0)
            ps = z['pred_seed'].astype(np.float64)
            assert np.isfinite(ps).all()
            per_seed = np.stack([sc.mean_r(ps[s]) for s in range(ps.shape[0])])
            assert float(np.abs(per_seed[:, 0] - z['r_seed']).max()) < 1e-4, p
            cell_boot[arm] = per_seed.mean(0)
            cell_inner[arm] = float(np.mean(z['inner_r']))
            be = z['best_epoch']
            at_cap[arm] += int((be == cap).sum())
            n_runs[arm] += len(be)
            per_arm[arm].append(cell_boot[arm])
        kb = max(KCV, key=lambda k: (cell_inner['pw%d' % k], -k))
        kch.append(kb)
        per_arm['pw_cv'].append(cell_boot['pw%d' % kb])
    pooled = {a: np.mean(v, 0) for a, v in per_arm.items()}
    share = {a: at_cap[a] / n_runs[a] for a in ARMS}
    return pooled, {str(k): kch.count(k) for k in KCV}, share


def pct(x):
    return [float(v) for v in np.percentile(x[1:], [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--reps', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    print('device:', 'cuda' if DEV is not None else 'cpu', flush=True)
    CW, Y, C, units, sources, _, _ = perturb_setup(a.reps, a.seed)
    res = {}
    for name, (cap_dir, ext_dir, cap_ep, ext_ep) in SETTINGS.items():
        P = {}
        info = {}
        for tag, d, cap in (('cap', cap_dir, cap_ep), ('ext', ext_dir, ext_ep)):
            P[tag], kch, share = pooled_for(d, CW, Y, C, units, sources, cap)
            info[tag] = dict(kcv_choices=kch, share_at_cap=share, score={arm: float(P[tag][arm][0]) for arm in P[tag]})
        r = dict(info=info, gain={}, ext_effect={})
        for tag in ('cap', 'ext'):
            r['gain'][tag] = {}
            for arm in ARMS[1:] + ['pw_cv']:
                g = P[tag][arm] - P[tag]['mse']
                r['gain'][tag][arm] = dict(g=float(g[0]), ci=pct(g))
        for arm in ARMS + ['pw_cv']:
            d = P['ext'][arm] - P['cap'][arm]
            r['ext_effect'][arm] = dict(d=float(d[0]), ci=pct(d))
        res[name] = r
        print('\n===== setting %s (cap %d vs extended %d) =====' % (name, cap_ep, ext_ep))
        for tag in ('cap', 'ext'):
            print(' %s: pooled score ' % tag + ' '.join('%s %.4f' % (arm, info[tag]['score'][arm]) for arm in ARMS + ['pw_cv']))
            print('     share of runs at the grid cap: ' + ' '.join('%s %.0f%%' % (arm, 100 * info[tag]['share_at_cap'][arm]) for arm in ARMS) + ' | Kcv choices %s' % info[tag]['kcv_choices'])
            print('     gain over mse: ' + '  '.join('%s %+.4f [%+.4f,%+.4f]' % (arm, r['gain'][tag][arm]['g'], *r['gain'][tag][arm]['ci']) for arm in ARMS[1:] + ['pw_cv']))
        print(' effect of extending the grid (ext - cap): ' + '  '.join('%s %+.4f [%+.4f,%+.4f]' % (arm, r['ext_effect'][arm]['d'], *r['ext_effect'][arm]['ci']) for arm in ARMS + ['pw_cv']))
        pc = r['gain']['ext']['pw_cv']
        print(' predictions: (a) share of pw16..pw64 runs at the new cap < 50%%: %s | (b) pw128 gain still negative with interval below 0: %s | (c) pw_cv gain >= -0.0010 (lo setting): %s' % (
            all(info['ext']['share_at_cap'][x] < 0.5 for x in ('pw16', 'pw32', 'pw64')), r['gain']['ext']['pw128']['ci'][1] < 0, pc['g'] >= -0.0010))
    json.dump(res, open(a.out, 'w'), indent=1)
    print('Q12_ANALYZE_DONE')


if __name__ == '__main__':
    main()
