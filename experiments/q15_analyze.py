# -*- coding: utf-8 -*-
"""q15_analyze.py (2026-11-30): analysis of q15, the block-wise rank-shuffle dose-response (pre-specification log, written before any q15 output existed).

Doses B = 1 (identity = the original task: the main runs q7 / q8), 4, 16, 64 (q15) and 128 (the full permutation of q14).  For each dataset and dose: the pooled score of mse and pwK (mean over the 40 cells
of the mean over seeds of the mean-over-outputs r, scored against the shuffled test target y_te that is stored with every shuffled output), the gain g_B(K) = pwK - mse, the change Delta_B(K) = g_B(K) - g_1(K),
all with percentile intervals of the same paired cluster bootstrap as the main analyses (one draw shared by cells, sources, arms, doses).  Pre-registered readings: D1 (Perturb-seq: g_B(128) increases
at every step B = 1, 4, 16, 64, 128 and the interval of Delta_B(128) is above 0 for B >= 16), D2 (Perturb-seq: the MSE score does not increase with B), D3 (THINGS: |Delta_B(32)| <= 0.003 for every B and g_B(128)
does not decrease with B), D4 (Perturb-seq: Spearman correlation of B and g_B(128) = +1).  Refuses to run when an output is missing or inconsistent.
usage: python3 -I q15_analyze.py OUT.json [--reps 10000]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nfrac_analyze import Scorer, perturb_setup, things_setup, DEV            # noqa: E402

P0 = '${PROJECT}/outputs'
KS = {'things': [8, 16, 32, 64, 128, 256], 'perturb': [8, 16, 32, 64, 128]}
DOSES = [1, 4, 16, 64, 128]


def dose_dir(ds, b):
    if b == 1:
        return P0 + ('/things/q7' if ds == 'things' else '/perturb/q8')
    if b == 128:
        return P0 + '/perturb/q14_main/' + ds
    return P0 + '/perturb/q15_b%d/%s' % (b, ds)


def per_seed_scores(sc, z, p):
    ps = z['pred_seed'].astype(np.float64)
    assert np.isfinite(ps).all(), p
    per_seed = np.stack([sc.mean_r(ps[s]) for s in range(ps.shape[0])])
    d = float(np.abs(per_seed[:, 0] - z['r_seed']).max())
    assert d < 2e-3, 'stored r_seed not reproduced: %s (%.2e)' % (p, d)
    return per_seed.mean(0)


def score_dataset(ds, CW, Y, C, units, sources, pat):
    arms = ['mse'] + ['pw%d' % K for K in KS[ds]]
    acc = {b: {a: {s: [] for s in sources} for a in arms} for b in DOSES}
    for src in sources:
        for unit in units:
            for f in range(5):
                idx0 = None
                scs = {}
                for b in DOSES:
                    y_ref = None
                    for arm in arms:
                        p = pat.replace('%s', dose_dir(ds, b)).format(src=src, unit=unit, f=f, arm=arm)
                        if not os.path.exists(p):
                            raise SystemExit('missing output %s' % p)
                        z = np.load(p)
                        if idx0 is None:
                            idx0 = z['test_idx']
                        assert np.array_equal(z['test_idx'], idx0), 'test rows differ: %s' % p
                        if b not in scs:
                            if b == 1:
                                scs[b] = Scorer(Y[unit][idx0], CW[:, C[unit][idx0]])
                            else:
                                cfg = json.loads(str(z['cfg']))
                                assert cfg.get('rank_shuffle') == 128 and (b == 128 and cfg.get('shuffle_block', 0) in (0, None) or cfg.get('shuffle_block') == b), 'wrong dose in %s: %s' % (p, cfg.get('shuffle_block'))
                                y_ref = z['y_te'].astype(np.float64)
                                scs[b] = Scorer(y_ref, CW[:, C[unit][idx0]])
                        elif b != 1:
                            assert np.array_equal(z['y_te'].astype(np.float64), y_ref), 'shuffled test target differs between arms: %s' % p
                        acc[b][arm][src].append(per_seed_scores(scs[b], z, p))
        print('  scored %s source %s' % (ds, src), flush=True)
    return {b: {a: np.mean([np.mean(acc[b][a][s], 0) for s in sources], 0) for a in arms} for b in DOSES}


def ci(x):
    return [float(v) for v in np.percentile(x[1:], [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--reps', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    print('device:', 'cuda' if DEV is not None else 'cpu', flush=True)
    res = {}
    for ds in ('perturb', 'things'):
        CW, Y, C, units, sources, _, pat = (things_setup if ds == 'things' else perturb_setup)(a.reps, a.seed)
        pooled = score_dataset(ds, CW, Y, C, units, sources, pat)
        r = dict(K=KS[ds], doses=DOSES, mse_score={str(b): float(pooled[b]['mse'][0]) for b in DOSES}, gain={}, delta={})
        for b in DOSES:
            r['gain'][str(b)] = {}
            r['delta'][str(b)] = {}
            for K in KS[ds]:
                g = pooled[b]['pw%d' % K] - pooled[b]['mse']
                g1 = pooled[1]['pw%d' % K] - pooled[1]['mse']
                r['gain'][str(b)][str(K)] = dict(g=float(g[0]), ci=ci(g), pct=float(100 * g[0] / pooled[b]['mse'][0]))
                d = g - g1
                r['delta'][str(b)][str(K)] = dict(d=float(d[0]), ci=ci(d))
        res[ds] = r
        print('\n===== %s =====' % ds)
        print(' MSE score by dose B: ' + '  '.join('B=%d %.4f' % (b, r['mse_score'][str(b)]) for b in DOSES))
        for K in KS[ds]:
            print(' g_B(K=%d): ' % K + '  '.join('B=%d %+.4f [%+.4f,%+.4f]' % (b, r['gain'][str(b)][str(K)]['g'], *r['gain'][str(b)][str(K)]['ci']) for b in DOSES))
        for K in (32, 128):
            print(' Delta_B(K=%d): ' % K + '  '.join('B=%d %+.4f [%+.4f,%+.4f]' % (b, r['delta'][str(b)][str(K)]['d'], *r['delta'][str(b)][str(K)]['ci']) for b in DOSES[1:]))
    pe, th = res['perturb'], res['things']
    g128 = [pe['gain'][str(b)]['128']['g'] for b in DOSES]
    mses = [pe['mse_score'][str(b)] for b in DOSES]
    d1 = all(g128[i + 1] > g128[i] for i in range(len(DOSES) - 1)) and all(pe['delta'][str(b)]['128']['ci'][0] > 0 for b in (16, 64, 128))
    d2 = all(mses[i + 1] <= mses[i] for i in range(len(DOSES) - 1))
    g32 = [th['gain'][str(b)]['32']['g'] for b in DOSES]
    t128 = [th['gain'][str(b)]['128']['g'] for b in DOSES]
    d3 = all(abs(th['delta'][str(b)]['32']['d']) <= 0.003 for b in DOSES[1:]) and all(t128[i + 1] >= t128[i] for i in range(len(DOSES) - 1))
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    sp = float(np.corrcoef(rk(DOSES), rk(g128))[0, 1])
    res['D'] = dict(D1=bool(d1), D2=bool(d2), D3=bool(d3), D4_spearman=sp, D4=bool(abs(sp - 1) < 1e-9), perturb_g128=g128, perturb_mse=mses, things_g32=g32, things_g128=t128)
    print('\nD1 %s | D2 %s | D3 %s | D4 Spearman(B, g_B(128)) = %+.3f -> %s' % (d1, d2, d3, sp, res['D']['D4']))
    json.dump(res, open(a.out, 'w'), indent=1)
    print('Q15_ANALYZE_DONE')


if __name__ == '__main__':
    main()
