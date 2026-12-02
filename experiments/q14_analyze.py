# -*- coding: utf-8 -*-
"""q14_analyze.py (2026-11-30): analysis of q14, the rank-shuffle intervention (pre-specification log, written before any q14 output was analysed).

For THINGS and Perturb-seq: pooled scores (mean over the 40 cells of the mean over seeds of the mean-over-outputs r) of mse and pwK on the ORIGINAL task (outputs of q7 / q8) and on the
RANK-SHUFFLED task (outputs of q14, scored against the shuffled test target y_te stored with every output), the gains g_orig(K) = pwK - mse and g_shuf(K) = pwK - mse, the change
Delta(K) = g_shuf(K) - g_orig(K), and the same in percent of the plain-MSE score of the respective task, all with percentile intervals of the same paired cluster bootstrap as the main
analyses (one draw shared by cells, sources, arms and tasks).  Pre-registered readings: S1 (Perturb-seq: Delta(K) > 0 for K = 32, 64, 128 and the interval of Delta(128) above 0),
S2 (|Delta(128)| in percent of the MSE score smaller on THINGS than on Perturb-seq), S3 (if Delta(128) is not positive with an interval above 0 on either dataset, the alignment
explanation is not supported).  The change of the plain-MSE score caused by the shuffle is reported next to the gains.  Refuses to run when an output is missing or inconsistent.
usage: python3 -I q14_analyze.py OUT.json [--reps 10000]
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
SHUF_DIR = {'things': P0 + '/perturb/q14_main/things', 'perturb': P0 + '/perturb/q14_main/perturb'}
ORIG_DIR = {'things': P0 + '/things/q7', 'perturb': P0 + '/perturb/q8'}


def per_seed_scores(sc, z, p):
    ps = z['pred_seed'].astype(np.float64)
    assert np.isfinite(ps).all(), p
    per_seed = np.stack([sc.mean_r(ps[s]) for s in range(ps.shape[0])])
    d = float(np.abs(per_seed[:, 0] - z['r_seed']).max())
    assert d < 2e-3, 'stored r_seed not reproduced: %s (%.2e)' % (p, d)
    return per_seed.mean(0)


def score_dataset(ds, CW, Y, C, units, sources, pat):
    arms = ['mse'] + ['pw%d' % K for K in KS[ds]]
    acc = {'orig': {a: {s: [] for s in sources} for a in arms}, 'shuf': {a: {s: [] for s in sources} for a in arms}}
    for src in sources:
        for unit in units:
            for f in range(5):
                sc_o = sc_s = idx0 = y_ref = None
                for arm in arms:
                    po = pat.replace('%s', ORIG_DIR[ds]).format(src=src, unit=unit, f=f, arm=arm)
                    ps = pat.replace('%s', SHUF_DIR[ds]).format(src=src, unit=unit, f=f, arm=arm)
                    for p in (po, ps):
                        if not os.path.exists(p):
                            raise SystemExit('missing output %s' % p)
                    zo, zs = np.load(po), np.load(ps)
                    cfg = json.loads(str(zs['cfg']))
                    assert cfg.get('rank_shuffle') == 128, 'not a rank-shuffle output: %s' % ps
                    assert 'rank_shuffle' not in json.loads(str(zo['cfg'])) or json.loads(str(zo['cfg']))['rank_shuffle'] == 0, po
                    if idx0 is None:
                        idx0 = zo['test_idx']
                        y_ref = zs['y_te'].astype(np.float64)
                        assert y_ref.shape[0] == len(idx0) and np.isfinite(y_ref).all(), ps
                        sc_o = Scorer(Y[unit][idx0], CW[:, C[unit][idx0]])
                        sc_s = Scorer(y_ref, CW[:, C[unit][idx0]])
                    assert np.array_equal(zo['test_idx'], idx0) and np.array_equal(zs['test_idx'], idx0), 'test rows differ: %s' % ps
                    assert np.array_equal(zs['y_te'].astype(np.float64), y_ref), 'shuffled test target differs between arms: %s' % ps
                    acc['orig'][arm][src].append(per_seed_scores(sc_o, zo, po))
                    acc['shuf'][arm][src].append(per_seed_scores(sc_s, zs, ps))
        print('  scored %s source %s' % (ds, src), flush=True)
    pooled = {t: {a: np.mean([np.mean(acc[t][a][s], 0) for s in sources], 0) for a in arms} for t in acc}
    return pooled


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
    for ds in ('things', 'perturb'):
        CW, Y, C, units, sources, _, pat = (things_setup if ds == 'things' else perturb_setup)(a.reps, a.seed)
        pooled = score_dataset(ds, CW, Y, C, units, sources, pat)
        r = dict(K=KS[ds], mse_score={t: float(pooled[t]['mse'][0]) for t in pooled}, gain={'orig': {}, 'shuf': {}}, gain_pct={'orig': {}, 'shuf': {}}, delta={}, delta_pct={})
        d_mse = pooled['shuf']['mse'] - pooled['orig']['mse']
        r['mse_change_by_shuffle'] = dict(d=float(d_mse[0]), ci=ci(d_mse))
        for K in KS[ds]:
            g = {t: pooled[t]['pw%d' % K] - pooled[t]['mse'] for t in pooled}
            for t in g:
                r['gain'][t][str(K)] = dict(g=float(g[t][0]), ci=ci(g[t]))
                pct = 100 * g[t] / pooled[t]['mse']
                r['gain_pct'][t][str(K)] = dict(g=float(pct[0]), ci=ci(pct))
            d = g['shuf'] - g['orig']
            dp = 100 * g['shuf'] / pooled['shuf']['mse'] - 100 * g['orig'] / pooled['orig']['mse']
            r['delta'][str(K)] = dict(d=float(d[0]), ci=ci(d), positive=bool(ci(d)[0] > 0))
            r['delta_pct'][str(K)] = dict(d=float(dp[0]), ci=ci(dp))
        res[ds] = r
        print('\n===== %s =====' % ds)
        print(' plain-MSE score: original %.4f, shuffled %.4f (change %+.4f [%+.4f, %+.4f])' % (r['mse_score']['orig'], r['mse_score']['shuf'], r['mse_change_by_shuffle']['d'], *r['mse_change_by_shuffle']['ci']))
        for t in ('orig', 'shuf'):
            print(' gain pwK - mse (%s): ' % t + '  '.join('K%d %+.4f [%+.4f,%+.4f] (%+.1f%%)' % (K, r['gain'][t][str(K)]['g'], *r['gain'][t][str(K)]['ci'], r['gain_pct'][t][str(K)]['g']) for K in KS[ds]))
        print(' Delta(K) = g_shuf - g_orig: ' + '  '.join('K%d %+.4f [%+.4f,%+.4f]%s' % (K, r['delta'][str(K)]['d'], *r['delta'][str(K)]['ci'], '+' if r['delta'][str(K)]['positive'] else '') for K in KS[ds]))
        print(' Delta(K) in percent of the MSE score: ' + '  '.join('K%d %+.2f [%+.2f,%+.2f]' % (K, r['delta_pct'][str(K)]['d'], *r['delta_pct'][str(K)]['ci']) for K in KS[ds]))
    pe, th = res['perturb'], res['things']
    s1 = all(pe['delta'][str(K)]['d'] > 0 for K in (32, 64, 128)) and pe['delta']['128']['ci'][0] > 0
    s2 = abs(th['delta_pct']['128']['d']) < abs(pe['delta_pct']['128']['d'])
    s3 = not (pe['delta']['128']['positive'] or th['delta']['128']['positive'])
    res['S'] = dict(S1_perturb_delta_positive_K32_64_128_and_K128_interval_above_0=bool(s1), S2_things_abs_delta128_pct_smaller=bool(s2), S3_alignment_not_supported=bool(s3))
    print('\nS1 %s | S2 %s | S3 (alignment explanation not supported) %s' % (s1, s2, s3))
    json.dump(res, open(a.out, 'w'), indent=1)
    print('Q14_ANALYZE_DONE')


if __name__ == '__main__':
    main()
