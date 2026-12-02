# -*- coding: utf-8 -*-
"""q13_analyze.py (2026-11-30): analysis of q13, the whitened-output arms woK (pre-specification log, written before any q13 output was analysed).

Per dataset and setting: pooled scores (mean over cells of the mean over seeds of the mean-over-outputs r) of mse, pwK (from the main / alternative-learning-rate runs of q7, q7_alt, q8,
q8_alt, q8_alt_lo) and woK (q13), the gains pwK - mse and woK - mse, the paired difference woK - pwK, all with percentile intervals of the same cluster bootstrap as the main analyses
(one draw shared by cells, sources, arms and settings).  Pre-registered readings: W1 (large-K harm smaller for wo: Perturb-seq wo64 - pw64 > 0; THINGS g(128) - g(32) less negative for wo than
for pw), W2 (learning-rate robustness: the range of the pooled score over the learning rates of the sources whose rate changed, mean over K >= 16, not larger for wo than for pw), W3 (best-K
gains equivalent: |woK - pwK| inside the margin, THINGS 0.002, Perturb-seq 0.0033, for every K >= 16).  Refuses to run when an output is missing.
Settings: THINGS main, alt; Perturb-seq main, alt (GenePT at 1e-3, ESM2 as main), lo (both at 1e-4).
usage: python3 -I q13_analyze.py OUT.json [--reps 10000]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nfrac_analyze import Scorer, perturb_setup, things_setup, DEV            # noqa: E402

P0 = '${PROJECT}/outputs'
KS = {'things': [8, 16, 32, 64, 128], 'perturb': [8, 16, 32, 64]}
MARGIN = {'things': 0.002, 'perturb': 0.0033}


def dirs(ds, setting, src):
    """(directory of the mse / pw arms, directory of the wo arms) for a dataset, setting and source; None when the setting does not exist for this source"""
    if ds == 'things':
        return {'main': (P0 + '/things/q7', P0 + '/perturb/q13_main/things'), 'alt': (P0 + '/things/q7_alt', P0 + '/perturb/q13_alt/things')}[setting]
    if setting == 'main' or (setting == 'alt' and src == 'esm2'):
        return P0 + '/perturb/q8', P0 + '/perturb/q13_main/perturb'
    if setting == 'alt':
        return P0 + '/perturb/q8_alt', P0 + '/perturb/q13_alt/perturb'
    return P0 + '/perturb/q8_alt_lo', P0 + '/perturb/q13_lo/perturb'


def score_setting(ds, setting, CW, Y, C, units, sources, pat):
    """per source: pooled bootstrap arrays (reps+1,) of mean-over-cells scores for mse, pwK, woK"""
    arms = ['mse'] + ['pw%d' % K for K in KS[ds]] + ['wo%d' % K for K in KS[ds]]
    per_src = {}
    for src in sources:
        dpw, dwo = dirs(ds, setting, src)
        acc = {a: [] for a in arms}
        for unit in units:
            for f in range(5):
                sc, idx0 = None, None
                for arm in arms:
                    p = (pat % (dwo if arm.startswith('wo') else dpw)).format(src=src, unit=unit, f=f, arm=arm)
                    if os.environ.get('Q13_TEST') and arm.startswith('wo'):          # smoke test of the code path only: woK is replaced by pwK of the main run
                        p = (pat % dpw).format(src=src, unit=unit, f=f, arm='pw' + arm[2:])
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
                    assert float(np.abs(per_seed[:, 0] - z['r_seed']).max()) < 2e-3, p
                    acc[arm].append(per_seed.mean(0))
        per_src[src] = {a: np.mean(v, 0) for a, v in acc.items()}
        print('  scored %s %s source %s' % (ds, setting, src), flush=True)
    return per_src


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
        settings = ['main', 'alt'] if ds == 'things' else ['main', 'alt', 'lo']
        S = {st: score_setting(ds, st, CW, Y, C, units, sources, pat) for st in settings}
        r = dict(K=KS[ds], settings={})
        for st in settings:
            pooled = {arm: np.mean([S[st][src][arm] for src in sources], 0) for arm in S[st][sources[0]]}      # equal weight per source (20 cells each)
            rr = dict(score={arm: float(v[0]) for arm, v in pooled.items()}, gain_pw={}, gain_wo={}, wo_minus_pw={})
            for K in KS[ds]:
                g1, g2, d = pooled['pw%d' % K] - pooled['mse'], pooled['wo%d' % K] - pooled['mse'], pooled['wo%d' % K] - pooled['pw%d' % K]
                rr['gain_pw'][str(K)] = dict(g=float(g1[0]), ci=ci(g1))
                rr['gain_wo'][str(K)] = dict(g=float(g2[0]), ci=ci(g2))
                rr['wo_minus_pw'][str(K)] = dict(d=float(d[0]), ci=ci(d), within_margin=bool(abs(d[0]) <= MARGIN[ds] and ci(d)[0] >= -MARGIN[ds] and ci(d)[1] <= MARGIN[ds]))
            r['settings'][st] = rr
        # W1
        main_ = r['settings']['main']
        if ds == 'perturb':
            r['W1'] = dict(wo64_minus_pw64=main_['wo_minus_pw']['64'], holds=bool(main_['wo_minus_pw']['64']['d'] > 0))
        else:
            slope = {}
            for fam, key in (('pw', 'gain_pw'), ('wo', 'gain_wo')):
                slope[fam] = main_[key]['128']['g'] - main_[key]['32']['g']
            r['W1'] = dict(g128_minus_g32=slope, holds=bool(slope['wo'] > slope['pw']))
        # W2: range of the pooled score over the learning rates of the sources whose rate changed
        rng = {}
        for fam in ('pw', 'wo'):
            vals = []
            for K in [k for k in KS[ds] if k >= 16]:
                if ds == 'things':
                    sc = [np.mean([S[st][src]['%s%d' % (fam, K)][0] for src in sources]) for st in ('main', 'alt')]
                else:
                    sc = [S[st]['genept']['%s%d' % (fam, K)][0] for st in ('lo', 'main', 'alt')]
                vals.append(max(sc) - min(sc))
            rng[fam] = float(np.mean(vals))
        r['W2'] = dict(mean_range_over_lr=rng, holds=bool(rng['wo'] <= rng['pw']))
        # W3
        r['W3'] = {st: {str(K): r['settings'][st]['wo_minus_pw'][str(K)]['within_margin'] for K in KS[ds] if K >= 16} for st in settings}
        res[ds] = r
        print('\n===== %s =====' % ds)
        for st in settings:
            rr = r['settings'][st]
            print(' setting %s: mse %.4f' % (st, rr['score']['mse']))
            print('   gain pw  : ' + '  '.join('K%d %+.4f [%+.4f,%+.4f]' % (K, rr['gain_pw'][str(K)]['g'], *rr['gain_pw'][str(K)]['ci']) for K in KS[ds]))
            print('   gain wo  : ' + '  '.join('K%d %+.4f [%+.4f,%+.4f]' % (K, rr['gain_wo'][str(K)]['g'], *rr['gain_wo'][str(K)]['ci']) for K in KS[ds]))
            print('   wo - pw  : ' + '  '.join('K%d %+.4f [%+.4f,%+.4f]%s' % (K, rr['wo_minus_pw'][str(K)]['d'], *rr['wo_minus_pw'][str(K)]['ci'], '*' if rr['wo_minus_pw'][str(K)]['within_margin'] else '') for K in KS[ds]))
        print(' W1 %s | W2 %s | W3 (within margin, K >= 16) %s' % (r['W1'], r['W2'], r['W3']))
    json.dump(res, open(a.out, 'w'), indent=1)
    print('Q13_ANALYZE_DONE')


if __name__ == '__main__':
    main()
