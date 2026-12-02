# safety_sel.py (2026-11-30): EXPLORATORY post-hoc selection analysis on the stored outputs of q8 (Perturb-seq) and q7 (THINGS):
# if the loss (plain MSE or the whitened top-K loss with K in a candidate set that includes K = 128) is chosen per cell by the mean inner-validation r,
# what is the pooled test score relative to always using plain MSE?  Point estimates only (no bootstrap).  usage: python3 -I safety_sel.py OUT.json
import json, sys
import numpy as np
P0 = '${PROJECT}'
res = {}
def cells(ds):
    if ds == 'perturb':
        return [('perturb', '%s_%s_f%d' % (s, l, f), '%s/outputs/perturb/q8/%s_%s_f%d_{arm}.npz' % (P0, s, l, f)) for s in ('esm2', 'genept') for l in ('hepg2', 'jurkat', 'k562', 'rpe1') for f in range(5)]
    return [('things', '%s_sub-%s_f%d' % (s, u, f), '%s/outputs/things/q7/%s_sub-%s_f%d_{arm}.npz' % (P0, s, u, f)) for s in ('clipL', 'dinov2L') for u in ('01', '02', '03', '06') for f in range(5)]
for ds in ('perturb', 'things'):
    cs = cells(ds)
    Kset = [8, 16, 32, 64, 128]
    sc = {k: [] for k in ['mse', 'pw_cv4', 'pw_cv5', 'mse_or_pw5', 'pw128']}
    ks5, pick = [], []
    for _, tag, pat in cs:
        def load(arm):
            z = np.load(pat.format(arm=arm))
            return float(np.mean(z['r_seed'])), float(np.mean(z['inner_r']))
        a = {arm: load(arm) for arm in ['mse'] + ['pw%d' % k for k in Kset]}
        sc['mse'].append(a['mse'][0])
        sc['pw128'].append(a['pw128'][0])
        b4 = max(('pw%d' % k for k in Kset[:4]), key=lambda arm: (a[arm][1], -int(arm[2:])))
        b5 = max(('pw%d' % k for k in Kset), key=lambda arm: (a[arm][1], -int(arm[2:])))
        bm = max(['mse'] + ['pw%d' % k for k in Kset], key=lambda arm: (a[arm][1], 0 if arm == 'mse' else -int(arm[2:])))
        sc['pw_cv4'].append(a[b4][0]); sc['pw_cv5'].append(a[b5][0]); sc['mse_or_pw5'].append(a[bm][0])
        ks5.append(b5); pick.append(bm)
    out = {k: float(np.mean(v)) for k, v in sc.items()}
    out['diff_vs_mse'] = {k: out[k] - out['mse'] for k in sc if k != 'mse'}
    out['K_choice_pw_cv5'] = {k: ks5.count(k) for k in sorted(set(ks5))}
    out['choice_mse_or_pw5'] = {k: pick.count(k) for k in sorted(set(pick))}
    out['n_cells'] = len(cs)
    res[ds] = out
    print(ds, json.dumps(out, indent=1))
json.dump(res, open(sys.argv[1], 'w'), indent=1)
