# lr_table.py (2026-11-30): pooled point-estimate scores (mean over cells of the mean over seeds of the stored r_seed) per run directory and source, for the learning-rate
# sensitivity figure.  Kcv: K in {8,16,32,64} (families pw and snr) chosen per cell by the mean inner-validation r (ties: smaller K).  usage: python3 -I lr_table.py OUT.json
import json, sys
import numpy as np
P0 = '${PROJECT}/outputs'
KS = (8, 16, 32, 64)
out = {}
def one(pattern, cells, arms_fixed):
    sc = {a: [] for a in arms_fixed + ['pw_cv', 'snr_cv']}
    for c in cells:
        v, inner = {}, {}
        for a in arms_fixed + ['snr%d' % k for k in KS] + ['pw%d' % k for k in KS]:
            if a in v:
                continue
            z = np.load(pattern.format(c=c, a=a))
            v[a], inner[a] = float(np.mean(z['r_seed'])), float(np.mean(z['inner_r']))
        for a in arms_fixed:
            sc[a].append(v[a])
        for fam in ('pw', 'snr'):
            kb = max(KS, key=lambda k: (inner['%s%d' % (fam, k)], -k))
            sc[fam + '_cv'].append(v['%s%d' % (fam, kb)])
    return {a: float(np.mean(x)) for a, x in sc.items()}
fixed = ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'snr16', 'snr32']
for d in ('q8', 'q8_alt', 'q8_alt_lo'):
    for src in ('esm2', 'genept'):
        cells = ['%s_%s_f%d' % (src, l, f) for l in ('hepg2', 'jurkat', 'k562', 'rpe1') for f in range(5)]
        out['perturb|%s|%s' % (d, src)] = one('%s/perturb/%s/{c}_{a}.npz' % (P0, d), cells, fixed)
fixed_t = ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'snr16', 'snr32', 'snr128']
for d in ('q7', 'q7_alt'):
    for src in ('clipL', 'dinov2L'):
        cells = ['%s_sub-%s_f%d' % (src, u, f) for u in ('01', '02', '03', '06') for f in range(5)]
        out['things|%s|%s' % (d, src)] = one('%s/things/%s/{c}_{a}.npz' % (P0, d), cells, fixed_t)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for k, v in out.items():
    print('%-28s ' % k + ' '.join('%s %.4f' % (a, v[a]) for a in ('mse', 'pw_cv', 'snr_cv', 'pw128')))
