# -*- coding: utf-8 -*-
"""an_e9.py: ensemble of random worlds.  The sign and size of the whitening gain is regressed on the realised alignment between
mode variance and mode predictability:  V = sum(lam rho2)/sum(lam)  (variance-weighted mean predictability)  and  M = mean(rho2);
V/M > 1 means that high-variance modes are the more predictable ones (coupled), V/M < 1 that they are the less predictable ones."""
import json
import sys

sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/code')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import synlib as S
from mkjobs_worlds import W
from ana_lib import SIM, load_rows, index, paired, summ, level

rows = load_rows([SIM + '/out/E9_*.jsonl'])
idx = index(rows)
tags = sorted(set(k[0] for k in idx))
pts = []
for t in tags:
    cell = idx[(t, 3000, 0.001)]
    if 'mse' not in cell:
        continue
    cfg_row = next(iter(cell['mse'].values()))
    # reconstruct cfg from the job file
    cfgjson = None
    for fn in ['jobs_main.txt', 'jobs_Tseeds.txt']:
        for line in open(SIM + '/code/' + fn):
            if '--tag %s ' % t in line:
                cfgjson = line.split("--cfg '")[1].split("' --seed")[0]
                break
        if cfgjson:
            break
    cfg = S.get_cfg(**json.loads(cfgjson))
    st = S.build_struct(cfg)
    lam, rho2 = st['lam'], st['rho2']
    V = float((lam * rho2).sum() / lam.sum()); M = float(rho2.mean())
    rec = dict(tag=t, V=V, M=M, VM=V / M, top5=float(rho2[:5].mean()), alpha=cfg['alpha'], kc=cfg['rho_kc'], rj_s=cfg['rj_s'], mse=cell['mse'][0]['sel']['big'])
    for arm in ['pw32', 'pw128', 'snr32', 'snr128']:
        if arm in cell and 0 in cell[arm]:
            rec[arm] = cell[arm][0]['sel']['big'] - cell['mse'][0]['sel']['big']
    pts.append(rec)
pts.sort(key=lambda r: r['VM'])
print('%d random worlds' % len(pts))
print('%-8s %6s %6s %6s %6s | %7s | %8s %8s %8s %8s' % ('world', 'V', 'M', 'V/M', 'top5', 'MSE r', 'PW32', 'PW128', 'SNR32', 'SNR128'))
for r in pts:
    print('%-8s %6.3f %6.3f %6.2f %6.3f | %7.4f | %+8.4f %+8.4f %+8.4f %+8.4f' % (r['tag'], r['V'], r['M'], r['VM'], r['top5'], r['mse'], r.get('pw32', np.nan), r.get('pw128', np.nan), r.get('snr32', np.nan), r.get('snr128', np.nan)))
out = {'worlds': pts, 'fits': {}}
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ai, (xk, xl) in enumerate([('VM', 'V/M  (variance-weighted / plain mean predictability)'), ('top5', 'mean predictability rho2 of the five largest-variance modes')]):
    ax = axs[ai]
    x = np.array([r[xk] for r in pts])
    xx = np.log10(x) if xk == 'VM' else np.log10(np.maximum(x, 1e-3))
    for arm, col in [('pw32', 'tab:blue'), ('pw128', 'tab:cyan'), ('snr32', 'tab:red'), ('snr128', 'tab:orange')]:
        y = np.array([r.get(arm, np.nan) for r in pts])
        ok = np.isfinite(y)
        ax.scatter(x[ok], y[ok], color=col, label=arm, s=18)
        if ok.sum() >= 5:
            A = np.c_[xx[ok], np.ones(ok.sum())]
            b = np.linalg.lstsq(A, y[ok], rcond=None)[0]
            res = y[ok] - A @ b
            r2 = 1 - res.var() / y[ok].var()
            from scipy.stats import spearmanr
            sp = spearmanr(xx[ok], y[ok])[0]
            zero = -b[1] / b[0] if abs(b[0]) > 1e-9 else np.nan
            out['fits'][xk + '_' + arm] = dict(spearman=float(sp), slope_per_log10=float(b[0]), intercept=float(b[1]), r2=float(r2), x_at_zero_gain=float(10 ** zero) if xk == 'VM' and np.isfinite(zero) else (float(10 ** zero) if np.isfinite(zero) else None),
                                               n=int(ok.sum()), n_positive=int((y[ok] > 0).sum()))
            xs = np.linspace(xx[ok].min(), xx[ok].max(), 20)
            ax.plot(10 ** xs, b[0] * xs + b[1], color=col, lw=1)
            print('fit %s ~ log10(%s): slope %+.4f per decade, R2 %.2f, Spearman %.2f, zero crossing at %s = %.3g, positive in %d of %d worlds' % (
                arm, xk, b[0], r2, sp, xk, 10 ** zero if np.isfinite(zero) else np.nan, (y[ok] > 0).sum(), ok.sum()))
    ax.axhline(0, color='k', lw=0.6); ax.set_xscale('log'); ax.set_xlabel(xl, fontsize=8); ax.set_ylabel('gain over MSE (test r)'); ax.grid(alpha=0.3)
    if ai == 0:
        ax.axvline(1, color='gray', ls=':'); ax.legend(fontsize=8)
# named worlds from E1 (seed mean)
try:
    e1 = json.load(open(SIM + '/out/results_E1.json'))
    for w, mk in [('P', 'D'), ('S0', 's'), ('S2', '^'), ('Sx', 'v'), ('T', '*'), ('J2', 'P'), ('J3', 'X')]:
        cfg = S.get_cfg(**W[w]); st = S.build_struct(cfg)
        V = float((st['lam'] * st['rho2']).sum() / st['lam'].sum()); M = float(st['rho2'].mean())
        for arm, col in [('pw32', 'tab:blue'), ('snr32', 'tab:red')]:
            if w in e1 and arm in e1[w]['arms']:
                axs[0].scatter([V / M], [e1[w]['arms'][arm]['gain_big']['mean']], marker=mk, color=col, edgecolor='k', s=70, zorder=5)
        out.setdefault('named', {})[w] = dict(V=V, M=M, VM=V / M)
except Exception as e:
    print('named worlds not added:', e)
plt.tight_layout()
plt.savefig(SIM + '/figs/fig4_world_ensemble.png', dpi=130)
json.dump(out, open(SIM + '/out/results_E9.json', 'w'), indent=1, default=float)
print('saved fig4_world_ensemble.png, results_E9.json')
