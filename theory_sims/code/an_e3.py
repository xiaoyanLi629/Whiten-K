# -*- coding: utf-8 -*-
"""an_e3.py WORLD: dependence of the PW gain curve and of K* on the training-set size n and on the noise level (claim C3),
compared with the prediction  K* ~ number of modes whose predictability exceeds c * d / n  (and with an additive per-mode model)."""
import json
import sys

sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/code')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import synlib as S
from mkjobs_worlds import W
from ana_lib import SIM, load_rows, index, paired, summ, level, kstar, fmt

WN = sys.argv[1] if len(sys.argv) > 1 else 'J2'
PWK = [8, 16, 32, 64, 128, 256]
D = 384


def curves(cell, fam='pw', Ks=PWK):
    g, c = [], []
    for K in Ks:
        arm = '%s%d' % (fam, K)
        if arm not in cell:
            g.append(np.nan); c.append(np.nan); continue
        d, _ = paired(cell, arm, 'mse', 'big')
        s = summ(d)
        g.append(s['mean']); c.append(s['ci'])
    return np.array(g), np.array(c)


def additive_curve(rho_eff, n, f, Ks=PWK, r=150):
    """predicted PW gain curve of an additive model: every included direction k adds (rho_eff_k - f*D/n); directions beyond the planted rank add -f*D/n"""
    contrib = np.r_[rho_eff - f * D / n, np.full(max(Ks) - len(rho_eff), -f * D / n)]
    cs = np.cumsum(contrib)
    return np.array([cs[K - 1] for K in Ks])


def main():
    rows = load_rows([SIM + '/out/E3_%s_*.jsonl' % WN, SIM + '/out/E1_%s_*.jsonl' % WN, SIM + '/out/E4_%s_*.jsonl' % WN])
    idx = index(rows)
    cfg = S.get_cfg(**W[WN])
    st = S.build_struct(cfg)
    rho2 = st['rho2']
    res = {'world': WN, 'n': {}, 'noise': {}}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    ax = axs[0]
    print('=== world %s: gain of PW-K over MSE (mean over seeds, 95%% CI) by training-set size n' % WN)
    ks_by_n = {}
    for n, col in [(750, 'tab:purple'), (1500, 'tab:blue'), (3000, 'tab:green'), (6000, 'tab:orange')]:
        cell = idx.get(('E3_' + WN, n, 0.001)) if n != 3000 else idx.get(('E1_' + WN, 3000, 0.001))
        if not cell or 'mse' not in cell:
            continue
        g, c = curves(cell)
        if np.all(np.isnan(g)):
            continue
        ks = kstar(PWK, g)
        gs, cs = curves(cell, 'snr', [32, 128])
        res['n'][n] = {'gain': g.tolist(), 'ci': np.nan_to_num(c).tolist(), 'kstar_argmax': ks[0], 'kstar_parabola': ks[1], 'mse_big': level(cell, 'mse'), 'n_seeds': len(cell['mse']),
                       'snr32': gs[0], 'snr128': gs[1]}
        ks_by_n[n] = ks
        print('  n=%5d MSE r=%.4f seeds %d | PW gains %s | K*(argmax %d, parabola %.0f) | SNR-32 %+.4f SNR-128 %+.4f' % (
            n, level(cell, 'mse')['mean'], len(cell['mse']), ' '.join('%+.4f' % x for x in g), ks[0], ks[1], gs[0], gs[1]))
        ax.errorbar(PWK, g, yerr=np.nan_to_num(c), marker='o', capsize=2, color=col, label='n=%d' % n)
    ax.axhline(0, color='k', lw=0.6); ax.set_xscale('log', base=2); ax.set_xlabel('K (PW)'); ax.set_ylabel('gain over MSE')
    ax.set_title('world %s: PW gain vs K for several n (noise x1)' % WN, fontsize=9); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    # theory comparison: number of modes above c*d/n
    print('\n  predicted K_th(n) = #modes with rho2_eff > c*d/n  (d=%d); observed K* (parabola)' % D)
    for c_ in [0.05, 0.1, 0.25, 0.5, 1.0]:
        kth = {n: int((rho2 > c_ * D / n).sum()) for n in ks_by_n}
        print('   c=%-5s K_th %s | observed K* %s' % (c_, kth, {n: round(v[1]) for n, v in ks_by_n.items()}))
    res['K_th'] = {str(c_): {str(n): int((rho2 > c_ * D / n).sum()) for n in ks_by_n} for c_ in [0.05, 0.1, 0.25, 0.5, 1.0]}
    # noise scan at n = 3000
    ax = axs[1]
    print('\n=== noise scan (noise_mult scales the mode noise and the isotropic noise), n = 3000')
    for m, col in [(0.5, 'tab:cyan'), (1.0, 'tab:green'), (2.0, 'tab:red')]:
        cell = idx.get(('E1_' + WN, 3000, 0.001)) if m == 1.0 else idx.get(('E4_%s_m%g' % (WN, m), 3000, 0.001))
        if not cell or 'mse' not in cell:
            continue
        g, c = curves(cell)
        ks = kstar(PWK, g)
        res['noise'][m] = {'gain': g.tolist(), 'ci': np.nan_to_num(c).tolist(), 'kstar_argmax': ks[0], 'kstar_parabola': ks[1], 'mse_big': level(cell, 'mse'), 'n_seeds': len(cell['mse'])}
        print('  noise x%.1f MSE r=%.4f seeds %d | PW gains %s | K*(argmax %d, parabola %.0f)' % (m, level(cell, 'mse')['mean'], len(cell['mse']), ' '.join('%+.4f' % x for x in g), ks[0], ks[1]))
        ax.errorbar(PWK, g, yerr=np.nan_to_num(c), marker='o', capsize=2, color=col, label='noise x%g' % m)
    ax.axhline(0, color='k', lw=0.6); ax.set_xscale('log', base=2); ax.set_xlabel('K (PW)'); ax.set_title('world %s: PW gain vs K for three noise levels (n=3000)' % WN, fontsize=9)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    # additive-model test across all (n, noise) cells: fit f by least squares on scaled curves
    ax = axs[2]
    cells = [(('n', n), res['n'][n]) for n in res['n']] + [(('m', m), res['noise'][m]) for m in res['noise'] if m != 1.0]
    best = None
    for f in [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]:
        cor = []
        for (kind, val), r_ in cells:
            n_ = val if kind == 'n' else 3000
            mm = 1.0 if kind == 'n' else val
            reff = rho2 / (rho2 + mm * (1 - rho2))
            pred = additive_curve(reff, n_, f)
            obs = np.array(r_['gain'])
            ok = np.isfinite(obs)
            if ok.sum() >= 4 and pred[ok].std() > 0 and obs[ok].std() > 0:
                cor.append(np.corrcoef(pred[ok], obs[ok])[0, 1])
        if cor:
            print('  additive model f=%-5g: mean correlation of predicted and observed gain curves over %d cells = %.2f' % (f, len(cor), np.mean(cor)))
            if best is None or np.mean(cor) > best[1]:
                best = (f, float(np.mean(cor)))
    res['additive_best'] = best
    ax.axis('off')
    ax.text(0.0, 0.9, 'additive-model fit (see log)\nbest f = %s' % (best,), fontsize=9)
    plt.tight_layout()
    plt.savefig(SIM + '/figs/fig3_n_noise_%s.png' % WN, dpi=130)
    json.dump(res, open(SIM + '/out/results_E3_%s.json' % WN, 'w'), indent=1, default=float)
    print('saved fig3_n_noise_%s.png, results_E3_%s.json' % (WN, WN))


if __name__ == '__main__':
    main()
