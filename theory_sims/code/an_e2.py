# -*- coding: utf-8 -*-
"""an_e2.py: pace of learning per true mode (conjectures C1, C2).  Uses the long low-learning-rate runs (lr 1e-4, 200 epochs, E2_*),
and the lr 1e-3 runs of E1 for a check.  mode_raw = correlation of the network's own output, projected on the true mode direction,
with the noise-free mode function F_k on 3200 held-out samples; mode_refit = same after the closed-form ridge readout."""
import json
import sys

sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/code')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import synlib as S
from mkjobs_worlds import W, STEEP
W = dict(W); W['EQ'] = dict(STEEP, rho_kind='const', rho_const=0.2, couple='coupled', alpha=1.0)
from ana_lib import SIM, load_rows, index

BLOCKS = [(0, 5), (5, 20), (20, 64), (64, 128)]
BL = ['1-5', '6-20', '21-64', '65-128']


def half_time(curve, ep, frac=0.5, min_peak=0.10):
    """first epoch (linear interpolation between eval epochs) at which the curve reaches frac * its own maximum; nan if the maximum is below min_peak"""
    pk = np.max(curve)
    if pk < min_peak:
        return np.nan
    thr = frac * pk
    for i in range(len(curve)):
        if curve[i] >= thr:
            if i == 0:
                return float(ep[0])
            x0, x1, y0, y1 = ep[i - 1], ep[i], curve[i - 1], curve[i]
            return float(x0 + (thr - y0) / (y1 - y0 + 1e-12) * (x1 - x0))
    return np.nan


def slope_fit(y, X, nboot=500, seed=0):
    """OLS of log t on [log lam, log rho2, 1] with bootstrap over modes"""
    ok = np.isfinite(y)
    y, X = y[ok], X[ok]
    A = np.c_[X, np.ones(len(y))]
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    rs = np.random.RandomState(seed)
    bs = []
    for _ in range(nboot):
        i = rs.randint(0, len(y), len(y))
        bs.append(np.linalg.lstsq(A[i], y[i], rcond=None)[0])
    bs = np.array(bs)
    return beta[:2], np.percentile(bs[:, :2], [2.5, 97.5], axis=0), int(ok.sum())


def main():
    rows = load_rows([SIM + '/out/E2_*.jsonl'])
    idx = index(rows)
    res = {}
    fig, axs = plt.subplots(2, 3, figsize=(15, 7))
    for wi, w in enumerate(['S0', 'T', 'EQ']):
        cell = idx.get(('E2_' + w, 3000, 1e-4))
        if not cell:
            continue
        cfg = S.get_cfg(**W[w])
        st = S.build_struct(cfg)
        lam, rho2 = st['lam'], st['rho2']
        res[w] = {}
        print('\n=== world %s (lr 1e-4, 200 epochs)' % w)
        for arm in ['mse', 'pw32', 'pw128', 'pw256', 'snr32', 'snr128']:
            if arm not in cell:
                continue
            seeds = sorted(cell[arm])
            ep = np.array(cell[arm][seeds[0]]['eval_epochs'])
            raw = np.mean([np.array(cell[arm][s]['mode_raw']) for s in seeds], 0)         # (E, r)
            rf = np.mean([np.array(cell[arm][s]['mode_refit']) for s in seeds], 0)
            sel = [cell[arm][s]['sel'] for s in seeds]
            ht = np.array([half_time(raw[:, k], ep) for k in range(raw.shape[1])])
            pk_ep = ep[np.argmax(raw, 0)]
            pk = raw.max(0)
            rec = {'sel_epoch': [x['epoch'] for x in sel], 'sel_big': [x['big'] for x in sel]}
            rec['half_time_by_block'] = [float(np.nanmedian(ht[a:b])) for a, b in BLOCKS]
            rec['peak_raw_by_block'] = [float(np.mean(pk[a:b])) for a, b in BLOCKS]
            rec['peak_epoch_by_block'] = [float(np.median(pk_ep[a:b])) for a, b in BLOCKS]
            rec['refit_at_epoch1_by_block'] = [float(np.mean(rf[0, a:b])) for a, b in BLOCKS]
            rec['refit_max_by_block'] = [float(np.mean(rf[:, a:b].max(0))) for a, b in BLOCKS]
            # regression of log half time on log lambda and log rho2 (modes that reach raw correlation 0.1)
            ok = np.isfinite(ht)
            if ok.sum() >= 8:
                y = np.log(ht)
                X = np.c_[np.log(lam), np.log(rho2)]
                b, ci, nm = slope_fit(y, X)
                rec['slope_loglam'] = [float(b[0]), float(ci[0, 0]), float(ci[1, 0])]
                rec['slope_logrho2'] = [float(b[1]), float(ci[0, 1]), float(ci[1, 1])]
                rec['n_modes_fit'] = nm
            res[w][arm] = rec
            print('  %-6s sel epochs %s | raw half-time by PC block %s | raw peak %s | refit(ep1) %s refit(max) %s | slopes lam %s rho2 %s (n modes %s)' % (
                arm, rec['sel_epoch'], np.round(rec['half_time_by_block'], 1).tolist(), np.round(rec['peak_raw_by_block'], 2).tolist(),
                np.round(rec['refit_at_epoch1_by_block'], 2).tolist(), np.round(rec['refit_max_by_block'], 2).tolist(),
                np.round(rec.get('slope_loglam', [np.nan]*3), 2).tolist(), np.round(rec.get('slope_logrho2', [np.nan]*3), 2).tolist(), rec.get('n_modes_fit')))
        # figure: mean raw correlation vs epoch by variance-rank block (row 0) and by true predictability group (row 1)
        groups = [('rho2>=0.2', rho2 >= 0.2), ('0.05-0.2', (rho2 >= 0.05) & (rho2 < 0.2)), ('0.01-0.05', (rho2 >= 0.01) & (rho2 < 0.05)), ('<0.01', rho2 < 0.01)]
        for rowi in (0, 1):
            ax = axs[rowi, wi]
            for arm, ls in [('mse', '-'), ('pw32', '--'), ('pw256', '-.'), ('snr32', ':')]:
                if arm not in cell:
                    continue
                seeds = sorted(cell[arm])
                ep = np.array(cell[arm][seeds[0]]['eval_epochs'])
                raw = np.mean([np.array(cell[arm][s_]['mode_raw']) for s_ in seeds], 0)
                if rowi == 0:
                    for (a, b), col in zip(BLOCKS, ['k', 'tab:blue', 'tab:orange', 'tab:green']):
                        ax.plot(ep, raw[:, a:b].mean(1), ls=ls, color=col, label=('PCs ' + BL[BLOCKS.index((a, b))]) if arm == 'mse' else None)
                else:
                    for (gl, msk), col in zip(groups, ['k', 'tab:blue', 'tab:orange', 'tab:green']):
                        if msk.sum() > 0:
                            ax.plot(ep, raw[:, msk].mean(1), ls=ls, color=col, label=('rho2 ' + gl + ' (%d modes)' % msk.sum()) if arm == 'mse' else None)
            ax.set_xscale('log'); ax.set_xlabel('epoch (lr 1e-4)'); ax.set_ylabel('raw output: corr with true mode'); ax.grid(alpha=0.3)
            ax.set_title('%s: by %s (solid MSE, dashed PW-32, dash-dot PW-256, dotted SNR-32)' % (w, 'variance rank' if rowi == 0 else 'true predictability'), fontsize=7)
            if wi == 0 or rowi == 1:
                ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(SIM + '/figs/fig2_pace.png', dpi=130)
    json.dump(res, open(SIM + '/out/results_E2.json', 'w'), indent=1)
    print('saved fig2_pace.png, results_E2.json')


if __name__ == '__main__':
    main()
