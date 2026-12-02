# -*- coding: utf-8 -*-
"""nfrac_analyze.py (2026-11-30): analysis of q10, the training-set-size experiment (pre-specification log).

For each dataset (THINGS, Perturb-seq) and each training fraction f in {0.25, 0.5, 1}: the pooled score of every arm (mean over the 40 cells of the
mean over the 3 seeds of the mean-over-outputs Pearson r on the test fold), the gain g_f(K) = score(pw_K) - score(mse), its percentile interval
under the SAME cluster bootstrap draws as the main analyses (the unit is the test concept for THINGS and the embedding cluster for Perturb-seq,
resampled within the outer fold, one draw shared by all cells, sources, arms, seeds and fractions), K*(f) = argmax_K g_f(K), the bootstrap
distribution of K*(f), and the paired differences g_1(K) - g_f(K).  The f = 1 scores are the stored main runs (q7 for THINGS, q8 for Perturb-seq).
The pre-registered predictions are evaluated at the end (Q1: K*(0.25) <= K*(0.5) <= K*(1); Q2: g_0.25(K) <= g_0.5(K) <= g_1(K) for the largest K;
Q3: the gains of pw8 and pw16 are not significantly negative at any f).  Refuses to run when a cell or an arm is missing.
Extension of 2026-11-30 12:15 (written before any q10 output was analysed; pre-specification log): the arms of q10b (a finer K grid: THINGS pw24, pw48, pw96; Perturb-seq pw12, pw24, pw48; directories
q10b_f25 / q10b_f50 / q10b_f100) are merged when present; K* is also fitted by a parabola in log2 K (3 to 5 grid points around the maximum, one fit per bootstrap replicate); the added
predictions Q1' (K*(0.5)/K*(1): coverage explanation 0.6-1.0 versus noise-floor explanation <= 0.5), Q2' (gains of pw8 and pw16 do not fall when the fraction falls), Q3' (the post-peak decline
becomes steeper when the fraction falls) are evaluated at the end.
usage: python3 -I nfrac_analyze.py OUT.json [--reps 10000] [--no-extra]
"""
import argparse
import glob
import json
import os
import re

import numpy as np

try:
    import torch
    DEV = torch.device('cuda') if torch.cuda.is_available() else None
except Exception:               # noqa
    torch, DEV = None, None

P0 = '${PROJECT}'
FRACS = [('f25', 0.25), ('f50', 0.5), ('f100', 1.0)]
ARMS = {'perturb': ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128'], 'things': ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'pw256']}
EXTRA = {'perturb': ['pw12', 'pw24', 'pw48'], 'things': ['pw24', 'pw48', 'pw96']}     # q10b
LINES = ['hepg2', 'jurkat', 'k562', 'rpe1']
SUBS = ['01', '02', '03', '06']


class Scorer:
    """weighted per-output Pearson r for one cell (same code as in perturb_analyze.py / things_analyze.py)"""

    def __init__(self, Y, W):
        self.gpu = DEV is not None
        if self.gpu:
            self.W = torch.tensor(W, dtype=torch.float32, device=DEV)
            self.Y = torch.tensor(Y - Y.mean(0), dtype=torch.float32, device=DEV)
            self.Sw = self.W.sum(1, keepdim=True)
            self.my = (self.W @ self.Y) / self.Sw
            self.syy = (self.W @ (self.Y * self.Y)) / self.Sw - self.my ** 2
        else:
            self.W, self.Y = W, Y - Y.mean(0)
            self.Sw = W.sum(1, keepdims=True)
            self.my = (W @ self.Y) / self.Sw
            self.syy = (W @ (self.Y * self.Y)) / self.Sw - self.my ** 2

    def mean_r(self, P):
        if self.gpu:
            Pt = torch.tensor(P - P.mean(0), dtype=torch.float32, device=DEV)
            mx = (self.W @ Pt) / self.Sw
            sxx = (self.W @ (Pt * Pt)) / self.Sw - mx ** 2
            sxy = (self.W @ (Pt * self.Y)) / self.Sw - mx * self.my
            return (sxy / torch.sqrt(torch.clamp(sxx * self.syy, min=1e-24))).mean(1).double().cpu().numpy()
        Pc = P - P.mean(0)
        mx = (self.W @ Pc) / self.Sw
        sxx = (self.W @ (Pc * Pc)) / self.Sw - mx ** 2
        sxy = (self.W @ (Pc * self.Y)) / self.Sw - mx * self.my
        return (sxy / np.sqrt(np.maximum(sxx * self.syy, 1e-24))).mean(1)


def perturb_setup(reps, seed):
    prep = P0 + '/external_data/perturb4/prep'
    rows = [l.rstrip('\n').split('\t') for l in open(prep + '/universe.tsv')][1:]
    cluster_of, fold_of = {r[0]: int(r[2]) for r in rows}, {r[0]: int(r[3]) for r in rows}
    uc = sorted(set(cluster_of.values()))
    assert uc == list(range(len(uc)))
    cfold = np.zeros(len(uc), int)
    for g, c in cluster_of.items():
        cfold[c] = fold_of[g]
    rng = np.random.RandomState(seed)
    CW = np.ones((reps + 1, len(uc)))
    for b in range(1, reps + 1):
        for f in range(5):
            members = np.where(cfold == f)[0]
            pick = rng.choice(members, size=len(members), replace=True)
            CW[b, members] = np.bincount(pick, minlength=len(uc))[members]
    Y, C = {}, {}
    for l in LINES:
        z = np.load('%s/%s_Y.npz' % (prep, l))
        Y[l] = z['delta'].astype(np.float64)
        C[l] = np.array([cluster_of[g] for g in z['ids'].tolist()])
    units, sources = LINES, ['esm2', 'genept']
    main_dir = P0 + '/outputs/perturb/q8'
    pat = '%s/{src}_{unit}_f{f}_{arm}.npz'
    return CW, Y, C, units, sources, main_dir, pat


def things_setup(reps, seed):
    parc = P0 + '/external_data/things_parc'
    D = {}
    for s in SUBS:
        z = np.load('%s/sub-%s_things_schaefer1000.npz' % (parc, s))
        D[s] = (z['names'].tolist(), z['Y'].astype(np.float64))
    common = sorted(set.intersection(*[set(D[s][0]) for s in SUBS]))
    Y = {}
    for s in SUBS:
        ix = {n: i for i, n in enumerate(D[s][0])}
        Y[s] = D[s][1][[ix[n] for n in common]]
    concepts = np.array([re.sub(r'_\d+[a-z]$', '', n) for n in common])
    uc = np.array(sorted(set(concepts)))
    perm = np.random.RandomState(0).permutation(len(uc))
    f_of = {c: i % 5 for i, c in enumerate(uc[perm])}
    fold = np.array([f_of[c] for c in concepts])
    cidx = {c: i for i, c in enumerate(uc)}
    cimg = np.array([cidx[c] for c in concepts])
    cfold = np.zeros(len(uc), int)
    for i, c in enumerate(concepts):
        cfold[cidx[c]] = fold[i]
    rng = np.random.RandomState(seed)
    CW = np.ones((reps + 1, len(uc)))
    for b in range(1, reps + 1):
        for f in range(5):
            members = np.where(cfold == f)[0]
            pick = rng.choice(members, size=len(members), replace=True)
            CW[b, members] = np.bincount(pick, minlength=len(uc))[members]
    C = {s: cimg for s in SUBS}
    main_dir = P0 + '/outputs/things/q7'
    pat = '%s/{src}_sub-{unit}_f{f}_{arm}.npz'
    return CW, Y, C, SUBS, ['clipL', 'dinov2L'], main_dir, pat


def dir_for(ds, tag, main_dir, extra=False):
    if os.environ.get('NFRAC_TEST'):                 # smoke test of the code path only: every fraction is mapped to the main run
        return main_dir
    if extra:                                        # q10b arms, all three fractions
        return '%s/outputs/perturb/q10b_%s/%s' % (P0, tag, ds)
    return main_dir if tag == 'f100' else '%s/outputs/perturb/q10_%s/%s' % (P0, tag, ds)


def score_dataset(ds, reps, seed, use_extra):
    CW, Y, C, units, sources, main_dir, pat = (perturb_setup if ds == 'perturb' else things_setup)(reps, seed)
    arms = ARMS[ds] + (EXTRA[ds] if use_extra else [])
    P = {tag: {a: [] for a in arms} for tag, _ in FRACS}          # pooled over cells later
    PS = {tag: {a: [] for a in arms} for tag, _ in FRACS}         # per seed
    n_cells = 0
    for src in sources:
        for unit in units:
            for f in range(5):
                n_cells += 1
                sc = None
                for tag, _ in FRACS:
                    for arm in arms:
                        p = (pat % dir_for(ds, tag, main_dir, extra=arm in EXTRA[ds])).format(src=src, unit=unit, f=f, arm=arm)
                        if not os.path.exists(p):
                            raise SystemExit('missing output %s' % p)
                        z = np.load(p)
                        idx = z['test_idx']
                        if sc is None:
                            idx0 = idx
                            sc = Scorer(Y[unit][idx0], CW[:, C[unit][idx0]])
                        assert np.array_equal(idx, idx0), 'test rows differ between runs: %s' % p
                        ps = z['pred_seed'].astype(np.float64)
                        assert np.isfinite(ps).all()
                        per_seed = np.stack([sc.mean_r(ps[s]) for s in range(ps.shape[0])])
                        d_int = float(np.abs(per_seed[:, 0] - z['r_seed']).max())
                        assert d_int < 2e-3, 'stored predictions do not reproduce r_seed: %s (%.2e)' % (p, d_int)
                        P[tag][arm].append(per_seed.mean(0))
                        PS[tag][arm].append(per_seed)
        print('  scored %s source %s' % (ds, src), flush=True)
    pooled = {tag: {a: np.mean(P[tag][a], 0) for a in arms} for tag, _ in FRACS}
    return pooled, n_cells


def parabola_kstar(Ks, G):
    """K* per bootstrap replicate from a parabola in log2 K fitted to 3-5 grid points around the maximum of the gain.  G: (nK, B).  Returns (B,) array of K*."""
    x = np.log2(np.array(Ks, float))
    nK = len(Ks)
    out = np.empty(G.shape[1])
    i0s = np.argmax(G, axis=0)
    for b in range(G.shape[1]):
        i0 = int(i0s[b])
        lo, hi = max(0, i0 - 2), min(nK, i0 + 3)
        if hi - lo < 3:                                   # at the border: keep three points
            lo, hi = (0, 3) if i0 < 2 else (nK - 3, nK)
        c2, c1, c0 = np.polyfit(x[lo:hi], G[lo:hi, b], 2)
        xs = -c1 / (2 * c2) if c2 < 0 else x[i0]
        out[b] = 2 ** float(np.clip(xs, x[0], x[-1]))
    return out


def decline_slope(Ks, G):
    """slope of the gain against log2 K from the maximum to the largest K (one value per replicate; 0 when the maximum is the last point)"""
    x = np.log2(np.array(Ks, float))
    out = np.zeros(G.shape[1])
    i0s = np.argmax(G, axis=0)
    for b in range(G.shape[1]):
        i0 = int(i0s[b])
        if len(Ks) - i0 >= 2:
            out[b] = np.polyfit(x[i0:], G[i0:, b], 1)[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--reps', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-extra', action='store_true', help='do not merge the q10b arms')
    a = ap.parse_args()
    use_extra = not a.no_extra
    print('device:', 'cuda' if DEV is not None else 'cpu', 'extra arms (q10b):', use_extra, flush=True)
    result = {}
    for ds in ('perturb', 'things'):
        pooled, n_cells = score_dataset(ds, a.reps, a.seed, use_extra)
        Ks_main = [int(x[2:]) for x in ARMS[ds] if x != 'mse']
        Ks = sorted(Ks_main + ([int(x[2:]) for x in EXTRA[ds]] if use_extra else []))
        res = dict(n_cells=n_cells, reps=a.reps, K=Ks, K_main=Ks_main, score={}, gain={}, kstar={}, kstar_parabola={}, diff_vs_f100={}, decline_slope={})
        G, GM = {}, {}
        for tag, frac in FRACS:
            res['score'][tag] = {arm: float(pooled[tag][arm][0]) for arm in pooled[tag]}
            res['gain'][tag] = {}
            G[tag] = np.stack([pooled[tag]['pw%d' % K] - pooled[tag]['mse'] for K in Ks])            # (nK, reps+1), full grid
            GM[tag] = np.stack([pooled[tag]['pw%d' % K] - pooled[tag]['mse'] for K in Ks_main])      # original arms only (original Q1-Q3)
            for i, K in enumerate(Ks):
                lo, hi = np.percentile(G[tag][i, 1:], [2.5, 97.5])
                res['gain'][tag][str(K)] = dict(g=float(G[tag][i, 0]), ci=[float(lo), float(hi)])
            kb = np.argmax(G[tag], axis=0)
            res['kstar'][tag] = dict(point=Ks[int(kb[0])], boot={str(K): float((kb[1:] == i).mean()) for i, K in enumerate(Ks)})
            kp = parabola_kstar(Ks, G[tag])
            res['kstar_parabola'][tag] = dict(point=float(kp[0]), ci=[float(v) for v in np.percentile(kp[1:], [5, 95])], ci95=[float(v) for v in np.percentile(kp[1:], [2.5, 97.5])])
            sl = decline_slope(Ks, G[tag])
            res['decline_slope'][tag] = dict(point=float(sl[0]), ci=[float(v) for v in np.percentile(sl[1:], [2.5, 97.5])])
            res.setdefault('_kp', {})[tag] = kp
            res.setdefault('_sl', {})[tag] = sl
        kp, sl = res.pop('_kp'), res.pop('_sl')
        for tag in ('f25', 'f50'):
            res['diff_vs_f100'][tag] = {}
            for i, K in enumerate(Ks):
                d = G['f100'][i] - G[tag][i]
                lo, hi = np.percentile(d[1:], [2.5, 97.5])
                res['diff_vs_f100'][tag][str(K)] = dict(d=float(d[0]), ci=[float(lo), float(hi)])
        # original pre-registered predictions (pre-specification log), on the original arms
        kM = {t: Ks_main[int(np.argmax(GM[t][:, 0]))] for t in ('f25', 'f50', 'f100')}
        res['Q1_kstar_nondecreasing'] = bool(kM['f25'] <= kM['f50'] <= kM['f100'])
        bigK = [K for K in Ks_main if K >= (64 if ds == 'perturb' else 128)]
        res['Q2_bigK_monotone'] = {str(K): bool(res['gain']['f25'][str(K)]['g'] <= res['gain']['f50'][str(K)]['g'] <= res['gain']['f100'][str(K)]['g']) for K in bigK}
        res['Q2_paired_f100_minus_f25_ci_lower_gt0'] = {str(K): bool(res['diff_vs_f100']['f25'][str(K)]['ci'][0] > 0) for K in bigK}
        res['Q3_small_K_not_sig_negative'] = {t: {str(K): bool(res['gain'][t][str(K)]['ci'][1] >= 0) for K in (8, 16)} for t in ('f25', 'f50', 'f100')}
        # added predictions (pre-specification log)
        ratio = kp['f50'] / kp['f100']
        res['Q1p_ratio_f50_over_f100'] = dict(point=float(ratio[0]), ci90=[float(v) for v in np.percentile(ratio[1:], [5, 95])], share_le_0p5=float((ratio[1:] <= 0.5).mean()),
                                              share_in_0p6_1p0=float(((ratio[1:] >= 0.6) & (ratio[1:] <= 1.0)).mean()))
        r25 = kp['f25'] / kp['f100']
        res['Q1p_ratio_f25_over_f100'] = dict(point=float(r25[0]), ci90=[float(v) for v in np.percentile(r25[1:], [5, 95])])
        res['Q2p_small_K_gain_change_f25_minus_f100'] = {str(K): dict(d=-res['diff_vs_f100']['f25'][str(K)]['d'], ci=[-res['diff_vs_f100']['f25'][str(K)]['ci'][1], -res['diff_vs_f100']['f25'][str(K)]['ci'][0]],
                                                                   nonneg=bool(-res['diff_vs_f100']['f25'][str(K)]['d'] >= 0)) for K in (8, 16)}
        a25, a50, a100 = np.abs(sl['f25']), np.abs(sl['f50']), np.abs(sl['f100'])
        res['Q3p_decline_steeper_when_f_falls'] = dict(point=bool(a25[0] >= a50[0] >= a100[0]), share_replicates=float(((a25[1:] >= a50[1:]) & (a50[1:] >= a100[1:])).mean()))
        result[ds] = res
        print('\n===== %s: %d cells =====' % (ds, n_cells))
        print('pooled score (mean over cells and seeds):')
        for tag, frac in FRACS:
            print('  f=%.2f  mse %.4f | ' % (frac, res['score'][tag]['mse']) + ' '.join('pw%d %.4f' % (K, res['score'][tag]['pw%d' % K]) for K in Ks))
        print('gain pw_K - mse  [95%% interval]:')
        for tag, frac in FRACS:
            print('  f=%.2f  ' % frac + '  '.join('K%d %+.4f [%+.4f,%+.4f]' % (K, res['gain'][tag][str(K)]['g'], *res['gain'][tag][str(K)]['ci']) for K in Ks))
        print('K* (argmax; parabola fit with 90%% interval): ' + ', '.join('f=%.2f -> %d; %.1f [%.1f, %.1f]' % (frac, res['kstar'][t]['point'], res['kstar_parabola'][t]['point'], *res['kstar_parabola'][t]['ci']) for t, frac in FRACS))
        print('post-peak slope of the gain per doubling of K: ' + ', '.join('f=%.2f %.4f [%.4f, %.4f]' % (frac, res['decline_slope'][t]['point'], *res['decline_slope'][t]['ci']) for t, frac in FRACS))
        print('paired g(f=1) - g(f) [95%% interval]:')
        for tag in ('f25', 'f50'):
            print('  vs %s  ' % tag + '  '.join('K%d %+.4f [%+.4f,%+.4f]' % (K, res['diff_vs_f100'][tag][str(K)]['d'], *res['diff_vs_f100'][tag][str(K)]['ci']) for K in Ks))
        print('Q1 (original arms) K* non-decreasing in f: %s | Q2 gain monotone at large K: %s | paired f1-f.25 lower bound > 0: %s | Q3 small-K gains not significantly negative: %s' % (
            res['Q1_kstar_nondecreasing'], res['Q2_bigK_monotone'], res['Q2_paired_f100_minus_f25_ci_lower_gt0'], res['Q3_small_K_not_sig_negative']))
        print("Q1' K*(0.5)/K*(1) = %.2f (90%% interval [%.2f, %.2f]); share of replicates <= 0.5: %.2f; in [0.6, 1.0]: %.2f | K*(0.25)/K*(1) = %.2f [%.2f, %.2f]" % (
            res['Q1p_ratio_f50_over_f100']['point'], *res['Q1p_ratio_f50_over_f100']['ci90'], res['Q1p_ratio_f50_over_f100']['share_le_0p5'], res['Q1p_ratio_f50_over_f100']['share_in_0p6_1p0'],
            res['Q1p_ratio_f25_over_f100']['point'], *res['Q1p_ratio_f25_over_f100']['ci90']))
        print("Q2' change of the gain of pw8 / pw16 from f=1 to f=0.25: %s | Q3' |post-peak slope| steeper as f falls: %s" % (
            {k: '%+.4f [%+.4f, %+.4f] %s' % (v['d'], *v['ci'], 'non-negative' if v['nonneg'] else 'NEGATIVE') for k, v in res['Q2p_small_K_gain_change_f25_minus_f100'].items()}, res['Q3p_decline_steeper_when_f_falls']))
    json.dump(result, open(a.out, 'w'), indent=1)
    print('NFRAC_ANALYZE_DONE')


if __name__ == '__main__':
    main()
