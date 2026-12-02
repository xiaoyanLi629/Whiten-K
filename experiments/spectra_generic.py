# -*- coding: utf-8 -*-
"""spectra_generic.py (2026-11-30): predictability spectra of the three response sets, computed with ONE definition, to test the
post-hoc hypothesis that arose from the q8 result: "the whitened-direction loss helps when the signal that is reproducible across subjects (or cell
lines) is spread over many mid-rank principal directions, not when it sits in a handful of leading directions".  EXPLORATORY: the hypothesis was
formed after the q8 outcome was known (pre-specification log).

For every cell (target subject or cell line, outer fold f) and the FINAL training phase (training rows = folds != f; nothing from the test fold):
  * the target is standardised per column with the training statistics; its principal directions U (descending variance) come from the SVD of
    the centred training targets;
  * the cross-source prediction yx of the training targets from the OTHER subjects / cell lines is the cross-fitted ridge prediction that the
    signal-to-noise bases of the training scripts use (the same functions, copied verbatim);
  * per rank bin (1-5, 6-20, 21-64, 65-128, 129-256, 257-512, 513-1000): the share of the training variance, the ratio var(yx)/var(y) pooled over the
    bin, and the mean over the bin's components of the correlation r(yx_k, y_k) (the same quantities as block (3) of perdir_combined.txt);
  * for the arms mse, pw32, pw128, snr32, snr128 (snr arms with the training script's own P) the held-out correlation of the stored test
    predictions with the standardised test targets along every principal direction, averaged within the rank bins (mean over the 3 seeds).
usage: python3 -I spectra_generic.py perturb|things OUT.json [--procs 12]
"""
import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import eigh, svd

P0 = '${PROJECT}'
BINS = [(1, 5), (6, 20), (21, 64), (65, 128), (129, 256), (257, 512), (513, 1000)]
LAMS_X_PERTURB = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
LAMS_X_THINGS = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
ARMS = ['mse', 'pw32', 'pw128', 'snr32', 'snr128']
LINES = ['hepg2', 'jurkat', 'k562', 'rpe1']
SUBS = ['01', '02', '03', '06']


def colr(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / (np.sqrt((a * a).sum(0) * (b * b).sum(0)) + 1e-12)


def standardise_like(A, train_mask):
    sd = A[train_mask].std(0)
    return (A - A[train_mask].mean(0)) / np.where(sd > 1e-6 * np.median(sd), sd + 1e-8, 1.0)


def make_ridge_cf(lams_x):
    """verbatim copy of _cv_paths / ridge_cf of perturb_train.py and things_train.py (they are identical up to the lambda grid)"""
    def _cv_paths(Xtr, Ytr, groups_tr, seed):
        tc = np.array(sorted(set(groups_tr.tolist())))
        inner = {c: i % 5 for i, c in enumerate(tc[np.random.RandomState(seed).permutation(len(tc))])}
        g = np.array([inner[c] for c in groups_tr.tolist()])
        P = np.zeros((len(lams_x), len(Ytr), Ytr.shape[1]))
        for k in range(5):
            a, b = g != k, g == k
            K = Xtr[a] @ Xtr[a].T
            w, Q = eigh(K)
            w = np.maximum(w, 0)
            QtY = Q.T @ Ytr[a]
            KxQ = (Xtr[b] @ Xtr[a].T) @ Q
            for i, lam in enumerate(lams_x):
                P[i, b] = KxQ @ (QtY / (w + lam)[:, None])
        return P

    def ridge_cf(Xtr, Ytr, groups_tr, seed, n_rep=3):
        Ps = [_cv_paths(Xtr, Ytr, groups_tr, seed + 1000 * r) for r in range(n_rep)]
        curve = np.mean([[float(np.mean(colr(P[i], Ytr))) for i in range(len(lams_x))] for P in Ps], 0)
        best = int(np.argmax(curve))
        return np.mean([P[best] for P in Ps], 0), lams_x[best]
    return ridge_cf


def bin_stats(ev, Zp, Zy):
    """ev: training variances of the components; Zp, Zy: (n, ncomp) projections of the cross-fit prediction and of the training target"""
    n_comp = Zy.shape[1]
    r_k = colr(Zp, Zy)
    vp, vy = Zp.var(0, ddof=1), Zy.var(0, ddof=1)
    out = {}
    tot_ev, tot_vp = ev.sum(), vp.sum()
    for lo, hi in BINS:
        sl = slice(lo - 1, min(hi, n_comp))
        if sl.start >= n_comp:
            continue
        out['%d-%d' % (lo, hi)] = dict(var_share=float(ev[sl].sum() / tot_ev), yx_ratio=float(vp[sl].sum() / vy[sl].sum()), r_mean=float(r_k[sl].mean()), yx_var_share=float(vp[sl].sum() / tot_vp))
    cum = np.cumsum(ev) / tot_ev
    out['cum128'] = float(cum[min(127, n_comp - 1)])
    out['yx_in_first128'] = float(vp[:128].sum() / tot_vp)
    return out


def heldout_bins(U, ps, Zy_te):
    """ps (S, n_te, q): stored predictions (standardised target space); Zy_te (n_te, ncomp): projected test targets.  mean over seeds of the per-component r, binned"""
    S = ps.shape[0]
    n_comp = U.shape[1]
    rk = np.mean([colr(ps[s].astype(np.float64) @ U, Zy_te) for s in range(S)], 0)
    zs = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-12)                       # equal-weight seed ensemble of per-output z-scored predictions (as in the training scripts)
    pe = np.mean([zs(ps[s].astype(np.float64)) for s in range(S)], 0)
    Pe = pe @ U
    rk_e = colr(Pe, Zy_te)
    amp = Pe.std(0, ddof=1) / Zy_te.std(0, ddof=1)            # std of the projected unit-std prediction / std of the projected truth, per component (as in perdir)
    out, out_e, out_a = {}, {}, {}
    for lo, hi in BINS:
        sl = slice(lo - 1, min(hi, n_comp))
        if sl.start < n_comp:
            out['%d-%d' % (lo, hi)] = float(rk[sl].mean())
            out_e['%d-%d' % (lo, hi)] = float(rk_e[sl].mean())
            out_a['%d-%d' % (lo, hi)] = float(amp[sl].mean())
    out['ens'] = out_e
    out['amp'] = out_a
    return out


# ------------------------------------------------------------------ Perturb-seq cell
def perturb_cell(args):
    line, f = args
    prep = P0 + '/external_data/perturb4/prep'
    rows = [l.rstrip('\n').split('\t') for l in open(prep + '/universe.tsv')][1:]
    cluster_of, fold_of = {r[0]: int(r[2]) for r in rows}, {r[0]: int(r[3]) for r in rows}

    def load(l):
        z = np.load('%s/%s_Y.npz' % (prep, l))
        return z['ids'].tolist(), z['delta'].astype(np.float64)
    ids, Yall = load(line)
    others = {o: load(o) for o in LINES if o != line}
    fold = np.array([fold_of[g] for g in ids])
    clus = np.array([cluster_of[g] for g in ids])
    train = fold != f
    Yt = standardise_like(Yall, train)
    # consensus: verbatim logic of perturb_train.consensus
    n, q = len(ids), Yall.shape[1]
    C, cnt = np.zeros((n, q)), np.zeros(n)
    row = {g: i for i, g in enumerate(ids)}
    train_folds = set(fold[train].tolist())
    for o, (ids_o, D_o) in others.items():
        ftr = np.array([fold_of[g] in train_folds for g in ids_o])
        mu, sd = D_o[ftr].mean(0), D_o[ftr].std(0)
        sc = np.where(sd > 1e-6 * np.median(sd), sd + 1e-8, 1.0)
        for j, g in enumerate(ids_o):
            i = row.get(g)
            if ftr[j] and i is not None:
                C[i] += (D_o[j] - mu) / sc
                cnt[i] += 1
    C = C / np.maximum(cnt, 1)[:, None]
    has = train & (cnt > 0)
    Ytr = Yt[train]
    _, S, Vt = svd(Ytr - Ytr.mean(0), full_matrices=False)
    U, ev = Vt.T, S ** 2 / (Ytr.shape[0] - 1)
    Yh = Yt[has] - Yt[has].mean(0)
    Xo = C[has] - C[has].mean(0)
    Pcf, lam = make_ridge_cf(LAMS_X_PERTURB)(Xo, Yh, clus[has], 100 + f)
    res = dict(dataset='perturb', unit=line, fold=f, n_train=int(train.sum()), n_has=int(has.sum()), xlam=lam, **bin_stats(ev, Pcf @ U, Yh @ U))
    # held-out profiles of the stored predictions
    te = np.where(fold == f)[0]
    Zy_te = Yt[te] @ U
    res['heldout'] = {}
    for src in ('esm2', 'genept'):
        for arm in ARMS:
            p = '%s/outputs/perturb/q8/%s_%s_f%d_%s.npz' % (P0, src, line, f, arm)
            if not os.path.exists(p):
                continue
            z = np.load(p)
            assert np.array_equal(z['test_idx'], te)
            res['heldout']['%s|%s' % (src, arm)] = heldout_bins(U, z['pred_seed'], Zy_te)
    return res


# ------------------------------------------------------------------ THINGS cell
def things_cell(args):
    sub, f = args
    D = {}
    for s in SUBS:
        z = np.load('%s/external_data/things_parc/sub-%s_things_schaefer1000.npz' % (P0, s))
        D[s] = (z['names'].tolist(), z['Y'].astype(np.float64))
    common = sorted(set.intersection(*[set(D[s][0]) for s in SUBS]))
    Y = {}
    for s in SUBS:
        ix = {nm: i for i, nm in enumerate(D[s][0])}
        Y[s] = D[s][1][[ix[nm] for nm in common]]
    concepts = np.array([re.sub(r'_\d+[a-z]$', '', nm) for nm in common])
    uc = np.array(sorted(set(concepts)))
    perm = np.random.RandomState(0).permutation(len(uc))
    f_of = {c: i % 5 for i, c in enumerate(uc[perm])}
    fold = np.array([f_of[c] for c in concepts])
    train = fold != f
    Yt = standardise_like(Y[sub], train)
    Xo = np.concatenate([standardise_like(Y[o], train) for o in SUBS if o != sub], axis=1)
    Ytr = Yt[train]
    _, S, Vt = svd(Ytr - Ytr.mean(0), full_matrices=False)
    U, ev = Vt.T, S ** 2 / (Ytr.shape[0] - 1)
    Pcf, lam = make_ridge_cf(LAMS_X_THINGS)(Xo[train], Ytr, concepts[train], 100 + f)
    res = dict(dataset='things', unit=sub, fold=f, n_train=int(train.sum()), n_has=int(train.sum()), xlam=lam, **bin_stats(ev, Pcf @ U, Ytr @ U))
    te = np.where(fold == f)[0]
    Zy_te = Yt[te] @ U
    res['heldout'] = {}
    for src in ('clipL', 'dinov2L'):
        for arm in ARMS:
            p = '%s/outputs/things/q7/%s_sub-%s_f%d_%s.npz' % (P0, src, sub, f, arm)
            if not os.path.exists(p):
                continue
            z = np.load(p)
            assert np.array_equal(z['test_idx'], te)
            res['heldout']['%s|%s' % (src, arm)] = heldout_bins(U, z['pred_seed'], Zy_te)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['perturb', 'things'])
    ap.add_argument('out')
    ap.add_argument('--procs', type=int, default=12)
    a = ap.parse_args()
    fn, cells = (perturb_cell, [(l, f) for l in LINES for f in range(5)]) if a.mode == 'perturb' else (things_cell, [(s, f) for s in SUBS for f in range(5)])
    with ProcessPoolExecutor(max_workers=a.procs) as ex:
        res = list(ex.map(fn, cells))
    json.dump(res, open(a.out, 'w'), indent=1)
    print('SPECTRA_DONE %s: %d cells' % (a.mode, len(res)))
    for b in ['1-5', '6-20', '21-64', '65-128', '129-256', '257-512', '513-1000']:
        vs = [r[b] for r in res if b in r]
        print('  bin %-9s var_share %.3f  yx_ratio %.4f  r(yx,y) %.3f  yx_var_share %.3f' % (b, np.mean([v['var_share'] for v in vs]), np.mean([v['yx_ratio'] for v in vs]), np.mean([v['r_mean'] for v in vs]), np.mean([v['yx_var_share'] for v in vs])))
    print('  first 128 components hold %.1f%% of the training variance and %.1f%% of the cross-source prediction variance' % (100 * np.mean([r['cum128'] for r in res]), 100 * np.mean([r['yx_in_first128'] for r in res])))


if __name__ == '__main__':
    main()
