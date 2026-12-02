# -*- coding: utf-8 -*-
"""spectra_within.py (2026-11-30; review of the draft, Figure 5): the rank profiles of spectra_generic.py report the correlation of the cross-fitted cross-source prediction with the
training target pooled over the five inner folds; this recomputes it within every inner fold and averages over folds and the three partitions, with the same data, bases, lambda and cells.
usage: python3 -I spectra_within.py perturb|things OUT.json [--procs 10]"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import eigh, svd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spectra_generic as G                                      # noqa: E402


def cross_fit(lams, Xtr, Ytr, groups, seed, n_rep=3):
    Ps, Gs = [], []
    for r in range(n_rep):
        tc = np.array(sorted(set(groups.tolist())))
        inner = {c: i % 5 for i, c in enumerate(tc[np.random.RandomState(seed + 1000 * r).permutation(len(tc))])}
        g = np.array([inner[c] for c in groups.tolist()])
        P = np.zeros((len(lams), len(Ytr), Ytr.shape[1]))
        for k in range(5):
            a, b = g != k, g == k
            w, Q = eigh(Xtr[a] @ Xtr[a].T)
            w = np.maximum(w, 0)
            QtY = Q.T @ Ytr[a]
            KxQ = (Xtr[b] @ Xtr[a].T) @ Q
            for i, lam in enumerate(lams):
                P[i, b] = KxQ @ (QtY / (w + lam)[:, None])
        Ps.append(P)
        Gs.append(g)
    curve = np.mean([[float(np.mean(G.colr(P[i], Ytr))) for i in range(len(lams))] for P in Ps], 0)
    best = int(np.argmax(curve))
    return [P[best] for P in Ps], Gs, lams[best]


def profiles(Ps, Gs, U, Zy, Y):
    pooled = G.colr(np.mean(Ps, 0) @ U, Zy)
    within = np.mean([np.mean([G.colr(P[g == k] @ U, Zy[g == k]) for k in range(5)], 0) for P, g in zip(Ps, Gs)], 0)
    own, ovar = [], []                             # the basis of every inner fold computed from its training rows only (no held-out row enters it)
    for P, g in zip(Ps, Gs):
        for k in range(5):
            Atr = Y[g != k]
            Uk = svd(Atr - Atr.mean(0), full_matrices=False)[2].T[:, :U.shape[1]]
            own.append(G.colr(P[g == k] @ Uk, Y[g == k] @ Uk))
            ovar.append((P[g == k] @ Uk).var(0, ddof=1))
    ncomp = min(len(x) for x in own)
    own = np.mean([x[:ncomp] for x in own], 0)
    ovar = np.mean([x[:ncomp] for x in ovar], 0)      # variance of the cross-fit prediction along the fold-basis directions
    out = {}
    for lo, hi in G.BINS:
        sl = slice(lo - 1, min(hi, Zy.shape[1]))
        if sl.start < Zy.shape[1]:
            out['%d-%d' % (lo, hi)] = dict(r_pooled=float(pooled[sl].mean()), r_within=float(within[sl].mean()), r_own_basis=float(own[lo - 1:min(hi, ncomp)].mean()), share_own_basis=float(ovar[lo - 1:min(hi, ncomp)].sum() / ovar.sum()))
    return out


def perturb_cell(args):
    line, f = args
    prep = G.P0 + '/external_data/perturb4/prep'
    rows = [l.rstrip('\n').split('\t') for l in open(prep + '/universe.tsv')][1:]
    cluster_of, fold_of = {r[0]: int(r[2]) for r in rows}, {r[0]: int(r[3]) for r in rows}

    def load(l):
        z = np.load('%s/%s_Y.npz' % (prep, l))
        return z['ids'].tolist(), z['delta'].astype(np.float64)
    ids, Yall = load(line)
    others = {o: load(o) for o in G.LINES if o != line}
    fold = np.array([fold_of[g] for g in ids])
    clus = np.array([cluster_of[g] for g in ids])
    train = fold != f
    Yt = G.standardise_like(Yall, train)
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
    U = Vt.T
    Yh = Yt[has] - Yt[has].mean(0)
    Xo = C[has] - C[has].mean(0)
    Ps, Gs, lam = cross_fit(G.LAMS_X_PERTURB, Xo, Yh, clus[has], 100 + f)
    return dict(unit=line, fold=f, xlam=lam, bins=profiles(Ps, Gs, U, Yh @ U, Yh))


def things_cell(args):
    sub, f = args
    D = {}
    for s in G.SUBS:
        z = np.load('%s/external_data/things_parc/sub-%s_things_schaefer1000.npz' % (G.P0, s))
        D[s] = (z['names'].tolist(), z['Y'].astype(np.float64))
    common = sorted(set.intersection(*[set(D[s][0]) for s in G.SUBS]))
    Y = {}
    for s in G.SUBS:
        ix = {nm: i for i, nm in enumerate(D[s][0])}
        Y[s] = D[s][1][[ix[nm] for nm in common]]
    concepts = np.array([re.sub(r'_\d+[a-z]$', '', nm) for nm in common])
    uc = np.array(sorted(set(concepts)))
    perm = np.random.RandomState(0).permutation(len(uc))
    f_of = {c: i % 5 for i, c in enumerate(uc[perm])}
    fold = np.array([f_of[c] for c in concepts])
    train = fold != f
    Yt = G.standardise_like(Y[sub], train)
    Xo = np.concatenate([G.standardise_like(Y[o], train) for o in G.SUBS if o != sub], axis=1)
    Ytr = Yt[train]
    _, S, Vt = svd(Ytr - Ytr.mean(0), full_matrices=False)
    U = Vt.T
    Ps, Gs, lam = cross_fit(G.LAMS_X_THINGS, Xo[train], Ytr, concepts[train], 100 + f)
    return dict(unit=sub, fold=f, xlam=lam, bins=profiles(Ps, Gs, U, Ytr @ U, Ytr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['perturb', 'things'])
    ap.add_argument('out')
    ap.add_argument('--procs', type=int, default=10)
    a = ap.parse_args()
    fn, cells = (perturb_cell, [(l, f) for l in G.LINES for f in range(5)]) if a.mode == 'perturb' else (things_cell, [(s, f) for s in G.SUBS for f in range(5)])
    with ProcessPoolExecutor(max_workers=a.procs) as ex:
        res = list(ex.map(fn, cells))
    json.dump(res, open(a.out, 'w'), indent=1)
    for b in res[0]['bins']:
        v = [r['bins'][b] for r in res if b in r['bins']]
        print('%-9s pooled %+.4f  within folds %+.4f  fold basis %+.4f' % (b, *[np.mean([x[k] for x in v]) for k in ('r_pooled', 'r_within', 'r_own_basis')]))
    print('SPECTRA_WITHIN_DONE', a.mode, len(res))


if __name__ == '__main__':
    main()
