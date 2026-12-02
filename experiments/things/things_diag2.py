# -*- coding: utf-8 -*-
"""things_diag2.py (2026-11-29)

Second response-only diagnostic: the cross-subject signal-to-noise directions computed inside a truncated, whitened PCA
subspace of the training targets (DSS-style: whiten the top-P principal components, then solve the small generalised
eigenproblem C_sig v = mu C_res v there), for P in {128, 256, 512}, against the plain top-K principal components and the
full-dimension generalised eigenproblem of things_diag.py.  Same outer folds, same cross-fitted ridge predictions.
Evidence: held-out direction-wise correlation of the cross-subject prediction with the target (per direction, mean over
the top-K directions), and the principal-angle overlap with the top-K principal components.
usage: python3 -I things_diag2.py PARC_DIR OUT_JSON
"""
import json
import re
import sys
import time

import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from things_diag import SUBS, LAMS, colr, ridge_paths  # noqa: E402

KS = [16, 32, 64, 128]
PS = [128, 256, 512]


def snr_trunc(Ytr, Pcf, P):
    Cy = np.cov(Ytr.T)
    ev, U = eigh(Cy)
    o = np.argsort(ev)[::-1]
    ev, U = ev[o][:P], U[:, o][:, :P]
    Wh = U / np.sqrt(ev)
    Zp = Pcf @ Wh
    Zy = Ytr @ Wh
    Cs = np.cov(Zp.T)
    Cr = np.cov((Zy - Zp).T)
    Cr = Cr + 1e-3 * np.trace(Cr) / P * np.eye(P)
    mu, Wv = eigh(Cs, Cr)
    o = np.argsort(mu)[::-1]
    return mu[o], Wh @ Wv[:, o]


def main():
    pdir, out = sys.argv[1], sys.argv[2]
    D = {}
    for s in SUBS:
        z = np.load('%s/sub-%s_things_schaefer1000.npz' % (pdir, s))
        D[s] = dict(names=z['names'].tolist(), Y=z['Y'].astype(np.float64))
    common = sorted(set.intersection(*[set(D[s]['names']) for s in SUBS]))
    Y = {}
    for s in SUBS:
        ix = {n: i for i, n in enumerate(D[s]['names'])}
        Y[s] = D[s]['Y'][[ix[n] for n in common]]
    concepts = np.array([re.sub(r'_\d+[a-z]$', '', n) for n in common])
    uc = np.array(sorted(set(concepts)))
    perm = np.random.RandomState(0).permutation(len(uc))
    f_of = {c: i % 5 for i, c in enumerate(uc[perm])}
    fold = np.array([f_of[c] for c in concepts])
    res = {}
    t0 = time.time()
    for tgt in SUBS:
        others = [s for s in SUBS if s != tgt]
        for f in range(5):
            tr, te = fold != f, fold == f

            def z(A):
                return (A - A[tr].mean(0)) / (A[tr].std(0) + 1e-8)
            Yt = z(Y[tgt])
            X = np.concatenate([z(Y[o]) for o in others], axis=1)
            Xtr, Xte, Ytr, Yte = X[tr], X[te], Yt[tr], Yt[te]
            tc = np.array(sorted(set(concepts[tr])))
            inner = {c: i % 5 for i, c in enumerate(tc[np.random.RandomState(1 + f).permutation(len(tc))])}
            ifold = np.array([inner[c] for c in concepts[tr]])
            P = np.zeros((len(LAMS), tr.sum(), 1000))
            for g in range(5):
                itr, ite = ifold != g, ifold == g
                p, = ridge_paths(Xtr[itr], Ytr[itr], [Xtr[ite]])
                P[:, ite] = p
            kbest = int(np.argmax([float(np.mean(colr(P[k], Ytr))) for k in range(len(LAMS))]))
            Pcf = P[kbest]
            pte, = ridge_paths(Xtr, Ytr, [Xte])
            Ptest = pte[kbest]
            ev, U = eigh(np.cov(Ytr.T))
            o2 = np.argsort(ev)[::-1]
            U = U[:, o2]
            row = {}
            for K in KS:
                row['dir_r_pca_%d' % K] = float(np.mean(colr(Yte @ U[:, :K], Ptest @ U[:, :K])))
            for Pn in PS:
                mu, V = snr_trunc(Ytr, Pcf, Pn)
                row['mu_P%d' % Pn] = [float(mu[k - 1]) for k in (1, 10, 50, min(128, Pn))]
                for K in KS:
                    if K > Pn:
                        continue
                    B = V[:, :K]
                    row['dir_r_snrP%d_%d' % (Pn, K)] = float(np.mean(colr(Yte @ B, Ptest @ B)))
                    Q1, _ = np.linalg.qr(B)
                    Q2, _ = np.linalg.qr(U[:, :K])
                    row['overlap_P%d_%d' % (Pn, K)] = float(np.mean(np.linalg.svd(Q1.T @ Q2, compute_uv=False) ** 2))
            res['%s_f%d' % (tgt, f)] = row
            print('%s f%d  dir r K=64: PCA %.3f | SNR P128 %.3f P256 %.3f P512 %.3f   K=128: PCA %.3f | SNR P256 %.3f P512 %.3f  | overlap K=128 P256 %.2f  (%.0fs)' % (
                tgt, f, row['dir_r_pca_64'], row['dir_r_snrP128_64'], row['dir_r_snrP256_64'], row['dir_r_snrP512_64'],
                row['dir_r_pca_128'], row['dir_r_snrP256_128'], row['dir_r_snrP512_128'], row['overlap_P256_128'], time.time() - t0), flush=True)
    json.dump(res, open(out, 'w'), indent=1)
    print('SUMMARY (mean over 4 subjects x 5 folds)')
    for k in sorted(next(iter(res.values())).keys()):
        v = [r[k] for r in res.values()]
        if isinstance(v[0], list):
            print('  %-18s %s' % (k, np.round(np.mean(v, 0), 3).tolist()))
        else:
            print('  %-18s %.4f' % (k, np.mean(v)))
    print('THINGS_DIAG2_DONE')


if __name__ == '__main__':
    main()
