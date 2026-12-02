# -*- coding: utf-8 -*-
"""things_diag.py (2026-11-29)

Feasibility diagnostic for the THINGS experiment (brain responses only: no image features, no model arms).
For each target subject and each outer fold (5 folds grouped by concept, seed 0, the folds of the pre-registration):
  1. predict the target's 1000 parcel responses from the other three subjects' 3000 parcel responses (dual ridge,
     lambda chosen by 5-fold concept-grouped inner CV on the training concepts),
  2. cross-fitted predictions on the training images -> C_sig (cov of predictions), C_res (cov of residuals + ridge),
  3. SNR directions = generalised eigenvectors C_sig v = mu C_res v (v' C_res v = 1); PCA directions = eigenvectors of the
     training covariance of the target,
  4. held-out evidence: cross-subject r on the test concepts (per parcel), direction-wise held-out r of the cross-subject
     prediction for the top-K SNR directions versus the top-K principal components, and the principal-angle overlap of the
     two K-dimensional subspaces.
usage: python3 -I things_diag.py PARC_DIR OUT_JSON
"""
import json
import re
import sys
import time

import numpy as np
from scipy.linalg import eigh

SUBS = ['01', '02', '03', '06']
LAMS = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
KS = [16, 32, 64, 128, 256]


def colr(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / (np.sqrt((a * a).sum(0) * (b * b).sum(0)) + 1e-12)


def ridge_paths(Xtr, Ytr, Xte_list):
    """dual ridge for all LAMS; returns, for each X in Xte_list, an array [len(LAMS), n_te, q]"""
    K = Xtr @ Xtr.T
    w, Q = eigh(K)
    w = np.maximum(w, 0)
    QtY = Q.T @ Ytr
    outs = []
    for X in Xte_list:
        Kx = X @ Xtr.T
        KxQ = Kx @ Q
        outs.append(np.stack([KxQ @ (QtY / (w + lam)[:, None]) for lam in LAMS]))
    return outs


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
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(uc))
    f_of = {c: i % 5 for i, c in enumerate(uc[perm])}
    fold = np.array([f_of[c] for c in concepts])
    print('common images', len(common), 'concepts', len(uc), 'fold sizes', np.bincount(fold).tolist(), flush=True)
    res = {}
    t0 = time.time()
    for tgt in SUBS:
        others = [s for s in SUBS if s != tgt]
        for f in range(5):
            tr, te = fold != f, fold == f
            # standardise with training statistics
            def z(A):
                m, sd = A[tr].mean(0), A[tr].std(0) + 1e-8
                return (A - m) / sd
            Yt = z(Y[tgt])
            X = np.concatenate([z(Y[o]) for o in others], axis=1)
            Xtr, Xte, Ytr, Yte = X[tr], X[te], Yt[tr], Yt[te]
            # inner folds by concept inside the training set
            tc = np.array(sorted(set(concepts[tr])))
            inner = {c: i % 5 for i, c in enumerate(tc[np.random.RandomState(1 + f).permutation(len(tc))])}
            ifold = np.array([inner[c] for c in concepts[tr]])
            P = np.zeros((len(LAMS), tr.sum(), 1000))
            for g in range(5):
                itr, ite = ifold != g, ifold == g
                p, = ridge_paths(Xtr[itr], Ytr[itr], [Xtr[ite]])
                P[:, ite] = p
            inner_r = [float(np.mean(colr(P[k], Ytr))) for k in range(len(LAMS))]
            kbest = int(np.argmax(inner_r))
            Pcf = P[kbest]
            pte, = ridge_paths(Xtr, Ytr, [Xte])
            Ptest = pte[kbest]
            r_test = colr(Ptest, Yte)
            # bases from the training images only
            Csig = np.cov(Pcf.T)
            R = Ytr - Pcf
            Cres = np.cov(R.T)
            Cres = Cres + 1e-3 * np.trace(Cres) / 1000 * np.eye(1000)
            mu, V = eigh(Csig, Cres)
            order = np.argsort(mu)[::-1]
            mu, V = mu[order], V[:, order]
            ev, U = eigh(np.cov(Ytr.T))
            o2 = np.argsort(ev)[::-1]
            ev, U = ev[o2], U[:, o2]
            row = dict(lam=LAMS[kbest], inner_r=inner_r, test_r_mean=float(r_test.mean()), test_r_median=float(np.median(r_test)),
                       test_r_max=float(r_test.max()), test_r_frac_gt_0p1=float((r_test > 0.1).mean()),
                       mu=[float(mu[k - 1]) for k in (1, 10, 50, 128, 256)],
                       n_mu_gt_0p1=int((mu > 0.1).sum()), n_mu_gt_0p01=int((mu > 0.01).sum()),
                       pc_var_share=[float(ev[:k].sum() / ev.sum()) for k in KS])
            # direction-wise held-out r of the cross-subject prediction, SNR versus PCA directions
            for K in KS:
                for nm, B in (('snr', V[:, :K]), ('pca', U[:, :K])):
                    r_dir = colr(Yte @ B, Ptest @ B)
                    row['dir_r_%s_%d' % (nm, K)] = float(np.mean(r_dir))
                Q1, _ = np.linalg.qr(V[:, :K])
                Q2, _ = np.linalg.qr(U[:, :K])
                sv = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
                row['overlap_%d' % K] = float(np.mean(sv ** 2))
            res['%s_f%d' % (tgt, f)] = row
            print('%s f%d lam=%g  test r mean %.4f  max %.3f | mu1/10/50/128 = %s | dir r SNR128 %.3f PCA128 %.3f | overlap128 %.3f  (%.0fs)' % (
                tgt, f, LAMS[kbest], row['test_r_mean'], row['test_r_max'], np.round(row['mu'][:4], 3).tolist(),
                row['dir_r_snr_128'], row['dir_r_pca_128'], row['overlap_128'], time.time() - t0), flush=True)
    json.dump(res, open(out, 'w'), indent=1)
    # summary
    keys = ['test_r_mean', 'n_mu_gt_0p1', 'n_mu_gt_0p01'] + ['dir_r_snr_%d' % K for K in KS] + ['dir_r_pca_%d' % K for K in KS] + ['overlap_%d' % K for K in KS]
    print('SUMMARY (mean over 4 subjects x 5 folds)')
    for k in keys:
        print('  %-16s %.4f' % (k, np.mean([v[k] for v in res.values()])))
    for s in SUBS:
        print('  subject %s: test r mean %.4f, dir r SNR128 %.3f vs PCA128 %.3f, overlap128 %.3f' % (
            s, np.mean([res['%s_f%d' % (s, f)]['test_r_mean'] for f in range(5)]),
            np.mean([res['%s_f%d' % (s, f)]['dir_r_snr_128'] for f in range(5)]),
            np.mean([res['%s_f%d' % (s, f)]['dir_r_pca_128'] for f in range(5)]),
            np.mean([res['%s_f%d' % (s, f)]['overlap_128'] for f in range(5)])))
    print('THINGS_DIAG_DONE')


if __name__ == '__main__':
    main()
