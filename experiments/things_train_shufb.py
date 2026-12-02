# -*- coding: utf-8 -*-
"""things_train_shufb.py (2026-11-30; README q15): things_train_shuf.py plus --shuffle-block B: the permutation of the first R principal scores is restricted to contiguous blocks of B ranks (B = 0 or B >= R: the full permutation of q14; B = 1: the identity, i.e. the original task), which
titrates how much of the variance-rank / predictable-content alignment is destroyed.  Everything else is identical to things_train_shuf.py.

Original docstring of things_train_shuf.py: (2026-11-30; pre-specification log, q14): things_train_nfrac.py plus --rank-shuffle R: the first R principal scores of the standardised training target are permuted among the variance ranks and rescaled to the receiving rank's variance
(function rank_shuffle; training-row statistics only; the same linear map for every row), which keeps the variance spectrum and breaks the link between variance rank and predictable content.  The transformed test target is stored (y_te) because the analysis scores against it.
With --rank-shuffle 0 everything is identical to things_train_nfrac.py.

Original docstring of things_train_nfrac.py: (2026-11-30): things_train.py plus a training-set-size manipulation (q10).  EVERYTHING ELSE IS IDENTICAL to things_train.py:
--train-frac F keeps a random fraction F of the training rows (images) of each phase (inner and final; seeded by --sub-seed, the fold and the phase); the inner-validation and
test rows are never subsampled; with --train-frac 1 the outputs equal those of things_train.py (regression-tested).  Original docstring follows.

things_train.py (2026-11-29): the THINGS experiment of the pre-registration (q7).

For one (feature source, target subject, outer fold) the script trains a one-hidden-layer MLP from image features to the
1000 Schaefer-parcel responses with several loss metrics ("arms"), selects the number of epochs and the readout ridge on
an inner validation fold, retrains on all four training folds, refits the readout in closed form (ridge on the 1024-d
hidden layer, all 1000 parcels) and scores the outer test fold.  Everything that depends on the data (standardisation,
principal components, cross-subject signal-to-noise directions) is computed from the training images only.

arms:  mse | pwK (standardised top-K principal components) | snrK[pP] (top-K cross-subject SNR directions inside the
       whitened top-P principal-component subspace, P = 256 unless given) | snrwP (Wiener weights mu/(1+mu) over all P)
usage: python3 -I things_train.py --parc DIR --feat FEAT.npz --source NAME --subject 01 --fold 0 --out DIR
           [--arms mse,pw128,snr128] [--seeds 0,1,2] [--eval-epochs 2,4,6,8,10,15,20,30,40,60,80,100] [--lr 1e-3]
           [--split concept|image] [--inner-only] [--device cuda]
Audit changes (2026-11-30, workflow wf_3434cce2-214): --lr, sorted epochs, arm validation, provenance (cfg) with atomic writes, feature checks,
scipy imported before torch, readout ridge grid extended to 1e7, cross-subject ridge lambda from a CV curve averaged over 3 concept partitions,
per-seed predictions saved and the seed ensemble formed from per-parcel z-scored predictions (equal weight per seed).
"""
import argparse
import hashlib
import json
import os
import re
import time

import numpy as np
from scipy.linalg import eigh, svd   # must be imported BEFORE torch: with OMP_NUM_THREADS>1 and a conda scipy, importing torch first
import torch                    # makes the first eigh() die with "OMP: Error #179 pthread_mutex_init failed" (segfault, exit 139)
import torch.nn as nn

SUBS = ['01', '02', '03', '06']
LAMS_X = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]      # cross-subject ridge (dual form, standardised inputs)
LAMS_R = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]  # readout ridge on the hidden layer (audit L2/P13: the optimum sat at the old top, 1e5)
HID = 1024


def rank_shuffle(Yt, train_mask, R, seed, block=0):
    """q14: permute the first R principal scores of the standardised target among the variance ranks and rescale each to the variance of the rank that receives it, so that the
    variance spectrum is unchanged while the link between variance rank and predictable content is broken.  Basis, variances and the permutation come from the training rows only
    (the same linear map is applied to every row, test rows included)."""
    Ytr = Yt[train_mask]
    mu = Ytr.mean(0)
    _, S, Vt = svd(Ytr - mu, full_matrices=False)
    lam = S[:R] ** 2 / (Ytr.shape[0] - 1)
    U = Vt[:R].T
    rs = np.random.RandomState(seed)
    if block and 1 <= block < R:
        perm = np.concatenate([s0 + rs.permutation(min(block, R - s0)) for s0 in range(0, R, block)])      # permute inside contiguous blocks of ranks
    else:
        perm = rs.permutation(R)
    M = np.zeros((R, R))
    for j in range(R):
        M[perm[j], j] = np.sqrt(lam[j] / lam[perm[j]])           # new score j = old score perm[j] * sqrt(lam_j / lam_perm[j])
    T = (Yt - mu) @ U
    return Yt + (T @ (M - np.eye(R))) @ U.T


def log(m):
    print(time.strftime('%H:%M:%S') + ' ' + m, flush=True)


# ---------------------------------------------------------------- data
def load_parc(pdir, split='concept'):
    D = {}
    for s in SUBS:
        z = np.load('%s/sub-%s_things_schaefer1000.npz' % (pdir, s))
        D[s] = (z['names'].tolist(), z['Y'].astype(np.float64))
    common = sorted(set.intersection(*[set(D[s][0]) for s in SUBS]))
    Y = {}
    for s in SUBS:
        ix = {n: i for i, n in enumerate(D[s][0])}
        Y[s] = D[s][1][[ix[n] for n in common]]
    concepts = np.array([re.sub(r'_\d+[a-z]$', '', n) for n in common])
    uc = np.array(sorted(set(concepts)))
    if split == 'concept':             # primary: all images of a concept in one fold
        perm = np.random.RandomState(0).permutation(len(uc))
        f_of = {c: i % 5 for i, c in enumerate(uc[perm])}
        fold = np.array([f_of[c] for c in concepts])
    elif split == 'image':             # secondary split of the pre-registration: random image folds, a concept may be in training and test
        fold = np.random.RandomState(0).permutation(len(common)) % 5
    else:
        raise ValueError('split must be concept or image')
    return common, Y, concepts, fold


def colr(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / (np.sqrt((a * a).sum(0) * (b * b).sum(0)) + 1e-12)


# ---------------------------------------------------------------- bases from training images only
def _cv_paths(Xtr, Ytr, concepts_tr, seed):
    """out-of-fold dual-ridge predictions for every lambda in LAMS_X, concept-grouped 5-fold CV with partition seed `seed`"""
    tc = np.array(sorted(set(concepts_tr)))
    inner = {c: i % 5 for i, c in enumerate(tc[np.random.RandomState(seed).permutation(len(tc))])}
    g = np.array([inner[c] for c in concepts_tr])
    P = np.zeros((len(LAMS_X), len(Ytr), Ytr.shape[1]))
    for k in range(5):
        a, b = g != k, g == k
        K = Xtr[a] @ Xtr[a].T
        w, Q = eigh(K)
        w = np.maximum(w, 0)
        QtY = Q.T @ Ytr[a]
        KxQ = (Xtr[b] @ Xtr[a].T) @ Q
        for i, lam in enumerate(LAMS_X):
            P[i, b] = KxQ @ (QtY / (w + lam)[:, None])
    return P


def ridge_cf(Xtr, Ytr, concepts_tr, seed, n_rep=3):
    """cross-fitted predictions of Ytr from Xtr.  The lambda is the argmax of the CV curve AVERAGED over n_rep different concept
    partitions (audit LK5/R7: one partition gave a nearly flat, partition-dependent optimum that moved the SNR basis); the returned
    predictions are the mean of the n_rep out-of-fold predictions at that lambda (each is out of fold for every image)."""
    Ps = [_cv_paths(Xtr, Ytr, concepts_tr, seed + 1000 * r) for r in range(n_rep)]
    curve = np.mean([[float(np.mean(colr(P[i], Ytr))) for i in range(len(LAMS_X))] for P in Ps], 0)
    best = int(np.argmax(curve))
    return np.mean([P[best] for P in Ps], 0), LAMS_X[best]


def build_bases(Ytr, Xo_tr, concepts_tr, seed, Pset=(256,)):
    """Ytr: standardised target (n,1000); Xo_tr: standardised other-subject responses (n,3000)"""
    ev, U = eigh(np.cov(Ytr.T))
    o = np.argsort(ev)[::-1]
    ev, U = np.maximum(ev[o], 1e-9), U[:, o]
    Pcf, lam = ridge_cf(Xo_tr, Ytr, concepts_tr, seed)
    out = dict(pca_ev=ev, pca_U=U, xlam=lam)
    for Pn in Pset:
        Wh = U[:, :Pn] / np.sqrt(ev[:Pn])
        Zp, Zy = Pcf @ Wh, Ytr @ Wh
        Cs = np.cov(Zp.T)
        Cr = np.cov((Zy - Zp).T)
        Cr = Cr + 1e-3 * np.trace(Cr) / Pn * np.eye(Pn)
        mu, Wv = eigh(Cs, Cr)
        o = np.argsort(mu)[::-1]
        out['snr_mu_P%d' % Pn] = mu[o]
        out['snr_V_P%d' % Pn] = Wh @ Wv[:, o]
    return out


def parse_arm(arm):
    """validate an arm name before any heavy work; numpy slicing would otherwise silently truncate snr512 to 256 directions"""
    if arm == 'mse':
        return 'mse', 0, 0
    m = re.match(r'^(pw|snr|snrw)(\d+)(?:p(\d+))?$', arm)
    if m is None:
        raise ValueError('bad arm name %r' % arm)
    fam, K, Pn = m.group(1), int(m.group(2)), int(m.group(3) or 256)
    if (fam == 'pw' and K > 1000) or (fam == 'snr' and K > Pn) or (fam == 'snrw' and m.group(3)):
        raise ValueError('arm %s asks for more directions than exist or has a malformed P' % arm)
    return fam, K, Pn


def arm_metric(arm, B):
    """returns (V [1000,K] tensor-ready numpy or None, w [K] numpy or None)"""
    fam, K, Pn = parse_arm(arm)
    if fam == 'mse':
        return None, None
    if fam == 'pw':
        return B['pca_U'][:, :K] / np.sqrt(B['pca_ev'][:K]), None
    if fam == 'snr':
        return B['snr_V_P%d' % Pn][:, :K], None
    mu = B['snr_mu_P%d' % K][:K]                     # snrw<P>: Wiener weights over all P directions
    w = np.maximum(mu, 0) / (1 + np.maximum(mu, 0))
    return B['snr_V_P%d' % K][:, :K], w / w.mean()


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, d, q=1000):
        super().__init__()
        self.ln, self.fc1, self.act, self.drop, self.fc2 = nn.LayerNorm(d), nn.Linear(d, HID), nn.GELU(), nn.Dropout(0.1), nn.Linear(HID, q)

    def hidden(self, x):
        return self.act(self.fc1(self.ln(x)))

    def forward(self, x):
        return self.fc2(self.drop(self.hidden(x)))


def tcol_r(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / ((a * a).sum(0) * (b * b).sum(0)).sqrt().clamp_min(1e-12)


def refit(Htr, Ytr, Hev_list):
    """closed-form ridge readout for every LAMS_R; returns list over Hev of [len(LAMS_R), n_ev, 1000]"""
    mh, my = Htr.mean(0), Ytr.mean(0)
    A, Yc = Htr - mh, Ytr - my
    w, Q = torch.linalg.eigh(A.T @ A)
    QtAY = Q.T @ (A.T @ Yc)
    outs = []
    for H in Hev_list:
        HQ = (H - mh) @ Q
        outs.append(torch.stack([HQ @ (QtAY / (w + lam).unsqueeze(1)) + my for lam in LAMS_R]))
    return outs


def train_run(Xtr, Ytr, V, w, seed, epochs, eval_epochs, Xev=None, Yev=None, dev='cpu', lr=1e-3):
    """returns (net, curve) where curve[e_idx, lam_idx] = inner-validation mean r at the epochs in eval_epochs (if Xev given)"""
    torch.manual_seed(seed)
    net = Net(Xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    n = Xtr.shape[0]
    Vt = None if V is None else torch.tensor(V, dtype=torch.float32, device=dev)
    wt = None if w is None else torch.tensor(w, dtype=torch.float32, device=dev)
    curve = []
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            err = Ytr[idx] - net(Xtr[idx])
            if Vt is None:
                loss = (err ** 2).mean()
            else:
                e = err @ Vt
                loss = (e ** 2).mean() if wt is None else ((e ** 2) * wt).sum(1).mean() / wt.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if Xev is not None and ep in eval_epochs:
            net.eval()
            with torch.no_grad():
                P, = refit(net.hidden(Xtr), Ytr, [net.hidden(Xev)])
                curve.append([float(tcol_r(P[k], Yev).mean()) for k in range(len(LAMS_R))])
    return net, np.array(curve)


# ---------------------------------------------------------------- main
ARMS17 = 'mse,pw8,pw16,pw32,pw64,pw128,pw256,snr8,snr16,snr32,snr64,snr128,snrw256,snr16p128,snr32p128,snr16p512,snr32p512'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parc', required=True)
    ap.add_argument('--feat', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--subject', required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--arms', default=ARMS17)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--eval-epochs', default='2,4,6,8,10,15,20,30,40,60,80,100')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--split', default='concept', choices=['concept', 'image'])
    ap.add_argument('--inner-only', action='store_true',
                    help='learning-rate selection (amendment 5): inner phase only; no final model, the outer test fold is never scored, nothing is written')
    ap.add_argument('--train-frac', type=float, default=1.0, help='fraction of the training rows kept in each phase (q10)')
    ap.add_argument('--sub-seed', type=int, default=0)
    ap.add_argument('--rank-shuffle', type=int, default=0, help='q14: shuffle the first R principal scores among the variance ranks (0 = off)')
    ap.add_argument('--shuffle-block', type=int, default=0, help='q15: permute only inside blocks of this many ranks (0 = the full permutation, 1 = identity)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    dev = a.device
    env = 'device=%s torch=%s numpy=%s cuda_available=%s' % (dev, torch.__version__, np.__version__, torch.cuda.is_available())
    log(env)                                   # a silent fall-back to CPU on a GPU box would otherwise go unnoticed
    arms, seeds = a.arms.split(','), [int(x) for x in a.seeds.split(',')]
    for m in arms:
        parse_arm(m)
    ev_ep = sorted(set(int(x) for x in a.eval_epochs.split(',')))     # curve rows come out in ascending epoch order
    os.makedirs(a.out, exist_ok=True)
    tgt, f = a.subject, a.fold
    # everything that defines the content of an output file; an existing file is reused only if this string matches
    cfg = json.dumps(dict(shuffle_block=a.shuffle_block, rank_shuffle=a.rank_shuffle, train_frac=a.train_frac, sub_seed=a.sub_seed, lr=a.lr, seeds=seeds, eval_epochs=ev_ep, hid=HID, source=a.source, split=a.split, lams_r=LAMS_R, lams_x=LAMS_X,
                          feat_sha=hashlib.sha256(open(a.feat, 'rb').read()).hexdigest()[:16],
                          code=hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]), sort_keys=True)

    def outpath(arm):
        return '%s/%s_sub-%s_f%d_%s.npz' % (a.out, a.source, tgt, f, arm)

    def is_done(arm):
        if not os.path.exists(outpath(arm)):
            return False
        try:
            return np.load(outpath(arm))['cfg'].item() == cfg
        except Exception:                      # torn, truncated or old-format file: recompute
            return False
    todo = arms if a.inner_only else [m for m in arms if not is_done(m)]
    if not todo:
        log('ALL_OUTPUTS_PRESENT %s sub-%s f%d: nothing to do' % (a.source, tgt, f))
        return
    common, Yall, concepts, fold = load_parc(a.parc, a.split)
    fz = np.load(a.feat)
    fx = {n: i for i, n in enumerate(fz['names'].tolist())}
    Xf = fz['X'][[fx[n] for n in common]].astype(np.float64)
    assert np.isfinite(Xf).all(), 'non-finite values in the feature file'
    te = fold == f
    iv = fold == (f + 1) % 5
    full_tr = ~te
    in_tr = ~te & ~iv

    def subsample(mask, frac, seed):
        """random subset of the True rows of `mask` (frac of them); the same call always gives the same rows"""
        if frac >= 1.0:
            return mask
        idx = np.where(mask)[0]
        keep = np.random.RandomState(seed).choice(idx, size=int(round(frac * len(idx))), replace=False)
        m = np.zeros_like(mask)
        m[keep] = True
        return m
    in_tr = subsample(in_tr, a.train_frac, 1000 * a.sub_seed + 10 * f + 1)
    full_tr = subsample(full_tr, a.train_frac, 1000 * a.sub_seed + 10 * f + 2)
    others = [s for s in SUBS if s != tgt]
    Pset = sorted(set([256] + [int(m.group(3)) for m in (re.match(r'^(pw|snr|snrw)(\d+)(?:p(\d+))?$', x) for x in todo) if m and m.group(3)]
                      + [int(re.match(r'^snrw(\d+)$', x).group(1)) for x in todo if x.startswith('snrw')]))

    def prep(train_mask):
        """standardise features and targets with the statistics of train_mask; build bases from train_mask only"""
        def z(A):
            sd = A[train_mask].std(0)
            # a column that is (nearly) constant in the training images is left unscaled instead of being multiplied by 1e8
            return (A - A[train_mask].mean(0)) / np.where(sd > 1e-6 * np.median(sd), sd + 1e-8, 1.0)
        Yt = z(Yall[tgt])
        if a.rank_shuffle:
            Yt = rank_shuffle(Yt, train_mask, a.rank_shuffle, 20261130 + f, a.shuffle_block)
        Xo = np.concatenate([z(Yall[o]) for o in others], axis=1)
        X = z(Xf)
        B = build_bases(Yt[train_mask], Xo[train_mask], concepts[train_mask], 100 + f, Pset)
        return X, Yt, B

    t0 = time.time()
    X1, Y1, B1 = prep(in_tr)       # inner phase: nothing from the inner-validation or test folds enters
    if not a.inner_only:
        X2, Y2, B2 = prep(full_tr)     # final phase: nothing from the test fold enters
    log('%s sub-%s f%d: bases built (%.0fs); cross-subject ridge lambda %g / %s; snr mu P256 [1,10,50,128] = %s' % (
        a.source, tgt, f, time.time() - t0, B1['xlam'], 'n/a' if a.inner_only else '%g' % B2['xlam'],
        np.round((B1 if a.inner_only else B2)['snr_mu_P256'][[0, 9, 49, 127]], 3).tolist()))
    T = lambda A: torch.tensor(A, dtype=torch.float32, device=dev)
    for arm in todo:
        V1, w1 = arm_metric(arm, B1)
        if not a.inner_only:
            V2, w2 = arm_metric(arm, B2)
        preds, rs, eps, lams, inners, curves = [], [], [], [], [], []
        for sd in seeds:
            # inner phase: choose epochs and readout ridge on the inner validation fold
            _, curve = train_run(T(X1[in_tr]), T(Y1[in_tr]), V1, w1, sd, max(ev_ep), set(ev_ep), T(X1[iv]), T(Y1[iv]), dev, a.lr)
            ie, il = np.unravel_index(int(np.argmax(curve)), curve.shape)
            best_ep, best_lam, inner_r = ev_ep[ie], il, float(curve[ie, il])
            if il in (0, len(LAMS_R) - 1) or ie in (0, len(ev_ep) - 1):
                log('  boundary hit: arm %s seed %d epoch-idx %d/%d lam-idx %d/%d' % (arm, sd, ie, len(ev_ep) - 1, il, len(LAMS_R) - 1))
            if a.inner_only:
                log('  %-10s [inner-only lr=%g seed %d] best epoch %d of grid %s, lam-idx %d, inner-val r %.4f; best-lam r by epoch %s' % (
                    arm, a.lr, sd, best_ep, ev_ep, il, inner_r, np.round(curve.max(1), 4).tolist()))
                continue
            # final phase on all training folds
            net, _ = train_run(T(X2[full_tr]), T(Y2[full_tr]), V2, w2, sd, best_ep, set(), None, None, dev, a.lr)
            net.eval()
            with torch.no_grad():
                P, = refit(net.hidden(T(X2[full_tr])), T(Y2[full_tr]), [net.hidden(T(X2[te]))])
                pt = P[best_lam]
                r = float(tcol_r(pt, T(Y2[te])).mean())
            preds.append(pt.cpu().numpy())
            rs.append(r)
            eps.append(best_ep)
            lams.append(best_lam)
            inners.append(inner_r)
            curves.append(curve)
        if a.inner_only:
            continue
        zs = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-12)
        pm = np.mean([zs(p) for p in preds], 0)      # equal weight per seed, independent of each seed's readout lambda and prediction scale (audit P1)
        r_ens = float(np.mean(colr(pm, Y2[te])))
        assert np.isfinite(pm).all() and np.isfinite(rs).all() and np.isfinite(inners).all(), 'non-finite result for %s: not written' % arm
        tmp = '%s.tmp%d.npz' % (outpath(arm)[:-4], os.getpid())      # write-then-rename: a killed process never leaves a half file
        np.savez_compressed(tmp, pred=pm.astype(np.float16), pred_seed=np.stack(preds).astype(np.float16), r_seed=np.array(rs), r_ens=r_ens,
                            best_epoch=np.array(eps), best_lam=np.array(lams), lams_r=np.array(LAMS_R), inner_r=np.array(inners),
                            inner_curve=np.stack(curves), test_idx=np.where(te)[0], y_te=(Y2[te].astype(np.float16) if a.rank_shuffle else np.zeros(1, np.float16)), test_names=np.array(common)[te], lr=a.lr,
                            cfg=np.array(cfg), env=np.array(env))
        os.replace(tmp, outpath(arm))
        log('  %-10s test r per seed %s  ensemble %.4f | epochs %s lam-idx %s inner-val r %s  (%.0fs)' % (
            arm, np.round(rs, 4).tolist(), r_ens, eps, lams, np.round(inners, 4).tolist(), time.time() - t0))
    log('THINGS_%s_DONE %s sub-%s f%d' % ('INNER_ONLY' if a.inner_only else 'TRAIN', a.source, tgt, f))


if __name__ == '__main__':
    main()
