# -*- coding: utf-8 -*-
"""synlib.py: synthetic multi-output regression benchmark mimicking the THINGS pipeline of things_train.py.

World (all parameters in cfg):
  inputs     X = (Z * sqrt(s)) Qx^T, Z ~ N(0,I_d), s_j ~ j^-kappa (decaying PC spectrum), then each column standardised (train stats)
  modes      r latent modes with unit-variance, mutually uncorrelated, deterministic functions F_k(x) of the input
             (a mix of a linear and a GELU-teacher part; the signal energy over input PCs decays like j^-beta)
  targets    y = M (S + E) + sigma * eta,  S_k = sqrt(lam_k rho2_k) F_k,  E_k ~ N(0, noise_mult lam_k (1-rho2_k))  (mode noise)
             M = diag(g) A (A: random orthonormal q x r), eta isotropic output noise with heterogeneous per-output variance
             lam_k ~ k^-alpha (total variance of mode k at noise_mult = 1), rho2_k = population predictability of mode k from x
  replicates R^(s) = M_s (S + E^(s)) + sigma_s * eta^(s), s = 1..n_rep, independent mixings and noise: stand-ins for other subjects
  every output (target and replicate columns) is standardised with training statistics

The bases (PCs, SNR directions in the whitened top-P PC subspace) are computed with the functions copied from things_train.py
(_cv_paths, ridge_cf, build_bases); only the concept grouping is replaced by plain random folds.
"""
import hashlib
import json
import os
import re
import time

import numpy as np
from scipy.linalg import eigh      # must be imported BEFORE torch (OMP error with a conda scipy), as in things_train.py
import torch
import torch.nn as nn

HID = 1024
LAMS_X = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
LAMS_R = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
HT = 256     # teacher hidden width

DEFAULT = dict(
    d=384, q=1000, r=150, n_train=12000, n_val=800, n_test=800, n_big=3200,
    kappa=1.0, beta=0.75, nl_frac=0.3,
    alpha=1.0, mode_var=0.85,
    rho_max=0.5, rho_min=0.01, rho_kind='power', rho_const=0.17, rho_kc=40.0, rho_p=3.0, couple='coupled', jitter_sd=1.0, rj_s=2.0,
    noise_mult=1.0, gain_sd=0.3, noise_sd=0.6, n_rep=2,
    struct_seed=1234,
)


def log(m):
    print(time.strftime('%H:%M:%S') + ' ' + m, flush=True)


def get_cfg(**kw):
    c = dict(DEFAULT)
    c.update(kw)
    return c


def cfg_key(cfg):
    keys = ['n_train', 'd', 'q', 'r', 'kappa', 'beta', 'nl_frac', 'alpha', 'mode_var', 'rho_max', 'rho_min', 'rho_kind', 'rho_const', 'rho_kc', 'rho_p', 'couple', 'jitter_sd', 'rj_s',
            'noise_mult', 'gain_sd', 'noise_sd', 'n_rep', 'struct_seed']
    s = json.dumps({k: cfg[k] for k in keys}, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:10]


# ------------------------------------------------------------------ world structure
def _orth(rs, n, k):
    Q, _ = np.linalg.qr(rs.randn(n, k))
    return Q[:, :k]


def rho2_profile(cfg, rs):
    """population predictability of each mode (variance order = index order).  shape: power | knee | const; couple: coupled | shuffle | jitter"""
    r = cfg['r']
    k = np.arange(1, r + 1, dtype=float)
    shape = cfg['rho_kind']
    if shape == 'power':
        base = cfg['rho_max'] * (cfg['rho_min'] / cfg['rho_max']) ** (np.log(k) / np.log(max(r, 2)))
    elif shape == 'knee':
        base = cfg['rho_max'] / (1.0 + (k / cfg['rho_kc']) ** cfg['rho_p'])
        base = np.maximum(base, cfg['rho_min'])
    elif shape == 'const':
        base = np.full(r, cfg['rho_const'])
    else:
        raise ValueError(shape)
    cp = cfg['couple']
    if cp == 'coupled':
        return base
    if cp == 'shuffle':
        return base[rs.permutation(r)]
    if cp == 'rankjit':
        zz = rs.randn(r)
        order = np.argsort(np.log(k) + cfg['rj_s'] * zz)
        out = np.empty(r)
        out[order] = np.sort(base)[::-1]
        return out
    if cp == 'jitter':
        j = base * np.exp(cfg['jitter_sd'] * rs.randn(r))
        return np.clip(j, 0.002, 0.9)
    raise ValueError(cp)


def build_struct(cfg):
    rs = np.random.RandomState(cfg['struct_seed'])
    d, q, r = cfg['d'], cfg['q'], cfg['r']
    st = dict()
    s = np.arange(1, d + 1, dtype=float) ** (-cfg['kappa'])
    st['s'] = s * d / s.sum()
    st['Qx'] = _orth(rs, d, d)
    st['a'] = np.arange(1, d + 1, dtype=float) ** (-cfg['beta'] / 2.0)
    st['W'] = rs.randn(r, d)
    st['V'] = rs.randn(HT, d)
    st['T'] = rs.randn(r, HT)
    # teacher normalisation constants from a Monte-Carlo sample
    Zmc = rs.randn(60000, d)
    lin, nl = _teacher_parts(st, Zmc)
    st['lin_sd'] = lin.std(0)
    st['nl_mu'], st['nl_sd'] = nl.mean(0), nl.std(0)
    raw = _teacher_raw(st, cfg, Zmc)
    st['raw_mu'] = raw.mean(0)
    C = np.cov((raw - st['raw_mu']).T)
    w, U = np.linalg.eigh(C)
    st['Cw'] = (U / np.sqrt(np.maximum(w, 1e-9))) @ U.T      # C^{-1/2}
    # mode variances and predictabilities
    kk = np.arange(1, r + 1, dtype=float)
    lam = kk ** (-cfg['alpha'])
    st['lam'] = lam * (q * cfg['mode_var']) / lam.sum()
    st['rho2'] = rho2_profile(cfg, rs)
    # output side
    st['A'] = _orth(rs, q, r)
    st['g'] = np.exp(cfg['gain_sd'] * rs.randn(q))
    st['g'] /= np.sqrt(np.mean(st['g'] ** 2))
    st['M'] = st['g'][:, None] * st['A']
    iso = np.exp(cfg['noise_sd'] * rs.randn(q))
    st['sig2'] = (1 - cfg['mode_var']) * iso / iso.mean()
    st['Mrep'], st['sig2rep'] = [], []
    for _ in range(cfg['n_rep']):
        gr = np.exp(cfg['gain_sd'] * rs.randn(q))
        gr /= np.sqrt(np.mean(gr ** 2))
        st['Mrep'].append(gr[:, None] * _orth(rs, q, r))
        ir = np.exp(cfg['noise_sd'] * rs.randn(q))
        st['sig2rep'].append((1 - cfg['mode_var']) * ir / ir.mean())
    return st


def _gelu(x):
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _teacher_parts(st, Z):
    u = Z * st['a']
    lin = u @ st['W'].T                                   # (n, r) unnormalised
    h = _gelu(u @ st['V'].T / np.sqrt(np.sum(st['a'] ** 2)))
    nl = h @ st['T'].T
    return lin, nl


def _teacher_raw(st, cfg, Z):
    lin, nl = _teacher_parts(st, Z)
    return np.sqrt(1 - cfg['nl_frac']) * lin / st['lin_sd'] + np.sqrt(cfg['nl_frac']) * (nl - st['nl_mu']) / st['nl_sd']


def teacher(st, cfg, Z):
    """unit-variance, mutually uncorrelated mode functions of the whitened latent input"""
    return (_teacher_raw(st, cfg, Z) - st['raw_mu']) @ st['Cw']


# ------------------------------------------------------------------ data
def make_dataset(cfg, seed, st=None):
    """returns dict of raw (unstandardised) arrays for train/val/test/big plus replicates for train"""
    st = st or build_struct(cfg)
    nt, nv, ne, nb = cfg['n_train'], cfg['n_val'], cfg['n_test'], cfg['n_big']
    N = nt + nv + ne + nb
    rs = np.random.RandomState(7919 * (seed + 1) + 17)
    d, q, r = cfg['d'], cfg['q'], cfg['r']
    Z = rs.randn(N, d)
    X = ((Z * np.sqrt(st['s'])) @ st['Qx'].T).astype(np.float32)
    F = teacher(st, cfg, Z).astype(np.float32)
    del Z
    lam, rho2, m = st['lam'], st['rho2'], cfg['noise_mult']
    S = F.astype(np.float64) * np.sqrt(lam * rho2)
    E = rs.randn(N, r) * np.sqrt(m * lam * (1 - rho2))
    Y = ((S + E) @ st['M'].T).astype(np.float32)
    Y += (rs.randn(N, q) * np.sqrt(m * st['sig2'])).astype(np.float32)
    Ysig = (S @ st['M'].T).astype(np.float32)
    reps = []
    for s_ in range(cfg['n_rep']):
        Er = rs.randn(nt, r) * np.sqrt(m * lam * (1 - rho2))
        Rr = ((S[:nt] + Er) @ st['Mrep'][s_].T).astype(np.float32)
        Rr += (rs.randn(nt, q) * np.sqrt(m * st['sig2rep'][s_])).astype(np.float32)
        reps.append(Rr)
    R = np.concatenate(reps, axis=1)
    del reps
    sl = dict(tr=slice(0, nt), va=slice(nt, nt + nv), te=slice(nt + nv, nt + nv + ne), bg=slice(nt + nv + ne, N))
    return dict(X=X, Y=Y, Ysig=Ysig, F=F, R=R, sl=sl, cfg=cfg, st=st, seed=seed)


def prep(ds, n=None):
    """standardise with the statistics of the first n training rows (n = all by default)"""
    cfg, st, sl = ds['cfg'], ds['st'], ds['sl']
    n = n or cfg['n_train']

    def z(A, ref):
        mu, sd = ref.mean(0), ref.std(0)
        return ((A - mu) / (sd + 1e-12)).astype(np.float32)
    out = dict(n=n)
    Xtr_raw, Ytr_raw = ds['X'][sl['tr']][:n].astype(np.float64), ds['Y'][sl['tr']][:n].astype(np.float64)
    Rtr_raw = ds['R'][:n].astype(np.float64)
    sdY = Ytr_raw.std(0)
    muY = Ytr_raw.mean(0)
    for key in ['tr', 'va', 'te', 'bg']:
        X, Y, Ys = ds['X'][sl[key]].astype(np.float64), ds['Y'][sl[key]].astype(np.float64), ds['Ysig'][sl[key]].astype(np.float64)
        F = ds['F'][sl[key]]
        if key == 'tr':
            X, Y, Ys, F = X[:n], Y[:n], Ys[:n], F[:n]
        out['X' + key] = z(X, Xtr_raw)
        out['Y' + key] = ((Y - muY) / sdY).astype(np.float32)
        out['S' + key] = ((Ys - muY) / sdY).astype(np.float32)        # noise-free standardised signal
        out['F' + key] = F
    out['Ytr64'] = (Ytr_raw - muY) / sdY                              # float64 copies for the base builder
    out['Rtr64'] = (Rtr_raw - Rtr_raw.mean(0)) / (Rtr_raw.std(0) + 1e-12)
    Mt = st['M'] / sdY[:, None]
    out['B'] = np.linalg.pinv(Mt).astype(np.float32)                  # (r, q): least-squares readout of the true modes
    out['Mt'] = Mt
    out['sdY'] = sdY
    return out


# ------------------------------------------------------------------ bases (copied from things_train.py, grouping replaced)
def colr(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / (np.sqrt((a * a).sum(0) * (b * b).sum(0)) + 1e-12)


def _cv_paths(Xtr, Ytr, groups_tr, seed, lams):
    """out-of-fold ridge predictions for every lambda; dual form as in things_train.py, primal form when a fold has more rows than columns (same solution)"""
    tc = np.array(sorted(set(groups_tr)))
    inner = {c: i % 5 for i, c in enumerate(tc[np.random.RandomState(seed).permutation(len(tc))])}
    g = np.array([inner[c] for c in groups_tr])
    P = np.zeros((len(lams), len(Ytr), Ytr.shape[1]))
    for k in range(5):
        a, b = g != k, g == k
        if a.sum() > Xtr.shape[1] + 200:
            C = Xtr[a].T @ Xtr[a]
            w, Q = eigh(C)
            w = np.maximum(w, 0)
            QtXY = Q.T @ (Xtr[a].T @ Ytr[a])
            XbQ = Xtr[b] @ Q
            for i, lam in enumerate(lams):
                P[i, b] = XbQ @ (QtXY / (w + lam)[:, None])
            continue
        K = Xtr[a] @ Xtr[a].T
        w, Q = eigh(K)
        w = np.maximum(w, 0)
        QtY = Q.T @ Ytr[a]
        KxQ = (Xtr[b] @ Xtr[a].T) @ Q
        for i, lam in enumerate(lams):
            P[i, b] = KxQ @ (QtY / (w + lam)[:, None])
    return P


def ridge_cf(Xtr, Ytr, groups_tr, seed, n_rep=3, lams=None):
    lams = lams or LAMS_X
    Ps = [_cv_paths(Xtr, Ytr, groups_tr, seed + 1000 * r, lams) for r in range(n_rep)]
    curve = np.mean([[float(np.mean(colr(P[i], Ytr))) for i in range(len(lams))] for P in Ps], 0)
    best = int(np.argmax(curve))
    return np.mean([P[best] for P in Ps], 0), lams[best], curve


def build_bases(Ytr, Xo_tr, groups_tr, seed, Pset=(256,), n_rep=3, lams=None):
    ev, U = eigh(np.cov(Ytr.T))
    o = np.argsort(ev)[::-1]
    ev, U = np.maximum(ev[o], 1e-9), U[:, o]
    Pcf, lam, curve = ridge_cf(Xo_tr, Ytr, groups_tr, seed, n_rep=n_rep, lams=lams)
    out = dict(pca_ev=ev, pca_U=U, xlam=lam, xcurve=np.array(curve))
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


def get_bases(P, ds_key, cache_dir, Pset=(256,), n_rep=3, lams=None, seed=0, force=False):
    """P: output of prep(); bases cached as npz keyed by ds_key; a lock file keeps two processes from building the same basis"""
    path = os.path.join(cache_dir, 'bases_%s.npz' % ds_key)
    lock = path + '.lock'
    t_wait = time.time()
    while not force:
        if os.path.exists(path):
            z = np.load(path)
            return {k: z[k] for k in z.files}
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if time.time() - t_wait > 240 or (os.path.exists(lock) and time.time() - os.path.getmtime(lock) > 400):
                break
            time.sleep(3)
    t0 = time.time()
    try:
        groups = np.arange(P['n'])
        B = build_bases(P['Ytr64'], P['Rtr64'], groups, 100 + seed, Pset, n_rep, lams)
        log('bases %s built in %.0fs (xlam %g, snr mu[0,9,49,127] = %s)' % (
            ds_key, time.time() - t0, B['xlam'], np.round(B['snr_mu_P%d' % Pset[0]][[0, 9, 49, 127]], 3).tolist()))
        tmp = path + '.tmp%d.npz' % os.getpid()
        np.savez(tmp, **B)
        os.replace(tmp, path)
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass
    return B


# ------------------------------------------------------------------ arms
def extra_bases(P, B, st, cfg, seed, Pn=256):
    """oracle SNR basis (true population signal / noise covariances inside the same whitened top-P PC subspace) and a random orthonormal
    basis of the same whitened subspace (negative control: whitening without any predictability information)"""
    Mt = P['Mt']
    m = cfg['noise_mult']
    lam, rho2 = st['lam'], st['rho2']
    Csig = (Mt * (lam * rho2)) @ Mt.T
    Ctot = (Mt * (lam * (rho2 + m * (1 - rho2)))) @ Mt.T + np.diag(m * st['sig2'] / P['sdY'] ** 2)
    Cres = Ctot - Csig
    Wh = B['pca_U'][:, :Pn] / np.sqrt(B['pca_ev'][:Pn])
    Zs, Zr = Wh.T @ Csig @ Wh, Wh.T @ Cres @ Wh
    Zr = Zr + 1e-3 * np.trace(Zr) / Pn * np.eye(Pn)
    mu, Wv = eigh(Zs, Zr)
    o = np.argsort(mu)[::-1]
    rs = np.random.RandomState(5000 + seed)
    Qr, _ = np.linalg.qr(rs.randn(Pn, Pn))
    return dict(orc_V=Wh @ Wv[:, o], orc_mu=mu[o], rnd_V=Wh @ Qr)


def parse_arm(arm):
    if arm == 'mse':
        return 'mse', 0, 0
    m = re.match(r'^(pw|snr|orc|rnd)(\d+)(?:p(\d+))?$', arm)
    if m is None:
        raise ValueError('bad arm %r' % arm)
    fam, K, Pn = m.group(1), int(m.group(2)), int(m.group(3) or 256)
    if fam != 'pw' and K > Pn:
        raise ValueError('K > P')
    return fam, K, Pn


def arm_metric(arm, B, X=None):
    fam, K, Pn = parse_arm(arm)
    if fam == 'mse':
        return None
    if fam == 'pw':
        return B['pca_U'][:, :K] / np.sqrt(B['pca_ev'][:K])
    if fam == 'snr':
        return B['snr_V_P%d' % Pn][:, :K]
    if fam == 'orc':
        return X['orc_V'][:, :K]
    return X['rnd_V'][:, :K]


# ------------------------------------------------------------------ model and training (as in things_train.py)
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


def refit_factors(Htr, Ytr):
    mh, my = Htr.mean(0), Ytr.mean(0)
    A, Yc = Htr - mh, Ytr - my
    w, Q = torch.linalg.eigh(A.T @ A)
    QtAY = Q.T @ (A.T @ Yc)
    return mh, my, w, Q, QtAY


def refit_pred(fac, H, lam):
    mh, my, w, Q, QtAY = fac
    return ((H - mh) @ Q) @ (QtAY / (w + lam).unsqueeze(1)) + my


def ccol(a, b):
    """column-wise correlation of numpy/torch float arrays a, b (n x k)"""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / ((a * a).sum(0) * (b * b).sum(0)).sqrt().clamp_min(1e-12)


EVAL_EPOCHS = [1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80, 100]


def train_run(P, V, seed, epochs, eval_epochs, lr=1e-3, modes=False, npc=128, bs=256):
    """Trains one arm; at every eval epoch refits the readout (ridge, 7 lambdas, chosen on validation).  Returns dict of per-epoch arrays."""
    T = lambda A: torch.tensor(A, dtype=torch.float32)
    Xtr, Ytr, Xva, Yva, Xte, Yte, Xbg, Ybg = [T(P[k]) for k in ['Xtr', 'Ytr', 'Xva', 'Yva', 'Xte', 'Yte', 'Xbg', 'Ybg']]
    Sbg = T(P['Sbg'])
    Fbg = T(P['Fbg'])
    Bm = T(P['B'])                       # (r, q)
    Upc = T(P['U128'])                   # (q, 128) PC directions of the training targets
    torch.manual_seed(seed)
    net = Net(Xtr.shape[1], Ytr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    n = Xtr.shape[0]
    Vt = None if V is None else torch.tensor(V, dtype=torch.float32)
    E = len(eval_epochs)
    nl = len(LAMS_R)
    rec = dict(eval_epochs=sorted(eval_epochs), val_r=np.zeros((E, nl)), best_li=np.zeros(E, int), test_r=np.zeros(E), big_r=np.zeros(E),
               big_rsig=np.zeros(E), raw_big_r=np.zeros(E))
    if modes:
        rec['mode_refit'] = np.zeros((E, Bm.shape[0]))
        rec['mode_raw'] = np.zeros((E, Bm.shape[0]))
        rec['pc_r'] = np.zeros((E, npc))
    ei = 0
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            err = Ytr[idx] - net(Xtr[idx])
            loss = (err ** 2).mean() if Vt is None else ((err @ Vt) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep in eval_epochs:
            net.eval()
            with torch.no_grad():
                Htr = net.hidden(Xtr)
                fac = refit_factors(Htr, Ytr)
                Hva = net.hidden(Xva)
                vr = [float(tcol_r(refit_pred(fac, Hva, lam), Yva).mean()) for lam in LAMS_R]
                li = int(np.argmax(vr))
                rec['val_r'][ei] = vr
                rec['best_li'][ei] = li
                lam = LAMS_R[li]
                Pte = refit_pred(fac, net.hidden(Xte), lam)
                rec['test_r'][ei] = float(tcol_r(Pte, Yte).mean())
                Hbg = net.hidden(Xbg)
                Pbg = refit_pred(fac, Hbg, lam)
                rec['big_r'][ei] = float(tcol_r(Pbg, Ybg).mean())
                rec['big_rsig'][ei] = float(tcol_r(Pbg, Sbg).mean())
                Rbg = net.fc2(Hbg)                     # raw readout of the trained network (dropout off)
                rec['raw_big_r'][ei] = float(tcol_r(Rbg, Ybg).mean())
                if modes:
                    rec['mode_refit'][ei] = ccol(Pbg @ Bm.T, Fbg).numpy()
                    rec['mode_raw'][ei] = ccol(Rbg @ Bm.T, Fbg).numpy()
                    rec['pc_r'][ei] = ccol(Pbg @ Upc, Ybg @ Upc).numpy()
            ei += 1
    return rec


def select(rec):
    """epoch and lambda chosen on validation only"""
    vr = rec['val_r']
    e = int(np.argmax(vr.max(1)))
    li = int(rec['best_li'][e])
    return dict(e_idx=e, epoch=int(rec['eval_epochs'][e]), li=li, val=float(vr[e, li]), test=float(rec['test_r'][e]), big=float(rec['big_r'][e]),
                big_rsig=float(rec['big_rsig'][e]), raw_big=float(rec['raw_big_r'][e]))
