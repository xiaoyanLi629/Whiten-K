# -*- coding: utf-8 -*-
"""an_basis.py: how informative are the K directions used by the PW and SNR losses?  Computed in the whitened top-256 PC coordinates, with the
planted population covariances (signal and noise) as ground truth:
  dir_r2(K)  = mean over the K directions of  w'Zs w / w'(Zs+Zn) w   (true predictable fraction of the direction's variance)
  capw(K)    = share of the whitened signal energy tr(Zs) that lies inside the span of the K directions
Compared: top-K PCs (PW), top-K estimated SNR directions (real pipeline), oracle SNR directions, random orthonormal directions."""
import json
import sys

sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/code')
import numpy as np
from scipy.linalg import eigh
import synlib as S
from mkjobs_worlds import W
from ana_lib import SIM

OUT = {}
Pn = 256
for w in ['T', 'P', 'S0', 'S2', 'Sx']:
    cfg = S.get_cfg(**W[w])
    key = S.cfg_key(cfg)
    st = S.build_struct(cfg)
    m = cfg['noise_mult']
    lam, rho2 = st['lam'], st['rho2']
    var_j = (st['M'] ** 2 * (lam * (rho2 + m * (1 - rho2)))).sum(1) + m * st['sig2']
    Mt = st['M'] / np.sqrt(var_j)[:, None]
    Csig = (Mt * (lam * rho2)) @ Mt.T
    Cnoi = (Mt * (lam * m * (1 - rho2))) @ Mt.T + np.diag(m * st['sig2'] / var_j)
    res = {K: {'pw': [], 'snr': [], 'orc': [], 'rnd': []} for K in (8, 16, 32, 64, 128)}
    res_cap = {K: {'pw': [], 'snr': [], 'orc': [], 'rnd': []} for K in (8, 16, 32, 64, 128)}
    for s in range(3):
        f = '%s/bases/bases_%s_s%d_n3000.npz' % (SIM, key, s)
        try:
            z = np.load(f)
        except Exception:
            continue
        U, ev = z['pca_U'][:, :Pn], z['pca_ev'][:Pn]
        Wh = U / np.sqrt(ev)
        Zs, Zn = Wh.T @ Csig @ Wh, Wh.T @ Cnoi @ Wh
        # coordinates of the estimated SNR directions in the whitened space
        Wsnr = (np.sqrt(ev)[:, None] * (U.T @ z['snr_V_P256']))            # 256 x 256
        # oracle SNR directions
        Zr = Zn + 1e-3 * np.trace(Zn) / Pn * np.eye(Pn)
        mu, Wv = eigh(Zs, Zr)
        Worc = Wv[:, np.argsort(mu)[::-1]]
        Qr, _ = np.linalg.qr(np.random.RandomState(7 + s).randn(Pn, Pn))
        bases = {'pw': np.eye(Pn), 'snr': Wsnr, 'orc': Worc, 'rnd': Qr}
        tr_s = np.trace(Zs)
        for K in res:
            for name, Bm in bases.items():
                D = Bm[:, :K]
                num = np.einsum('ik,ij,jk->k', D, Zs, D)
                den = np.einsum('ik,ij,jk->k', D, Zs + Zn, D)
                res[K][name].append(float(np.mean(num / den)))
                Qo, _ = np.linalg.qr(D)
                res_cap[K][name].append(float(np.trace(Qo.T @ Zs @ Qo) / tr_s))
    OUT[w] = {}
    print('\nworld %s' % w)
    print('   K    true predictable fraction of the K directions (mean)      share of whitened signal energy in their span')
    print('        PW(PC)   SNR(est)  SNR(oracle) random           PW      SNR(est)  oracle   random')
    for K in res:
        if not res[K]['pw']:
            continue
        a = {n: float(np.mean(v)) for n, v in res[K].items()}
        c = {n: float(np.mean(v)) for n, v in res_cap[K].items()}
        OUT[w][K] = {'dir_r2': a, 'capw': c}
        print('  %4d  %7.4f  %8.4f  %9.4f  %7.4f     %8.3f  %8.3f  %7.3f  %7.3f' % (K, a['pw'], a['snr'], a['orc'], a['rnd'], c['pw'], c['snr'], c['orc'], c['rnd']))
json.dump(OUT, open(SIM + '/out/results_basis.json', 'w'), indent=1)
