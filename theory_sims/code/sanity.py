import sys, time
sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/code')
import numpy as np
import synlib as S
cfg = S.get_cfg()
t0 = time.time()
st = S.build_struct(cfg)
print('struct %.1fs' % (time.time() - t0))
t0 = time.time()
ds = S.make_dataset(cfg, 0, st)
P = S.prep(ds)
print('data %.1fs' % (time.time() - t0))
F = ds['F']
C = np.cov(F.T)
print('F cov diag range %.3f-%.3f, max |offdiag| %.3f' % (np.diag(C).min(), np.diag(C).max(), np.abs(C - np.diag(np.diag(C))).max()))
# target PC spectrum
Ytr = P['Ytr']
ev = np.sort(np.linalg.eigvalsh(np.cov(Ytr.T)))[::-1]
tot = ev.sum()
print('target PC shares: PC1 %.3f top10 %.3f top128 %.3f ; PC150 %.4f PC151 %.4f' % (ev[0]/tot, ev[:10].sum()/tot, ev[:128].sum()/tot, ev[149]/tot*1000, ev[150]/tot*1000))
# oracle ceiling: corr of noise-free signal with noisy y on big test
rc = S.colr(P['Sbg'], P['Ybg'])
print('oracle ceiling mean r (signal vs noisy y): %.4f  (per-output min/med/max %.3f %.3f %.3f)' % (rc.mean(), rc.min(), np.median(rc), rc.max()))
# mode readout recovery
Fhat = P['Sbg'] @ P['B'].T
rec = [np.corrcoef(Fhat[:, k], P['Fbg'][:, k])[0, 1] for k in range(cfg['r'])]
print('mode readout from noise-free signal: corr min %.4f mean %.4f' % (min(rec), np.mean(rec)))
# per-mode population ceiling (noisy)
print('rho2 profile k=1,8,16,32,64,128,150:', np.round(st['rho2'][[0,7,15,31,63,127,149]], 4))
# linear ridge from X (what could linear regression do?)
Xtr, Xva = P['Xtr'], P['Xva']
for lam in [1e2, 1e3, 1e4, 1e5]:
    Wr = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ (Ytr - Ytr.mean(0)))
    pv = Xva @ Wr
    print('linear ridge lam %g: val mean r %.4f' % (lam, S.colr(pv, P['Yva']).mean()))
# bases timing
t0 = time.time()
B = S.get_bases(P, 'sanity_s0', '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/bases', seed=0, force=True)
print('bases %.1fs; xlam %g; xcurve %s' % (time.time() - t0, B['xlam'], np.round(B['xcurve'], 4).tolist()))
mu = B['snr_mu_P256']
print('SNR mu[0,3,7,15,31,63,127,191]:', np.round(mu[[0,3,7,15,31,63,127,191]], 3))
# true SNR of the modes: rho2/(1-rho2)*2 (two replicates)
print('true mode SNR with n_rep=2 avg: ', np.round((2*st['rho2']/(1-st['rho2']))[[0,3,7,15,31,63,127]], 3))
