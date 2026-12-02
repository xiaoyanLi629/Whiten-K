#!/usr/bin/env python
"""(2026-11-13) output-space metrics for the trunk loss, from the cross-subject decomposition of br_xsub.py (training runs only, cross-fitted).

    python br_metric.py FOLD

For every subject the training targets are split into yx (what the other subjects predict: shared, stimulus-driven, attenuated) and the residual
y - yx (noise plus the idiosyncratic signal).  With C_sig = cov(yx) and C_res = cov(y - yx):
  snr_V, snr_mu   generalised eigenvectors C_sig v = mu C_res v, normalised v' C_res v = 1, sorted by mu (signal-to-noise ratio of the direction):
                  the directions in which the shared signal stands out most against the noise, in noise-whitened coordinates
  gls             C_res^(-1/2): the full noise-whitening transform (Mahalanobis / generalised least squares loss)
Written to outputs/omni/arch/xsub/metric_f{F}.npy.  Printed: the spectrum of mu and how the leading directions relate to the principal components."""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_tribe as T

fb = int(sys.argv[1])
KMAX = 512
OUTD = T.ROOT / 'project_3/outputs/omni/arch/xsub'
S, O, NT = len(T.SUBJECTS), T.N_OUT, T.N_TRIM
torch.set_grad_enabled(False)
t0 = time.time()
feats = T.load_features(['audio'])
data = T.Data(['audio'], feats, set(feats['audio']['train']))
keys = sorted(data.n)
train_keys = [k for k in keys if not T.in_fold(k[0], fb)]
yx = np.load(OUTD / f'xsub_f{fb}_yx.npy', allow_pickle=True).item()
st = np.load(OUTD / f'xsub_f{fb}_stats.npy', allow_pickle=True).item()
D = torch.float64
snrV, snrmu, gls = np.zeros((S, O, KMAX), np.float32), np.zeros((S, KMAX), np.float32), np.zeros((S, O, O), np.float32)
for j, s in enumerate(T.SUBJECTS):
    Cx, Cr, Cy, sx, sr, sy, cnt = torch.zeros(O, O, dtype=D), torch.zeros(O, O, dtype=D), torch.zeros(O, O, dtype=D), torch.zeros(O, dtype=D), torch.zeros(O, dtype=D), torch.zeros(O, dtype=D), 0
    for k in train_keys:
        nm = f'{k[0]}|{k[1]}'
        if s not in data.y[k] or not st['has'][nm][j]:
            continue
        y = data.y[k][s][NT:-NT].double()
        x = torch.from_numpy(yx[nm][s][NT:-NT].astype(np.float64))
        r = y - x
        Cx += x.T @ x; Cr += r.T @ r; Cy += y.T @ y; sx += x.sum(0); sr += r.sum(0); sy += y.sum(0); cnt += len(y)
    Cx = Cx / cnt - torch.outer(sx / cnt, sx / cnt)
    Cr = Cr / cnt - torch.outer(sr / cnt, sr / cnt)
    Cy = Cy / cnt - torch.outer(sy / cnt, sy / cnt)
    L = torch.linalg.cholesky(Cr + 1e-6 * torch.eye(O, dtype=D))
    Li = torch.linalg.inv(L)
    mu, U = torch.linalg.eigh(Li @ Cx @ Li.T)
    mu, U = mu.flip(0), U.flip(1)
    V = Li.T @ U                                                  # V' Cr V = I, V' Cx V = diag(mu)
    e, Ev = torch.linalg.eigh(Cr)
    G = Ev @ torch.diag(e.clamp_min(1e-6).rsqrt()) @ Ev.T
    snrV[j], snrmu[j], gls[j] = V[:, :KMAX].float().numpy(), mu[:KMAX].float().numpy(), G.float().numpy()
    ey, Ey = torch.linalg.eigh(Cy)
    Ey = Ey.flip(1)                                               # principal components of the responses
    # how much of the span of the first K snr directions lies in the span of the first K principal components
    ov = {}
    for K in (32, 128):
        Qv = torch.linalg.qr(V[:, :K])[0]
        ov[K] = float(((Ey[:, :K].T @ Qv) ** 2).sum() / K)
    sig_share = [float((mu[:K] / (1 + mu[:K])).sum() / (mu / (1 + mu)).sum()) for K in (32, 64, 128, 256)]
    print(f'sub-0{s}: {cnt} rows | mu (signal/noise of the direction): first {np.round(mu[:5].numpy(), 2).tolist()}, at 32/64/128/256/512 {[round(float(mu[i - 1]), 3) for i in (32, 64, 128, 256, 512)]} | '
          f'directions with mu > 1: {int((mu > 1).sum())}, > 0.3: {int((mu > 0.3).sum())}, > 0.1: {int((mu > 0.1).sum())} | overlap of the first K snr directions with the first K principal components: {ov} | '
          f'share of sum(mu/(1+mu)) in the first 32/64/128/256: {np.round(sig_share, 3).tolist()} | trace shared {float(Cx.diagonal().sum()):.1f}, residual {float(Cr.diagonal().sum()):.1f} ({time.time() - t0:.0f}s)', flush=True)
np.save(OUTD / f'metric_f{fb}.npy', dict(snr_V=snrV, snr_mu=snrmu, gls=gls))
print('METRIC_DONE', flush=True)
