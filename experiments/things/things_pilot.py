# -*- coding: utf-8 -*-
"""things_pilot.py (2026-11-29): the two steps that the pre-registration amendment allows before the main run.
Both use ONLY the inner split of (target sub-06, outer fold 4): inner-train = folds 1,2,3 and inner-validation = fold 0; the
outer test fold 4 is never touched, and no arm other than plain MSE is trained.

 A. alignment check: dual ridge from the image features to the 1000 parcel responses, scored on the inner-validation fold,
    against a control with the feature rows shuffled across images.  r clearly above the control means that images and
    responses are paired correctly.  It is not used for any design decision.
 B. learning-rate pilot (amendment, point five): MSE arm, lr in {1e-3, 3e-4, 1e-4}, epoch grid of the pre-registration;
    the lr is chosen so that the best epoch is not at a grid boundary (2 or 100) for both feature sources; the same lr is then
    used for every arm.
usage: python3 -I things_pilot.py PARC_DIR FEAT_DIR OUT_JSON
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from things_train import Net, load_parc, refit, tcol_r, colr, LAMS_R  # noqa: E402

torch.set_num_threads(8)
PARC, FEAT, OUT = sys.argv[1:4]
EVAL = [2, 4, 6, 8, 10, 15, 20, 30, 40, 60, 80, 100]
LRS = tuple(float(x) for x in os.environ.get('PILOT_LRS', '1e-3,3e-4,1e-4').split(','))
SKIP_ALIGN = os.environ.get('SKIP_ALIGN') == '1'
common, Yall, concepts, fold = load_parc(PARC)
tgt, f = '06', 4
te, iv = fold == f, fold == (f + 1) % 5
in_tr = ~te & ~iv
print('inner-train %d images, inner-validation %d images (fold %d); outer test fold %d untouched' % (in_tr.sum(), iv.sum(), (f + 1) % 5, f), flush=True)


def z(A):
    return (A - A[in_tr].mean(0)) / (A[in_tr].std(0) + 1e-8)


Y = z(Yall[tgt])
res = {}
for source in ('clipL', 'dinov2L'):
    fz = np.load('%s/%s.npz' % (FEAT, source))
    fx = {n: i for i, n in enumerate(fz['names'].tolist())}
    X = z(fz['X'][[fx[n] for n in common]].astype(np.float64))
    # ---- A. alignment check by ridge
    Xtr, Xv = X[in_tr], X[iv]
    out = {}
    for tag, perm in (() if SKIP_ALIGN else (('aligned', np.arange(in_tr.sum())), ('shuffled', np.random.RandomState(0).permutation(in_tr.sum())))):
        Kt = Xtr[perm] @ Xtr[perm].T
        w, Q = np.linalg.eigh(Kt)
        QtY = Q.T @ Y[in_tr]
        KxQ = (Xv @ Xtr[perm].T) @ Q
        best = max(((float(np.mean(colr(KxQ @ (QtY / (np.maximum(w, 0) + lam)[:, None]), Y[iv]))), lam) for lam in (1e2, 1e3, 1e4, 1e5, 1e6)))
        out[tag] = best
    res[source] = {}
    if not SKIP_ALIGN:
        print('%s ridge on inner-validation: aligned r %.4f (lambda %g) | shuffled-features control r %.4f' % (source, out['aligned'][0], out['aligned'][1], out['shuffled'][0]), flush=True)
        res[source] = {'ridge_aligned_r': out['aligned'][0], 'ridge_shuffled_r': out['shuffled'][0]}
    # ---- B. learning-rate pilot, MSE arm
    Xt, Yt, Xe, Ye = [torch.tensor(a, dtype=torch.float32) for a in (X[in_tr], Y[in_tr], X[iv], Y[iv])]
    for lr in LRS:
        torch.manual_seed(0)
        net = Net(Xt.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
        curve = []
        t0 = time.time()
        for ep in range(1, max(EVAL) + 1):
            net.train()
            perm = torch.randperm(Xt.shape[0])
            for i in range(0, Xt.shape[0], 256):
                idx = perm[i:i + 256]
                loss = ((Yt[idx] - net(Xt[idx])) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if ep in EVAL:
                net.eval()
                with torch.no_grad():
                    P, = refit(net.hidden(Xt), Yt, [net.hidden(Xe)])
                    curve.append([float(tcol_r(P[k], Ye).mean()) for k in range(len(LAMS_R))])
        curve = np.array(curve)
        ie, il = np.unravel_index(int(np.argmax(curve)), curve.shape)
        res[source]['lr_%g' % lr] = dict(best_epoch=EVAL[ie], best_lambda_index=int(il), best_r=float(curve[ie, il]), r_by_epoch_at_best_lambda=[round(float(v), 4) for v in curve[:, il]])
        print('%s lr %g: best epoch %d (grid %s), lambda idx %d, inner-val r %.4f | r by epoch %s  (%.0fs)' % (
            source, lr, EVAL[ie], 'BOUNDARY' if EVAL[ie] in (EVAL[0], EVAL[-1]) else 'interior', il, curve[ie, il], np.round(curve[:, il], 3).tolist(), time.time() - t0), flush=True)
# rule of the amendment: the largest lr whose best epoch is interior for both sources
ok = [lr for lr in LRS if all(res[s]['lr_%g' % lr]['best_epoch'] not in (EVAL[0], EVAL[-1]) for s in ('clipL', 'dinov2L'))]
res['chosen_lr'] = ok[0] if ok else None
res['rule'] = 'largest lr in {1e-3,3e-4,1e-4} whose best epoch is not at the grid boundary for both sources'
json.dump(res, open(OUT, 'w'), indent=1)
print('CHOSEN LEARNING RATE:', res['chosen_lr'], '| candidates passing the rule:', ok)
print('PILOT_DONE')
