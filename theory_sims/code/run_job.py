# -*- coding: utf-8 -*-
"""run_job.py: one job = one world (cfg) x one data seed x one training-set size n; trains the listed arms with one training seed
(= data seed), appends one JSON line per arm to --out.  Bases are cached in sim/bases.
usage: OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 -I run_job.py --tag base --cfg '{}' --seed 0 --n 3000 --arms mse,pw32 --out FILE.jsonl
"""
import argparse
import json
import os
import sys
import time

SIM = '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim'
sys.path.insert(0, SIM + '/code')
import numpy as np                       # noqa: E402
import synlib as S                       # noqa: E402
import torch                             # noqa: E402

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))


def basis_diag(P, B, cfg, st):
    """how much of the planted (predictable) signal lies in the K-dim subspaces used by the PW and SNR losses"""
    Mt = P['Mt']                                        # q x r, standardised output directions of the modes
    w_sig = st['lam'] * st['rho2']                     # signal variance of each mode
    col2 = (Mt ** 2).sum(0)
    tot = float((w_sig * col2).sum())
    pred_order = np.argsort(-(st['rho2'] / (1 - st['rho2'])))
    out = {}
    for K in [8, 16, 32, 64, 128]:
        row = {}
        Qpw = B['pca_U'][:, :K]
        Qsn, _ = np.linalg.qr(B['snr_V_P256'][:, :K])
        for name, Qe in [('pw', Qpw), ('snr', Qsn)]:
            G = Qe.T @ Mt                               # K x r
            row['cap_' + name] = float((w_sig * (G ** 2).sum(0)).sum() / tot)
            Qv, _ = np.linalg.qr(Mt[:, :K])
            Qp, _ = np.linalg.qr(Mt[:, pred_order[:K]])
            row['ov_var_' + name] = float(np.linalg.norm(Qv.T @ Qe) ** 2 / K)
            row['ov_pred_' + name] = float(np.linalg.norm(Qp.T @ Qe) ** 2 / K)
        # best possible K-dim subspace containing whole modes: top-K modes by signal strength
        top = np.argsort(-(w_sig * col2))[:K]
        row['cap_best_modes'] = float((w_sig * col2)[top].sum() / tot)
        out[str(K)] = row
    # overlap of SNR and PC subspaces
    ov = {}
    for K in [8, 16, 32, 64, 128]:
        Qsn, _ = np.linalg.qr(B['snr_V_P256'][:, :K])
        ov[str(K)] = float(np.linalg.norm(B['pca_U'][:, :K].T @ Qsn) ** 2 / K)
    out['snr_pc_overlap'] = ov
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--cfg', default='{}')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--arms', required=True)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--out', required=True)
    ap.add_argument('--modes', action='store_true')
    ap.add_argument('--eval-epochs', default=None)
    ap.add_argument('--bases-only', action='store_true')
    ap.add_argument('--n-rep-cv', type=int, default=3)
    ap.add_argument('--lams-x', default=None)
    a = ap.parse_args()
    cfg = S.get_cfg(**json.loads(a.cfg))
    arms = a.arms.split(',') if a.arms else []
    for m in arms:
        S.parse_arm(m)
    ev_ep = [int(x) for x in a.eval_epochs.split(',')] if a.eval_epochs else [e for e in S.EVAL_EPOCHS if e <= a.epochs]
    if max(ev_ep) < a.epochs:
        ev_ep.append(a.epochs)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                j = json.loads(line)
                done.add((j['tag'], j['seed'], j['n'], j['arm'], j['lr']))
            except Exception:
                pass
    todo = [m for m in arms if (a.tag, a.seed, a.n, m, a.lr) not in done]
    key = '%s_s%d_n%d' % (S.cfg_key(cfg), a.seed, a.n)
    bpath = '%s/bases/bases_%s.npz' % (SIM, key)
    diagpath = '%s/bases/diag_%s.json' % (SIM, key)
    if not todo and not a.bases_only and os.path.exists(diagpath):
        S.log('nothing to do for %s seed %d n %d' % (a.tag, a.seed, a.n))
        return
    t0 = time.time()
    ds = S.make_dataset(cfg, a.seed)
    P = S.prep(ds, a.n)
    lams = [float(x) for x in a.lams_x.split(',')] if a.lams_x else None
    B = S.get_bases(P, key, SIM + '/bases', seed=a.seed, n_rep=(1 if a.n >= 6000 else a.n_rep_cv), lams=lams)
    st_ = ds['st']
    if not os.path.exists(diagpath):
        dg = basis_diag(P, B, cfg, st_)
        dg['xlam'] = float(B['xlam'])
        dg['xcurve'] = [float(x) for x in B['xcurve']]
        dg['snr_mu'] = [float(x) for x in B['snr_mu_P256'][:200]]
        json.dump(dg, open(diagpath, 'w'))
    if a.bases_only:
        S.log('bases ready for %s (%.0fs)' % (key, time.time() - t0))
        return
    P['U128'] = B['pca_U'][:, :128]
    XB = S.extra_bases(P, B, st_, cfg, a.seed) if any(m[:3] in ('orc', 'rnd') for m in todo) else None
    del ds
    S.log('%s seed %d n %d: data+bases %.0fs; arms %s' % (a.tag, a.seed, a.n, time.time() - t0, todo))
    for arm in todo:
        t1 = time.time()
        V = S.arm_metric(arm, B, XB)
        rec = S.train_run(P, V, a.seed, a.epochs, set(ev_ep), lr=a.lr, modes=a.modes)
        sel = S.select(rec)
        row = dict(tag=a.tag, seed=a.seed, n=a.n, arm=arm, lr=a.lr, epochs=a.epochs, eval_epochs=ev_ep, cfg_key=S.cfg_key(cfg), sel=sel,
                   val_r=np.round(rec['val_r'], 5).tolist(), best_li=rec['best_li'].tolist(), test_r=np.round(rec['test_r'], 5).tolist(),
                   big_r=np.round(rec['big_r'], 5).tolist(), big_rsig=np.round(rec['big_rsig'], 5).tolist(),
                   raw_big_r=np.round(rec['raw_big_r'], 5).tolist(), sec=time.time() - t1)
        if a.modes:
            row['mode_refit'] = np.round(rec['mode_refit'], 4).tolist()
            row['mode_raw'] = np.round(rec['mode_raw'], 4).tolist()
            row['pc_r'] = np.round(rec['pc_r'], 4).tolist()
        with open(a.out, 'a') as f:
            f.write(json.dumps(row) + '\n')
        S.log('  %-7s seed %d n %d lr %g: epoch %d li %d val %.4f test %.4f big %.4f bigsig %.4f raw %.4f  (%.0fs)%s' % (
            arm, a.seed, a.n, a.lr, sel['epoch'], sel['li'], sel['val'], sel['test'], sel['big'], sel['big_rsig'], sel['raw_big'], time.time() - t1,
            '  [BOUNDARY]' if sel['li'] in (0, len(S.LAMS_R) - 1) or sel['epoch'] in (ev_ep[0], ev_ep[-1]) else ''))


if __name__ == '__main__':
    main()
