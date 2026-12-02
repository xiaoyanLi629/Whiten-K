#!/usr/bin/env python
"""an_perdir.py (2026-11-29): in which target directions do the two whitened training losses (PCA-white-128, SNR-128) beat plain MSE on held-out folds?

    python outputs/tournament/co/gpu3/run_with_fold8.py an_perdir.py FOLD    FOLD in 5, 7, 2, 8 (the wrapper only matters for fold 8: it patches train_tribe.in_fold)
    python scripts/omni/an_perdir.py --combine                               merges perdir_f*.json into perdir_all.json and prints the mean over folds

CPU only.  Read-only except for its own output directory outputs/omni/arch/perdir/ (perdir_f<F>.json, perdir_all.json).

Models: plain MSE (ea_mse), PCA-white 12 epochs (ea_pw12), SNR 12 epochs (ea_full, em_t on fold 5); seeds 0, 1, 2; the held-out prediction file of every (model, fold, seed)
is chosen with the rule of run_batt.run_path (K0 file if it exists, else the original run when its selected ridge strength was 0 for every subject).  Loading, trimming
(N_TRIM = 5 at both ends of every run), the unit-std 3-seed ensemble and the headline metric are those of pe_battery.py (imported, not copied).  The headline is
re-computed first and compared with the expected values; the script stops if it does not agree to 3 decimals.

Bases (per subject, from the TRAINING runs of the fold, standardised units, trimmed rows, exactly as an_dss_overlap.py / br_xsub.py load them):
  pca  principal components of the covariance of the subject's own training targets, ranked by variance (1000 components)
  snr  the first 512 columns of snr_V of outputs/omni/arch/xsub/metric_f<F>.npy (generalised eigenvectors C_sig v = mu C_res v, v' C_res v = 1)
For every direction k the Pearson correlation r_k between the projection of the held-out prediction and of the held-out truth is taken over all held-out rows
(runs concatenated after trimming), then averaged within rank bins and over the four subjects.  Two representations of the pair (prediction, truth):
  unit  the headline representation: every parcel of the 3-seed unit-std ensemble AND of the truth standardised on the held-out rows.  With it the headline mean r is
        exactly (1/1000) * sum_k Cov(zp_k, zy_k) for the orthonormal PCA basis, so the gain can be attributed to rank bins (reported as 'attribution').
  raw   the mean of the three seeds in the model's own output units against the truth in training units (y / std of the training rows), no per-parcel rescaling.
Intervals are a paired cluster bootstrap over runs (Friends folds) or stimulus segments, both viewings together, stratified by film (film folds), as in pe_battery;
they ignore seed noise (the three seeds are fixed).  A per-seed table (single seeds, same seed against same seed) gives a feeling for the seed noise of the bin differences."""
import os, sys, re, json, time, argparse
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, os.environ.get('TRIBE_THREADS', '16'))
os.environ.setdefault('TRIBE_THREADS', '16')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import pe_battery as PB

OUT = PB.ARCH / 'perdir'
XSUB = PB.ARCH / 'xsub'
TRIBE = PB.TRIBE
NS, NP, NT = PB.NS, PB.NP, PB.N_TRIM
SEEDS = (0, 1, 2)
MODELS = ('mse', 'pw', 'snr')
NAME = {'mse': 'MSE', 'pw': 'PCA-white', 'snr': 'SNR'}
PAIRS = (('pw', 'mse'), ('snr', 'mse'), ('pw', 'snr'))
FOLDS = (5, 7, 2, 8)
EXPECTED = {'snr': {5: 0.3447, 7: 0.2808, 2: 0.3511, 8: 0.2936},
            'pw': {5: 0.3443, 7: 0.2802, 2: 0.3510, 8: 0.2916},
            'mse': {5: 0.3337, 7: 0.2698, 2: 0.3416, 8: 0.2827}}
PCA_BINS = [(1, 5), (6, 20), (21, 64), (65, 128), (129, 256), (257, 512), (513, 1000)]
SNR_BINS = [(1, 4), (5, 16), (17, 36), (37, 64), (65, 128), (129, 256), (257, 512)]
KSNR = 512
say = lambda *a: print(*a, flush=True)


# ----------------------------------------------------------------------------------------------------------------------------- helpers
def run_path(spec, fold, seed):
    """Copy of run_batt.run_path: the K0 file if it exists, else the original run when its selected ridge strength was 0 for every subject."""
    k0 = TRIBE / f'{spec}K0f{fold}s{seed}_cvfull' / f'oof_fold{fold}_seed{seed}.npy'
    if k0.exists():
        return k0
    sj = TRIBE / f'{spec}f{fold}s{seed}_cvfull' / f'summary_fold{fold}.json'
    if sj.exists():
        d = json.load(open(sj))
        ks = set(((d['seeds'][str(seed)].get('refit') or {}).get('k') or {}).values())
        if ks == {0.0}:
            return TRIBE / f'{spec}f{fold}s{seed}_cvfull' / f'oof_fold{fold}_seed{seed}.npy'
    return None


def spec_of(model, fold):
    return {'mse': 'ea_mse', 'pw': 'ea_pw12', 'snr': 'em_t' if fold == 5 else 'ea_full'}[model]


def groups_for(bins, K):
    """Rank bins (1-based, inclusive) plus the two scalar summaries: top 128 and the rest."""
    g = [(f'{a}-{b}', a, min(b, K)) for a, b in bins]
    return g + [('top128', 1, 128), (f'129-{K}', 129, K)]


def group_mean(R, groups):
    return np.stack([R[..., a - 1:b].mean(-1) for _, a, b in groups], -1)


def group_sum(R, bins, K):
    return np.stack([R[..., a - 1:min(b, K)].sum(-1) for a, b in bins], -1)


def pear(N, Sp, Sy, Spp, Syy, Spy):
    """Pearson r from aggregated sums (N may be a scalar or (B, 1))."""
    num = Spy - Sp * Sy / N
    den = np.sqrt(np.maximum((Spp - Sp * Sp / N) * (Syy - Sy * Sy / N), 1e-300))
    return num / den


def corr_cols(A, B):
    A = A - A.mean(0)
    B = B - B.mean(0)
    return (A * B).sum(0) / np.sqrt((A * A).sum(0) * (B * B).sum(0))


def standardise(A):
    A = A - A.mean(0)
    return A / (A.std(0) + 1e-12)


def span_overlap(A, B):
    qa, qb = np.linalg.qr(A)[0], np.linalg.qr(B)[0]
    sv = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0, 1)
    return float((sv ** 2).mean()), float(sv.min())


def dquad(C, E):
    """diag(E' C E) for the columns of E."""
    return ((C @ E) * E).sum(0)


def jdefault(o):
    if hasattr(o, 'tolist'):
        return o.tolist()
    return float(o)


def block(Ps, Y, E, geo, C, groups, with_cov=False):
    """Per-direction correlations of the projections of every prediction in Ps (dict model -> (N, P)) with the projection of the truth Y (N, P) on the columns of E (P, K).
    Rows are the scored rows of one subject; geo carries the run structure.  -> {model: dict(r (K,), g (G,), gb (B, G) bootstrap, [cov (K,), covb (B, K)])}"""
    starts, runs_idx, R = geo['starts'], geo['runs_idx'], geo['R']
    ZY = Y @ E

    def red(A):
        s = np.add.reduceat(A, starts, axis=0)
        full = np.zeros((R, A.shape[1]))
        full[runs_idx] = s
        return full
    n_full = np.zeros(R)
    n_full[runs_idx] = np.diff(np.append(starts, ZY.shape[0]))
    sy, syy = red(ZY), red(ZY * ZY)
    Nt, Nb = n_full.sum(), (C @ n_full)[:, None]
    Syb, Syyb = C @ sy, C @ syy
    out = {}
    for m, P in Ps.items():
        ZP = P @ E
        sp, spp, spy = red(ZP), red(ZP * ZP), red(ZP * ZY)
        del ZP
        r = pear(Nt, sp.sum(0), sy.sum(0), spp.sum(0), syy.sum(0), spy.sum(0))
        Spb = C @ sp
        rb = pear(Nb, Spb, Syb, C @ spp, Syyb, C @ spy)
        varp = (spp.sum(0) - sp.sum(0) ** 2 / Nt) / Nt
        vary = (syy.sum(0) - sy.sum(0) ** 2 / Nt) / Nt
        o = {'r': r, 'g': group_mean(r, groups), 'gb': group_mean(rb, groups), 'amp': np.sqrt(np.maximum(varp, 1e-300) / np.maximum(vary, 1e-300))}
        if with_cov:
            o['cov'] = (spy.sum(0) - sp.sum(0) * sy.sum(0) / Nt) / Nt
            o['covb'] = ((C @ spy) - Spb * Syb / Nb) / Nb
        out[m] = o
    return out


def summarise(store, groups):
    """store[m] = dict of per-subject lists ('r', 'g', 'gb') -> subject means, bootstrap intervals, differences."""
    G = len(groups)
    arr = {m: {k: np.stack(store[m][k]) for k in ('r', 'g', 'gb')} for m in MODELS}      # leading axis: subject
    out = {'groups': [g[0] for g in groups], 'models': {}, 'diff': {}}
    for m in MODELS:
        gbm = arr[m]['gb'].mean(0)
        amp = np.stack([group_mean(a, groups) for a in store[m]['amp']])
        out['models'][m] = dict(mean=arr[m]['g'].mean(0), per_subject=arr[m]['g'], ci95=[PB.ci(gbm[:, i]) for i in range(G)], rk_mean=arr[m]['r'].mean(0), amp_mean=amp.mean(0))
    for a, b in PAIRS:
        ds = arr[a]['g'] - arr[b]['g']
        db = (arr[a]['gb'] - arr[b]['gb']).mean(0)
        out['diff'][f'{a}_minus_{b}'] = dict(mean=ds.mean(0), per_subject=ds, ci95=[PB.ci(db[:, i]) for i in range(G)],
                                             subjects_positive=(ds > 0).sum(0), boot_share_le0=(db <= 0).mean(0))
    return out


def print_table(title, S):
    say(title)
    say(f'{"rank bin":>10s} | {"MSE":>7s} {"PCA-wh":>7s} {"SNR":>7s} | {"PW-MSE":>8s} {"95% CI over runs":>17s} n+ | {"SNR-MSE":>8s} {"95% CI over runs":>17s} n+ | {"PW-SNR":>8s}')
    for i, lab in enumerate(S['groups']):
        mm = [S['models'][m]['mean'][i] for m in MODELS]
        d1, d2, d3 = (S['diff'][f'{a}_minus_{b}'] for a, b in PAIRS)
        c1, c2 = d1['ci95'][i], d2['ci95'][i]
        say(f'{lab:>10s} | {mm[0]:7.4f} {mm[1]:7.4f} {mm[2]:7.4f} | {d1["mean"][i]:+8.4f} [{c1[0]:+.4f},{c1[1]:+.4f}] {d1["subjects_positive"][i]}/4 | '
            f'{d2["mean"][i]:+8.4f} [{c2[0]:+.4f},{c2[1]:+.4f}] {d2["subjects_positive"][i]}/4 | {d3["mean"][i]:+8.4f}')


# ----------------------------------------------------------------------------------------------------------------------------- one fold
def run_fold(F, B):
    import torch
    import train_tribe as T
    torch.set_grad_enabled(False)
    t0 = time.time()
    tick = lambda: f'{time.time() - t0:.0f}s'
    OUT.mkdir(parents=True, exist_ok=True)
    say(f'an_perdir fold {F}: threads torch {torch.get_num_threads()} (TRIBE_THREADS={os.environ["TRIBE_THREADS"]}, OMP={os.environ["OMP_NUM_THREADS"]}), bootstrap {B}')

    # ------------------------------------------------------------------------------ 1  held-out predictions, ensembles, truth
    fold = PB.Fold(F)
    paths = {m: [run_path(spec_of(m, F), F, s) for s in SEEDS] for m in MODELS}
    for m in MODELS:
        assert all(p is not None and p.exists() for p in paths[m]), f'fold {F} {m}: a seed has no qualifying prediction file: {paths[m]}'
        say(f'  {NAME[m]:9s}: ' + ', '.join(p.parent.name for p in paths[m]))
    dicts = {m: [PB.load_spec(f'npy:{p}', F) for p in paths[m]] for m in MODELS}
    keep = set(fold.keys)
    for m in MODELS:
        for d in dicts[m]:
            keep &= set(d)
    assert len(keep) == fold.R, f'only {len(keep)} of {fold.R} held-out runs are present in all 9 prediction files'
    mem = {m: [fold.assemble(d, f'{m} seed {s}') for d, s in zip(dicts[m], SEEDS)] for m in MODELS}      # [model][seed][subject] -> (rows, 1000) float32, untrimmed
    del dicts
    ens_unit = {m: PB.ensemble(mem[m], fold) for m in MODELS}                                               # mean of the seeds in unit-std space (as the battery)
    ens_raw = {m: [sum(mem[m][s][j] for s in range(len(SEEDS))) / len(SEEDS) for j in range(NS)] for m in MODELS}
    say(f'  predictions loaded ({tick()}); runs {fold.R}, clusters {len(set(fold.cluster))}, films {sorted(set(fold.film))}')

    # headline through the battery's own machinery
    n_, s1_, s2_ = PB.moments(fold, [ens_unit[m] for m in MODELS])
    s1_, s2_, _ = PB.unit_scale(n_, s1_, s2_)
    M1 = len(MODELS) + 1
    head_pb = {}
    for i, m in enumerate(MODELS):
        r = PB.score_w(np.ones(fold.R), n_, s1_, s2_, np.eye(M1)[i], np.eye(M1)[M1 - 1])
        head_pb[m] = dict(score=float(r.mean()), per_subject=[float(x) for x in r.mean(1)])
    del n_, s1_, s2_

    geo = []
    for j in range(NS):
        mask = np.zeros(len(fold.Y[j]), bool)
        starts, pos = [], 0
        for r, sl, _ in fold.run_slices(j):
            mask[sl] = True
            starts.append(pos)
            pos += sl.stop - sl.start
        geo.append(dict(mask=mask, starts=np.array(starts), N=pos, runs_idx=np.array(fold.runs[j]), R=fold.R))
    C = PB.boot_counts(fold.cluster, fold.film, B, np.random.default_rng(0))

    # ------------------------------------------------------------------------------ 2  training data of the fold
    feats = T.load_features(['audio'])
    data = T.Data(['audio'], feats, set(feats['audio']['train']))
    keys = sorted(data.n)
    hold = [k for k in keys if T.in_fold(k[0], F)]
    train_keys = [k for k in keys if not T.in_fold(k[0], F)]
    assert {f'{k[0]}|{k[1]}' for k in hold} == set(fold.keys), 'the held-out runs of train_tribe.in_fold differ from the cached targets of the fold (fold 8 needs run_with_fold8.py)'
    yx = np.load(XSUB / f'xsub_f{F}_yx.npy', allow_pickle=True).item()
    st = np.load(XSUB / f'xsub_f{F}_stats.npy', allow_pickle=True).item()
    mt = np.load(XSUB / f'metric_f{F}.npy', allow_pickle=True).item()
    say(f'  fold {F}: {len(train_keys)} training runs, {len(hold)} held-out runs ({tick()})')
    D = torch.float64
    GP, GS = groups_for(PCA_BINS, NP), groups_for(SNR_BINS, KSNR)

    store = {v: {b: {m: {'r': [], 'g': [], 'gb': [], 'amp': []} for m in MODELS} for b in ('pca', 'snr')} for v in ('unit', 'raw')}
    attr = {m: {'bins': [], 'binsb': []} for m in MODELS}                                 # headline attribution by PCA rank bin (unit representation)
    seedstore = {b: {m: np.zeros((len(SEEDS), NS, len(GP if b == 'pca' else GS))) for m in MODELS} for b in ('pca', 'snr')}
    head_dir = {m: [] for m in MODELS}
    seed_head = {m: np.zeros((len(SEEDS), NS)) for m in MODELS}
    pred_amp = {m: [] for m in MODELS}
    var_rows, chk_rows = [], []

    for j, s in enumerate(T.SUBJECTS):
        # ---- training covariances: all rows of the subject (for the PCA basis) and the rows with a cross-subject prediction (for the shares)
        z = lambda *sh: torch.zeros(*sh, dtype=D)
        Cy_all, Cyw, Cyh, Cx, Cxy = z(NP, NP), z(NP, NP), z(NP, NP), z(NP, NP), z(NP, NP)
        sy_all, sy_h, sx_h = z(NP), z(NP), z(NP)
        n_all = n_h = 0
        for k in train_keys:
            if s not in data.y[k]:
                continue
            nm = f'{k[0]}|{k[1]}'
            y = data.y[k][s][NT:-NT].double()
            G_ = y.T @ y
            sy = y.sum(0)
            Cy_all += G_; sy_all += sy; n_all += len(y)
            Cyw += G_ - torch.outer(sy, sy) / len(y)
            if st['has'][nm][j]:
                x = torch.from_numpy(yx[nm][s][NT:-NT].astype(np.float64))
                assert x.shape == y.shape, f'{nm} sub-0{s}: yx {tuple(x.shape)} vs y {tuple(y.shape)}'
                Cyh += G_; sy_h += sy; n_h += len(y)
                Cx += x.T @ x; Cxy += x.T @ y; sx_h += x.sum(0)
        my = sy_all / n_all
        Cy = Cy_all / n_all - torch.outer(my, my)
        Cyw = Cyw / n_all
        myh, mxh = sy_h / n_h, sx_h / n_h
        Cyh_c = (Cyh / n_h - torch.outer(myh, myh)).numpy()
        Cx_c = (Cx / n_h - torch.outer(mxh, mxh)).numpy()
        Cxy_c = (Cxy / n_h - torch.outer(mxh, myh)).numpy()
        Cr_c = Cyh_c - Cxy_c - Cxy_c.T + Cx_c                                              # residual y - yx
        ev, U = torch.linalg.eigh(Cy)
        lam, E = ev.flip(0).numpy(), U.flip(1).numpy().copy()                            # variance ordering
        Ew = torch.linalg.eigh(Cyw)[1].flip(1).numpy()                                   # PCA of the within-run-centred covariance (what the PCA-white loss uses)
        V = mt['snr_V'][j][:, :KSNR].astype(np.float64)
        mu = mt['snr_mu'][j][:KSNR].astype(np.float64)

        # ---- checks of the bases against the data of this loader
        Gm, Gx = V.T @ Cr_c @ V, V.T @ Cx_c @ V
        dg = np.diag(Gm)
        chk = dict(subject=int(s), rows_all=int(n_all), rows_with_xsub=int(n_h),
                   pca_orthonormal_err=float(np.abs(E.T @ E - np.eye(NP)).max()), lam_first5=[float(v) for v in lam[:5]], lam_trace=float(lam.sum()),
                   pca_vs_withinrun_pca_span_cos2_32=span_overlap(E[:, :32], Ew[:, :32])[0], pca_vs_withinrun_pca_span_cos2_128=span_overlap(E[:, :128], Ew[:, :128])[0],
                   pca_vs_withinrun_pca_span_mincos_128=span_overlap(E[:, :128], Ew[:, :128])[1],
                   snr_VtCrV_diag_min=float(dg.min()), snr_VtCrV_diag_max=float(dg.max()), snr_VtCrV_offdiag_absmax=float(np.abs(Gm - np.diag(dg)).max()),
                   snr_VtCxV_diag_over_mu_relerr_max_first128=float(np.abs(np.diag(Gx)[:128] / mu[:128] - 1).max()),
                   snr_VtCxV_diag_over_mu_relerr_median_512=float(np.median(np.abs(np.diag(Gx) / mu - 1))),
                   snr_vs_pca_span_cos2_128=span_overlap(E[:, :128], V[:, :128])[0], snr_mu_first5=[float(v) for v in mu[:5]], snr_mu_at_128=float(mu[127]), snr_mu_at_512=float(mu[511]))

        # ---- (3) variance structure of the training targets along the PCA components, and what the cross-fitted cross-subject prediction explains
        vk, sk, ck = dquad(Cyh_c, E), dquad(Cx_c, E), dquad(Cxy_c, E)
        xr = ck / np.sqrt(np.maximum(vk * sk, 1e-300))                                    # cross-fitted correlation yx_k vs y_k

        # ---- held-out truth of this subject in training units (checked against train_tribe's own evaluation targets)
        g = geo[j]
        mask = g['mask']
        Yraw = fold.Y[j][mask].astype(np.float64)
        assert np.isfinite(Yraw).all() and len(Yraw) == g['N'], f'sub-0{s}: non-finite truth or row count mismatch'
        Ytr = Yraw / data.std[s].astype(np.float64)
        Yev = np.concatenate([data.y_eval[(fold.keys[r].split('|')[0], int(fold.keys[r].split('|')[1]))][s][NT:-NT].astype(np.float64) for r in fold.runs[j]])
        assert Yev.shape == Ytr.shape, f'sub-0{s}: y_eval rows {Yev.shape} vs scored rows {Ytr.shape}'
        chk['truth_vs_y_eval_max_rel_diff'] = float(np.abs(Yev - Ytr).max() / np.abs(Ytr).max())
        chk['heldout_std_over_train_std_q05_q50_q95'] = [float(v) for v in np.quantile(Yraw.std(0) / data.std[s], [0.05, 0.5, 0.95])]
        Yc = Ytr - Ytr.mean(0)
        hv = ((Yc @ E) ** 2).mean(0)
        htot = float((Yc ** 2).mean(0).sum())
        chk['heldout_trace_identity_relerr'] = float(abs(hv.sum() - htot) / htot)
        chk_rows.append(chk)
        var_rows.append(dict(vk=vk, sk=sk, ck=ck, xr=xr, hv=hv, htot=htot, lam=lam))

        # ---- prediction representations
        Yu = standardise(Yraw)
        Pu = {m: standardise(ens_unit[m][j][mask].astype(np.float64)) for m in MODELS}
        Pr = {m: ens_raw[m][j][mask].astype(np.float64) for m in MODELS}
        for m in MODELS:
            head_dir[m].append(float(corr_cols(Pu[m], Yu).mean()))
            pred_amp[m].append(float(np.median(Pr[m].std(0) / Ytr.std(0))))
            for si in range(len(SEEDS)):
                seed_head[m][si, j] = float(corr_cols(mem[m][si][j][mask].astype(np.float64), Yraw).mean())
        say(f'  sub-0{s}: rows {g["N"]} held-out / {n_all} training ({n_h} with cross-subject prediction); headline (direct) '
            + ' '.join(f'{NAME[m]} {head_dir[m][-1]:.4f}' for m in MODELS) + f' ({tick()})')

        # ---- (1), (2): per-direction correlations, both representations, both bases
        for variant, (Ps, Yv) in (('unit', (Pu, Yu)), ('raw', (Pr, Ytr))):
            for bname, Eb, groups in (('pca', E, GP), ('snr', V, GS)):
                res = block(Ps, Yv, Eb, g, C, groups, with_cov=(variant == 'unit' and bname == 'pca'))
                for m in MODELS:
                    for kk in ('r', 'g', 'gb', 'amp'):
                        store[variant][bname][m][kk].append(res[m][kk])
                    if 'cov' in res[m]:
                        cs = res[m]['cov']
                        assert abs(cs.sum() / NP - head_dir[m][-1]) < 1e-6, f'attribution is not exact: {cs.sum() / NP} vs {head_dir[m][-1]}'
                        attr[m]['bins'].append(group_sum(cs, PCA_BINS, NP) / NP)
                        attr[m]['binsb'].append(group_sum(res[m]['covb'], PCA_BINS, NP) / NP)
        # ---- single seeds (unit representation), same seed against same seed
        for bname, Eb, groups in (('pca', E, GP), ('snr', V, GS)):
            ZY = Yu @ Eb
            for m in MODELS:
                for si in range(len(SEEDS)):
                    Pm = standardise(mem[m][si][j][mask].astype(np.float64))
                    seedstore[bname][m][si, j] = group_mean(corr_cols(Pm @ Eb, ZY), groups)
        del Pu, Pr, Yu, Ytr, Yraw, Yc, Yev
        say(f'  sub-0{s} done ({tick()})')

    # ------------------------------------------------------------------------------ 3  validation of the loader
    val = {}
    say('VALIDATION (headline = mean over subjects of the mean per-parcel Pearson r of the 3-seed unit-std ensemble, 5 TRs trimmed per run end):')
    ok_all = True
    for m in MODELS:
        d = float(np.mean(head_dir[m]))
        exp = EXPECTED[m][F]
        ok = abs(head_pb[m]['score'] - exp) < 5e-4 + 1e-9 and abs(d - exp) < 5e-4 + 1e-9
        ok_all &= ok
        summ = []
        for si, p in enumerate(paths[m]):
            try:
                sj = json.load(open(p.parent / f'summary_fold{F}.json'))['seeds'][str(SEEDS[si])]
                summ.append(sj.get('k0_mean', sj.get('main_mean')) if 'k0_mean' in sj else sj.get('main_mean'))
            except Exception:
                summ.append(None)
        val[m] = dict(battery=head_pb[m]['score'], direct=d, expected=exp, abs_diff_battery=abs(head_pb[m]['score'] - exp), abs_diff_direct=abs(d - exp),
                      agree_3_decimals=bool(ok), per_subject_battery=head_pb[m]['per_subject'], per_subject_direct=head_dir[m],
                      single_seed_direct=[float(seed_head[m][si].mean()) for si in range(len(SEEDS))], single_seed_training_summary=summ,
                      files=[str(p) for p in paths[m]])
        say(f'  {NAME[m]:9s} battery {head_pb[m]["score"]:.4f} | direct {d:.4f} | expected {exp:.4f} | diff {head_pb[m]["score"] - exp:+.5f} | {"OK" if ok else "MISMATCH"} | '
            f'single seeds direct {np.round(val[m]["single_seed_direct"], 4).tolist()} vs training summary {[None if v is None else round(v, 4) for v in summ]}')
    say(f'  gains over MSE (battery): PCA-white {head_pb["pw"]["score"] - head_pb["mse"]["score"]:+.4f}, SNR {head_pb["snr"]["score"] - head_pb["mse"]["score"]:+.4f}, PCA-white minus SNR {head_pb["pw"]["score"] - head_pb["snr"]["score"]:+.4f}')
    if not ok_all:
        json.dump(dict(fold=F, validation=val, checks=chk_rows), open(OUT / f'perdir_f{F}_VALIDATION_FAILED.json', 'w'), indent=1, default=jdefault)
        raise SystemExit(f'fold {F}: the loader does not reproduce the expected headline scores to 3 decimals; stopped before reporting any per-direction numbers')
    for c in chk_rows:
        say(f'  checks sub-0{c["subject"]}: truth vs y_eval rel diff {c["truth_vs_y_eval_max_rel_diff"]:.1e}; held-out std / train std q05-q50-q95 {np.round(c["heldout_std_over_train_std_q05_q50_q95"], 2).tolist()}; '
            f'PCA orthonormality err {c["pca_orthonormal_err"]:.1e}; SNR V\'CrV diag [{c["snr_VtCrV_diag_min"]:.4f}, {c["snr_VtCrV_diag_max"]:.4f}], offdiag max {c["snr_VtCrV_offdiag_absmax"]:.1e}, '
            f'V\'CxV/mu-1 max(first 128) {c["snr_VtCxV_diag_over_mu_relerr_max_first128"]:.1e}; PCA vs within-run PCA span cos2 at 32/128 {c["pca_vs_withinrun_pca_span_cos2_32"]:.3f}/{c["pca_vs_withinrun_pca_span_cos2_128"]:.3f}; '
            f'SNR-128 vs PCA-128 span cos2 {c["snr_vs_pca_span_cos2_128"]:.3f}; rows {c["rows_all"]}/{c["rows_with_xsub"]}')

    # ------------------------------------------------------------------------------ 4  summaries
    S = {v: {b: summarise(store[v][b], GP if b == 'pca' else GS) for b in ('pca', 'snr')} for v in ('unit', 'raw')}
    for b, extra in (('pca', 'rank bin = PCA component rank of the training targets'), ('snr', 'rank bin = SNR direction rank')):
        S['unit'][b]['note'] = extra
    say('')
    print_table(f'(1) fold {F} PCA basis, unit-std ensemble (headline representation): mean r_k within rank bins, mean over subjects; n+ = subjects with a positive difference', S['unit']['pca'])
    say('')
    print_table(f'(2) fold {F} SNR basis, unit-std ensemble: mean r_k within rank bins', S['unit']['snr'])
    say('')
    print_table(f'(1, robustness) fold {F} PCA basis, RAW 3-seed mean in model output units vs truth in training units', S['raw']['pca'])
    say('')
    print_table(f'(2, robustness) fold {F} SNR basis, RAW representation', S['raw']['snr'])

    # attribution of the headline mean r to PCA rank bins (unit representation; exact because the PCA basis is orthonormal and complete)
    att = {}
    for m in MODELS:
        a = np.stack(attr[m]['bins'])                                                      # (NS, 7)
        att[m] = dict(per_subject=a, mean=a.mean(0), total=float(a.sum(1).mean()), boot=np.stack(attr[m]['binsb']).mean(0))
    att_diff = {}
    for a_, b_ in PAIRS:
        ds = att[a_]['per_subject'] - att[b_]['per_subject']
        db = att[a_]['boot'] - att[b_]['boot']
        att_diff[f'{a_}_minus_{b_}'] = dict(mean=ds.mean(0), per_subject=ds, total=float(ds.sum(1).mean()), ci95=[PB.ci(db[:, i]) for i in range(len(PCA_BINS))],
                                            share_of_total=(ds.mean(0) / ds.sum(1).mean()), ci95_total=PB.ci(db.sum(1)))
    say('')
    say(f'(attribution) fold {F}: contribution of each PCA rank bin to the headline mean r (x1e3; the bins add up to the headline), and to the gain over MSE (CI from the run bootstrap with fixed per-parcel standardisation)')
    say(f'{"rank bin":>10s} | {"MSE":>8s} {"PCA-wh":>8s} {"SNR":>8s} | {"PW-MSE":>8s} {"share":>6s} {"95% CI":>17s} | {"SNR-MSE":>8s} {"share":>6s} {"95% CI":>17s} | {"PW-SNR":>8s}')
    for i, (lo, hi) in enumerate(PCA_BINS):
        d1, d2, d3 = (att_diff[f'{a_}_minus_{b_}'] for a_, b_ in PAIRS)
        say(f'{f"{lo}-{hi}":>10s} | ' + ' '.join(f'{1e3 * att[m]["mean"][i]:8.2f}' for m in MODELS) + f' | {1e3 * d1["mean"][i]:+8.2f} {d1["share_of_total"][i]:6.2f} [{1e3 * d1["ci95"][i][0]:+6.2f},{1e3 * d1["ci95"][i][1]:+6.2f}] | '
            f'{1e3 * d2["mean"][i]:+8.2f} {d2["share_of_total"][i]:6.2f} [{1e3 * d2["ci95"][i][0]:+6.2f},{1e3 * d2["ci95"][i][1]:+6.2f}] | {1e3 * d3["mean"][i]:+8.2f}')
    d1, d2, d3 = (att_diff[f'{a_}_minus_{b_}'] for a_, b_ in PAIRS)
    say(f'{"total":>10s} | ' + ' '.join(f'{1e3 * att[m]["total"]:8.2f}' for m in MODELS) + f' | {1e3 * d1["total"]:+8.2f} {1.0:6.2f} [{1e3 * d1["ci95_total"][0]:+6.2f},{1e3 * d1["ci95_total"][1]:+6.2f}] | '
        f'{1e3 * d2["total"]:+8.2f} {1.0:6.2f} [{1e3 * d2["ci95_total"][0]:+6.2f},{1e3 * d2["ci95_total"][1]:+6.2f}] | {1e3 * d3["total"]:+8.2f}')

    say('')
    say(f'(amplitude) fold {F} PCA basis, unit-std representation: std of the projected prediction / std of the projected truth (mean within the rank bin, mean over subjects); '
        f'the covariance contribution of a direction is r_k times this ratio times the truth std')
    say(f'{"rank bin":>10s} | {"MSE":>7s} {"PCA-wh":>7s} {"SNR":>7s}')
    for i, lab in enumerate(S['unit']['pca']['groups']):
        say(f'{lab:>10s} | ' + ' '.join(f'{S["unit"]["pca"]["models"][m]["amp_mean"][i]:7.3f}' for m in MODELS))

    # per-seed spread of the bin differences (unit representation, single seeds, same seed against same seed)
    seeds_out = {}
    for b, groups in (('pca', GP), ('snr', GS)):
        sm = {m: seedstore[b][m].mean(1) for m in MODELS}                                  # (seeds, G): mean over subjects
        seeds_out[b] = dict(groups=[x[0] for x in groups], single_seed_mean={m: sm[m] for m in MODELS},
                            diff_pw_minus_mse=sm['pw'] - sm['mse'], diff_snr_minus_mse=sm['snr'] - sm['mse'], diff_pw_minus_snr=sm['pw'] - sm['snr'])
        d1, d2 = sm['pw'] - sm['mse'], sm['snr'] - sm['mse']
        say('')
        say(f'(per-seed) fold {F} {b.upper()} basis: single-seed PW-MSE and SNR-MSE (seeds 0,1,2 paired by seed) in each rank bin (mean over subjects)')
        say(f'{"rank bin":>10s} | ' + ' '.join(f'{"PW-MSE s"+str(si):>11s}' for si in range(3)) + ' | ' + ' '.join(f'{"SNR-MSE s"+str(si):>11s}' for si in range(3)))
        for i, gname in enumerate(seeds_out[b]['groups']):
            say(f'{gname:>10s} | ' + ' '.join(f'{d1[si, i]:+11.4f}' for si in range(3)) + ' | ' + ' '.join(f'{d2[si, i]:+11.4f}' for si in range(3)))

    # (3) variance structure
    vs = {k: np.stack([r[k] for r in var_rows]) for k in ('vk', 'sk', 'ck', 'xr', 'hv', 'lam')}
    htot = np.array([r['htot'] for r in var_rows])
    rows3 = []
    cum_tr = cum_hv = 0.0
    say('')
    say(f'(3) fold {F} PCA basis of the training targets, mean over subjects: share of the training variance, share of it that the cross-fitted cross-subject prediction yx explains '
        f'(var(yx_k)/var(y_k), pooled over the bin and mean of the ratios), cross-fitted r(yx_k, y_k), share of all yx variance, share of the held-out truth variance')
    say(f'{"rank bin":>10s} | {"var share":>9s} {"cum":>6s} | {"yx/y pooled":>11s} {"mean ratio":>10s} {"r(yx,y)":>8s} | {"yx var share":>12s} | {"held-out var":>12s} {"cum":>6s}')
    for lo, hi in PCA_BINS:
        sl = slice(lo - 1, hi)
        v_share = (vs['vk'][:, sl].sum(1) / vs['vk'].sum(1))
        pooled = vs['sk'][:, sl].sum(1) / vs['vk'][:, sl].sum(1)
        mratio = (vs['sk'][:, sl] / vs['vk'][:, sl]).mean(1)
        xrk = vs['xr'][:, sl].mean(1)
        yx_share = vs['sk'][:, sl].sum(1) / vs['sk'].sum(1)
        hv_share = vs['hv'][:, sl].sum(1) / htot
        cum_tr += float(v_share.mean()); cum_hv += float(hv_share.mean())
        rows3.append(dict(bin=f'{lo}-{hi}', train_var_share=v_share, train_var_share_cum=cum_tr, yx_over_y_pooled=pooled, yx_over_y_mean_ratio=mratio, r_yx_y=xrk,
                          yx_var_share=yx_share, heldout_var_share=hv_share, heldout_var_share_cum=cum_hv))
        say(f'{f"{lo}-{hi}":>10s} | {v_share.mean():9.4f} {cum_tr:6.3f} | {pooled.mean():11.4f} {mratio.mean():10.4f} {xrk.mean():8.4f} | {yx_share.mean():12.4f} | {hv_share.mean():12.4f} {cum_hv:6.3f}')
    top = slice(0, 128)
    var3 = dict(rows=rows3,
                top128=dict(train_var_share=vs['vk'][:, top].sum(1) / vs['vk'].sum(1), yx_over_y_pooled=vs['sk'][:, top].sum(1) / vs['vk'][:, top].sum(1),
                            yx_var_share=vs['sk'][:, top].sum(1) / vs['sk'].sum(1), heldout_var_share=vs['hv'][:, top].sum(1) / htot),
                rest=dict(train_var_share=vs['vk'][:, 128:].sum(1) / vs['vk'].sum(1), yx_over_y_pooled=vs['sk'][:, 128:].sum(1) / vs['vk'][:, 128:].sum(1),
                          yx_var_share=vs['sk'][:, 128:].sum(1) / vs['sk'].sum(1), heldout_var_share=vs['hv'][:, 128:].sum(1) / htot),
                total_yx_over_y=vs['sk'].sum(1) / vs['vk'].sum(1))
    say(f'  first 128 components: {100 * var3["top128"]["train_var_share"].mean():.1f}% of the training variance, {100 * var3["top128"]["yx_var_share"].mean():.1f}% of the yx (cross-subject predictable) variance, '
        f'{100 * var3["top128"]["heldout_var_share"].mean():.1f}% of the HELD-OUT truth variance (per subject {np.round(100 * var3["top128"]["heldout_var_share"], 1).tolist()}); '
        f'components 129-1000: yx explains {var3["rest"]["yx_over_y_pooled"].mean():.4f} of their variance; whole space {var3["total_yx_over_y"].mean():.4f}')

    # mean of the SNR direction signal-to-noise ratio mu per bin (context for the SNR basis)
    mu_bins = {f'{a}-{b}': float(np.mean([mt['snr_mu'][j][a - 1:b].mean() for j in range(NS)])) for a, b in SNR_BINS}
    say(f'  SNR basis: mean mu per bin ' + ', '.join(f'{k}: {v:.3f}' for k, v in mu_bins.items()))

    # ------------------------------------------------------------------------------ 5  write
    res = dict(fold=F, created=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t0, 1), subjects=list(T.SUBJECTS), seeds=list(SEEDS), bootstrap=B,
               bootstrap_unit=('stimulus segment (both viewings), stratified by film' if fold.movie else 'run'), runs=fold.R, clusters=len(set(fold.cluster)),
               scored_rows_per_subject=[geo[j]['N'] for j in range(NS)], files={m: [str(p) for p in paths[m]] for m in MODELS},
               validation=val, checks=chk_rows, pred_amplitude_over_truth_median={m: float(np.mean(pred_amp[m])) for m in MODELS},
               variants={v: {b: S[v][b] for b in ('pca', 'snr')} for v in ('unit', 'raw')},
               attribution=dict(bins=[f'{a}-{b}' for a, b in PCA_BINS], models=att, diff=att_diff, note='contribution of each PCA rank bin to the headline mean r (unit representation); the bins sum to the headline'),
               per_seed=seeds_out, variance=var3, snr_mu_bins=mu_bins,
               notes='r_k = Pearson r over all held-out rows (trimmed, runs concatenated) between the projections of the 3-seed ensemble and of the truth on direction k; bins average r_k within rank ranges, then over subjects. '
                     'ci95 = paired cluster bootstrap over runs / stimulus segments (seeds fixed).')
    json.dump(res, open(OUT / f'perdir_f{F}.json', 'w'), indent=1, default=jdefault)
    say(f'PERDIR_F{F}_DONE written {OUT / f"perdir_f{F}.json"} ({tick()})')


# ----------------------------------------------------------------------------------------------------------------------------- all folds
def combine():
    R = {}
    for f in FOLDS:
        p = OUT / f'perdir_f{f}.json'
        assert p.exists(), f'{p} is missing: run the fold first'
        R[f] = json.load(open(p))
    allj = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), folds=R, validation={f: R[f]['validation'] for f in FOLDS}, mean_over_folds={})
    say('VALIDATION of the loader: headline (mean over subjects of the mean per-parcel Pearson r) of the 3-seed unit-std ensembles; battery = pe_battery machinery, direct = own computation')
    say(f'{"fold":>5s} | ' + ' | '.join(f'{NAME[m]:^28s}' for m in MODELS))
    say(f'{"":>5s} | ' + ' | '.join(f'{"battery  direct  expected":^28s}' for m in MODELS))
    for f in FOLDS:
        say(f'{f:>5d} | ' + ' | '.join(f'{R[f]["validation"][m]["battery"]:^8.4f} {R[f]["validation"][m]["direct"]:^7.4f} {R[f]["validation"][m]["expected"]:^9.4f}  ' for m in MODELS))
    say('  all agree to 3 decimals: ' + str(all(R[f]['validation'][m]['agree_3_decimals'] for f in FOLDS for m in MODELS)))

    # ---- per-fold compact tables
    flag = lambda ci: ' ' if (ci[0] > 0 or ci[1] < 0) else '~'
    say('')
    say('PER-FOLD TABLES (unit-std ensemble; mean r_k within rank bins, mean over the 4 subjects; "~" after a difference = its 95% interval over runs includes 0; n+ = subjects with a positive difference)')
    for f in FOLDS:
        for b in ('pca', 'snr'):
            S = R[f]['variants']['unit'][b]
            say(f'fold {f}, {b.upper()} basis')
            say(f'{"rank bin":>9s} | {"MSE":>6s} {"PCA-wh":>6s} {"SNR":>6s} | {"PW-MSE":>8s}  n+ | {"SNR-MSE":>8s}  n+ | {"PW-SNR":>8s}')
            for i, lab in enumerate(S['groups']):
                d1, d2, d3 = (S['diff'][f'{a}_minus_{c}'] for a, c in PAIRS)
                say(f'{lab:>9s} | ' + ' '.join(f'{S["models"][m]["mean"][i]:6.3f}' for m in MODELS)
                    + f' | {d1["mean"][i]:+7.4f}{flag(d1["ci95"][i])} {d1["subjects_positive"][i]}/4 | {d2["mean"][i]:+7.4f}{flag(d2["ci95"][i])} {d2["subjects_positive"][i]}/4 | {d3["mean"][i]:+7.4f}{flag(d3["ci95"][i])}')

    # ---- mean over folds
    for v in ('unit', 'raw'):
        for b in ('pca', 'snr'):
            Ss = [R[f]['variants'][v][b] for f in FOLDS]
            labs = Ss[0]['groups']
            mm = {m: np.mean([S['models'][m]['mean'] for S in Ss], 0) for m in MODELS}
            dd = {}
            for a, c in PAIRS:
                k = f'{a}_minus_{c}'
                arr = np.stack([S['diff'][k]['mean'] for S in Ss])
                dd[k] = dict(mean=arr.mean(0), per_fold=arr, sd_over_folds=arr.std(0, ddof=1), folds_positive=(arr > 0).sum(0))
            allj['mean_over_folds'][f'{v}_{b}'] = dict(groups=labs, models=mm, diff=dd)
            say('')
            say(f'MEAN OVER THE 4 FOLDS ({"unit-std ensemble" if v == "unit" else "raw output units"}, {b.upper()} basis): mean r_k per rank bin; differences with the per-fold values (folds {", ".join(map(str, FOLDS))}) and the number of folds with a positive difference')
            say(f'{"rank bin":>9s} | {"MSE":>6s} {"PCA-wh":>6s} {"SNR":>6s} | {"PW-MSE":>8s} {"per fold":>35s} f+ | {"SNR-MSE":>8s} {"per fold":>35s} f+ | {"PW-SNR":>8s}')
            for i, lab in enumerate(labs):
                d1, d2, d3 = (dd[f'{a}_minus_{c}'] for a, c in PAIRS)
                say(f'{lab:>9s} | {mm["mse"][i]:6.3f} {mm["pw"][i]:6.3f} {mm["snr"][i]:6.3f} | {d1["mean"][i]:+8.4f} {" ".join(f"{x:+.4f}" for x in d1["per_fold"][:, i]):>35s} {d1["folds_positive"][i]}/4 | '
                    f'{d2["mean"][i]:+8.4f} {" ".join(f"{x:+.4f}" for x in d2["per_fold"][:, i]):>35s} {d2["folds_positive"][i]}/4 | {d3["mean"][i]:+8.4f}')

    # ---- attribution of the headline gain to PCA rank bins
    A = {m: np.mean([R[f]['attribution']['models'][m]['mean'] for f in FOLDS], 0) for m in MODELS}
    AD = {}
    for a, c in PAIRS:
        k = f'{a}_minus_{c}'
        arr = np.stack([np.array(R[f]['attribution']['diff'][k]['mean']) for f in FOLDS])
        AD[k] = dict(mean=arr.mean(0), per_fold=arr, total_per_fold=arr.sum(1))
    allj['mean_over_folds']['attribution'] = dict(bins=R[FOLDS[0]]['attribution']['bins'], models=A, diff=AD)
    say('')
    say(f'ATTRIBUTION, mean over the 4 folds: contribution of each PCA rank bin to the gain of the headline mean r over MSE (x1e3); per fold in the order {", ".join(map(str, FOLDS))}; last row = headline gain')
    say(f'{"rank bin":>9s} | {"PW-MSE":>8s} {"share":>6s} {"per fold":>34s} | {"SNR-MSE":>8s} {"share":>6s} {"per fold":>34s}')
    t1, t2 = AD['pw_minus_mse'], AD['snr_minus_mse']
    for i, lab in enumerate(R[FOLDS[0]]['attribution']['bins']):
        say(f'{lab:>9s} | {1e3 * t1["mean"][i]:+8.2f} {t1["mean"][i] / t1["mean"].sum():6.2f} {" ".join(f"{1e3 * x:+7.2f}" for x in t1["per_fold"][:, i]):>34s} | '
            f'{1e3 * t2["mean"][i]:+8.2f} {t2["mean"][i] / t2["mean"].sum():6.2f} {" ".join(f"{1e3 * x:+7.2f}" for x in t2["per_fold"][:, i]):>34s}')
    say(f'{"total":>9s} | {1e3 * t1["mean"].sum():+8.2f} {1.0:6.2f} {" ".join(f"{1e3 * x:+7.2f}" for x in t1["total_per_fold"]):>34s} | {1e3 * t2["mean"].sum():+8.2f} {1.0:6.2f} {" ".join(f"{1e3 * x:+7.2f}" for x in t2["total_per_fold"]):>34s}')

    # ---- amplitude of the projected prediction
    labs = R[FOLDS[0]]['variants']['unit']['pca']['groups']
    amp = {m: np.mean([R[f]['variants']['unit']['pca']['models'][m]['amp_mean'] for f in FOLDS], 0) for m in MODELS}
    allj['mean_over_folds']['amplitude_unit_pca'] = dict(groups=labs, models=amp)
    say('')
    say('AMPLITUDE, mean over the 4 folds (PCA basis, unit-std representation): std of the projected prediction / std of the projected truth, mean within the rank bin')
    say(f'{"rank bin":>9s} | {"MSE":>6s} {"PCA-wh":>6s} {"SNR":>6s}')
    for i, lab in enumerate(labs):
        say(f'{lab:>9s} | ' + ' '.join(f'{amp[m][i]:6.3f}' for m in MODELS))

    # ---- (3) variance structure
    bins = [r['bin'] for r in R[FOLDS[0]]['variance']['rows']]
    keys = ('train_var_share', 'yx_over_y_pooled', 'yx_over_y_mean_ratio', 'r_yx_y', 'yx_var_share', 'heldout_var_share')
    V3 = {k: np.array([[np.mean(R[f]['variance']['rows'][i][k]) for i in range(len(bins))] for f in FOLDS]) for k in keys}      # (folds, bins)
    allj['mean_over_folds']['variance'] = dict(bins=bins, mean={k: V3[k].mean(0) for k in keys}, per_fold=V3,
                                              top128={f: {k: float(np.mean(R[f]['variance']['top128'][k])) for k in R[f]['variance']['top128']} for f in FOLDS},
                                              rest={f: {k: float(np.mean(R[f]['variance']['rest'][k])) for k in R[f]['variance']['rest']} for f in FOLDS},
                                              total_yx_over_y={f: float(np.mean(R[f]['variance']['total_yx_over_y'])) for f in FOLDS})
    say('')
    say('(3) VARIANCE STRUCTURE of the training targets along the PCA components, mean over subjects and folds (range over folds in brackets)')
    say(f'{"rank bin":>9s} | {"var share":>9s} | {"yx/y pooled":>11s} | {"r(yx,y)":>8s} | {"yx var share":>12s} | {"held-out var share":>18s}')
    rng_ = lambda a: f'{a.min():.3f}-{a.max():.3f}'
    for i, bn in enumerate(bins):
        say(f'{bn:>9s} | {V3["train_var_share"][:, i].mean():9.4f} | {V3["yx_over_y_pooled"][:, i].mean():11.4f} | {V3["r_yx_y"][:, i].mean():8.4f} | {V3["yx_var_share"][:, i].mean():12.4f} | '
            f'{V3["heldout_var_share"][:, i].mean():9.4f}')
    for f in FOLDS:
        t, r_ = R[f]['variance']['top128'], R[f]['variance']['rest']
        say(f'  fold {f}: first 128 components hold {100 * np.mean(t["train_var_share"]):.1f}% of the training variance, {100 * np.mean(t["yx_var_share"]):.1f}% of the cross-subject (yx) variance, '
            f'{100 * np.mean(t["heldout_var_share"]):.1f}% of the held-out truth variance; yx explains {100 * np.mean(t["yx_over_y_pooled"]):.1f}% of the first-128 variance and {100 * np.mean(r_["yx_over_y_pooled"]):.2f}% of components 129-1000 '
            f'(whole space {100 * np.mean(R[f]["variance"]["total_yx_over_y"]):.1f}%)')
    json.dump(allj, open(OUT / 'perdir_all.json', 'w'), indent=1, default=jdefault)
    say(f'PERDIR_ALL_DONE written {OUT / "perdir_all.json"}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('fold', nargs='?', type=int)
    ap.add_argument('--combine', action='store_true')
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.combine:
        combine()
    else:
        assert a.fold in FOLDS, f'fold must be one of {FOLDS}'
        run_fold(a.fold, a.boot)


if __name__ == '__main__':
    main()
