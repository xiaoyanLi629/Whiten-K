#!/usr/bin/env python
"""(the common evaluation script)
arch_battery.py -- the common evaluation battery for architecture candidates.  Read-only except for its own output directory.

    python scripts/omni/arch_battery.py --fold 5 --name myvariant --cand joint:armyf5 --ctrl joint:arbasef5
    python scripts/omni/arch_battery.py --fold 7 --name myvariant --cand seed:myf7:0 seed:myf7:1 seed:myf7:2 --ctrl seed:dgnzaf7:0 seed:dgnzaf7:1 seed:dgnzaf7:2 --v2

Folds: 5 = held-out Friends S6 (50 runs), 7 = held-out films life + figures (17 stimulus segments, two viewings each).
A prediction SPEC is one of
    joint:TAG            outputs/tribe/TAG_cvfull/oof_fold<f>.npy
    seed:TAG:S           outputs/tribe/TAG_cvfull/oof_fold<f>_seed<S>.npy           (per-seed files as dg_train.py writes them)
    group:PREFIX:K       parcel-group family PREFIX k<K> g<i>, assembled with outputs/omni/parcel_groups_k<K>/labels.npy
    rf:TAG               outputs/omni/TAG/preds_oof.npy     (rf:grid:TAG:o1,o2 = mean of preds_oof_o<o>.npy)
    npy:PATH             a dict file {'split|run': (n, 4, 1000)}                      (the format of the oof files)
    npz:PATH             np.savez archive with the same keys and arrays
    ref | fam_deep | fam_cf | fam_s2     the cached reference ensemble of the fold or one of its three families
and 'a*SPEC+b*SPEC' is a weighted sum of raw predictions (e.g. 2*joint:s2hm0+group:s2hm0:2).
Several SPECs after --cand (or --ctrl) are members (seeds): every member is scored on its own (seed spread) and the candidate is their mean in
unit-std space.  With equally many --cand and --ctrl members they are paired by position (same seeds).

What it reports (JSON + Markdown in outputs/omni/arch/battery/<name>_f<fold>/):
  1  the challenge metric (per subject: per-parcel Pearson r over the concatenated runs, 5 TRs trimmed at both ends of every run; mean over parcels,
     then subjects), per subject, per film, per Schaefer 7-network;
  2  candidate minus control with a paired cluster bootstrap (the resampled unit is the run on fold 5 and the stimulus segment, i.e. both viewings
     together, on fold 7, stratified by film), 95% percentile interval, sign consistency over subjects / films / networks, and a per-cluster sign test;
  3  the seed-to-seed spread when several members are given;
  4  correlation with the reference ensemble and its three families, and the gain of blending into the reference: in-sample best weight (the old
     optimistic convention) and NESTED (weight chosen on one half of the clusters, gain measured on the other half, and swapped) with its interval;
  --v2 adds
  5  share of the noise ceiling per network (fold 7, ceiling from the two viewings) and the cross-subject analysis (both folds): r_x of predicting a
     subject from the other three subjects' real responses, r_c of the nested per-parcel combination of the candidate with that predictor, and
     r_c - r = the shared stimulus-driven signal the candidate misses (a lower bound);
  6  frequency bands (slow < 0.03 Hz, mid 0.03-0.1 Hz, fast > 0.1 Hz) and the lag profile (cross-correlation at -3..+3 TRs);
  7  position within the run: accuracy in bins from the start / end of the run and the mean residual profile of the first and last scored TRs;
  8  --stress LABEL=CANDSPEC[::CTRLSPEC]: the same metric for predictions made under a stress condition (text zeroed, audio zeroed, per-film
     standardisation, ...); the battery only scores, the re-prediction is up to the caller.
Decision rule agreed for the architecture search (printed as `verdict`): a candidate counts when the paired difference to its matched control is
>= +0.002 with a 95% interval above 0 and at least 3 of 4 subjects agree, OR the nested blend gain is >= +0.001 with an interval above 0.
Compare any difference with the seed noise floor in outputs/omni/arch/DIAG_REPORT.md before believing it."""
import argparse, json, re, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

P3 = Path('${PROJECT}')
TRIBE, OMNI = P3 / 'outputs/tribe', P3 / 'outputs/omni'
ARCH = OMNI / 'arch'
REFS = ARCH / 'refs'
N_TRIM, NS, NP, TR = 5, 4, 1000, 1.49
SUBJECTS = [1, 2, 3, 5]
NETS = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
LAMS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)      # PE: grid extended to 1.0 (A0 review: the 0.5 cap truncated the f7 gains)
REF_SCORE = {5: 0.3430, 7: 0.2719}
SEED_SD = {5: 0.00018, 7: 0.00046}       # sd of the difference of two disjoint 3-seed ensembles of the stage-2 joint recipe (pure seed noise, DG-B6)


# ----------------------------------------------------------------------------------------------------------------------------- loading
def networks():
    """Schaefer-1000 7-network index (0..6, order of NETS) of every parcel, from the atlas label table."""
    lab = [NETS.index(line.split('\t')[1].split('_')[2]) for line in open(REFS / 'Schaefer2018_1000Parcels_7Networks_order.txt') if line.strip()]
    assert len(lab) == NP
    return np.array(lab)


def load_dict(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files} if hasattr(d, 'files') else d.item()


def _one(spec, fold):
    if spec in ('ref', 'fam_deep', 'fam_cf', 'fam_s2'):
        return load_dict(REFS / f'{spec}_f{fold}.npy')
    kind, _, rest = spec.partition(':')
    if kind == 'joint':
        return load_dict(TRIBE / f'{rest}_cvfull' / f'oof_fold{fold}.npy')
    if kind == 'seed':
        tag, s = rest.rsplit(':', 1)
        return load_dict(TRIBE / f'{tag}_cvfull' / f'oof_fold{fold}_seed{s}.npy')
    if kind == 'group':
        prefix, k = rest.rsplit(':', 1)
        k = int(k)
        lab = np.load(OMNI / f'parcel_groups_k{k}' / 'labels.npy')
        gs = [load_dict(TRIBE / f'{prefix}k{k}g{i}_cvfull' / f'oof_fold{fold}.npy') for i in range(k)]
        out = {}
        for key in gs[0]:
            a = np.zeros_like(gs[0][key], dtype=np.float32)
            for i in range(k):
                a[:, :, lab == i] = gs[i][key][:, :, lab == i]
            out[key] = a
        return out
    if kind == 'rf':
        if rest.startswith('grid:'):
            _, tag, offs = rest.split(':')
            ds = [load_dict(OMNI / tag / f'preds_oof_o{o}.npy') for o in offs.split(',')]
            return {k: sum(d[k].astype(np.float32) for d in ds) / len(ds) for k in ds[0]}
        return load_dict(OMNI / rest / 'preds_oof.npy')
    if kind in ('npy', 'npz'):
        return load_dict(rest)
    raise ValueError(f'unknown prediction spec {spec!r}')


def load_spec(spec, fold):
    """-> {'split|run': (n, 4, 1000) float32}.  'a*SPEC+b*SPEC' is a weighted sum of raw predictions."""
    if spec.startswith(('npy:', 'npz:')) or '+' not in spec:
        parts = [spec]
    else:
        parts = spec.split('+')
    acc = None
    for p in parts:
        w = 1.0
        m = re.match(r'^([0-9.]+)\*(.+)$', p)
        if m and not p.startswith(('npy:', 'npz:')):
            w, p = float(m.group(1)), m.group(2)
        d = {k: np.asarray(v, np.float32) for k, v in _one(p, fold).items()}
        if acc is None:
            acc = {k: w * v for k, v in d.items()}
        else:
            acc = {k: acc[k][:min(len(acc[k]), len(d[k]))] + w * d[k][:min(len(acc[k]), len(d[k]))] for k in acc if k in d}
    return acc


class Fold:
    """Targets and run structure of one validation fold.  Rows of subject j = the runs in which the subject has data, concatenated untrimmed."""

    def __init__(self, fold, cluster='run'):
        assert (REFS / f'targets_f{fold}.npy').exists(), f'no cached targets for fold {fold}: run dg_refs.py --targets {fold}'
        self.fold = fold
        t = load_dict(REFS / f'targets_f{fold}.npy')
        self.keys = sorted(t)
        self.R = len(self.keys)
        self.n = np.array([len(t[k]) for k in self.keys])
        split = [k.split('|')[0] for k in self.keys]
        self.movie = not re.match(r's\d\de\d\d[a-d]$', split[0])       # folds 0-5 are Friends seasons, 6 / 7 are films
        self.film = [re.sub(r'\d+$', '', s) if self.movie else 'friends' for s in split]
        if self.movie:
            self.cluster = split                                   # both viewings of one stimulus segment form one cluster
        else:
            self.cluster = [s[:-1] for s in split] if cluster == 'episode' else split
        self.has = np.array([[not np.isnan(t[k][0, j, 0]) for j in range(NS)] for k in self.keys])        # (R, S)
        self.Y, self.runs, self.starts = [], [], []
        for j in range(NS):
            rr = [r for r in range(self.R) if self.has[r, j]]
            self.runs.append(rr)
            self.starts.append(np.concatenate([[0], np.cumsum([self.n[r] for r in rr])]))
            self.Y.append(np.concatenate([t[self.keys[r]][:, j] for r in rr]).astype(np.float32))
        self.net = networks()

    def assemble(self, d, name='prediction'):
        """Prediction dict -> per-subject arrays aligned with self.Y.  Runs missing from the dict are an error unless they are missing for everybody
        (then call restrict() first)."""
        out = []
        for j in range(NS):
            parts = []
            for r in self.runs[j]:
                k = self.keys[r]
                if k not in d:
                    raise KeyError(f'{name}: run {k} is missing')
                a = d[k]
                if len(a) < self.n[r]:
                    raise ValueError(f'{name}: run {k} has {len(a)} rows, the targets have {self.n[r]}')
                parts.append(np.asarray(a[:self.n[r], j], np.float32))
            out.append(np.concatenate(parts))
        return out

    def restrict(self, keep):
        """Keep only the runs whose key is in `keep` (for candidates that predict a subset of the fold)."""
        idx = [r for r in range(self.R) if self.keys[r] in keep]
        if len(idx) == self.R:
            return self
        f = object.__new__(Fold)
        f.fold, f.net, f.movie = self.fold, self.net, self.movie
        f.keys = [self.keys[r] for r in idx]
        f.R, f.n = len(idx), self.n[idx]
        f.film, f.cluster = [self.film[r] for r in idx], [self.cluster[r] for r in idx]
        f.has = self.has[idx]
        pos = {r: i for i, r in enumerate(idx)}
        f.Y, f.runs, f.starts, f.rows = [], [], [], []
        for j in range(NS):
            sel = [(i, r) for i, r in enumerate(self.runs[j]) if r in pos]
            f.runs.append([pos[r] for _, r in sel])
            f.rows.append(np.concatenate([np.arange(self.starts[j][i], self.starts[j][i + 1]) for i, _ in sel]))
            f.Y.append(self.Y[j][f.rows[j]])
            f.starts.append(np.concatenate([[0], np.cumsum([self.n[r] for _, r in sel])]))
        return f

    def take(self, arrs):
        """Arrays assembled on the parent fold -> the rows of this restricted fold."""
        return arrs if not hasattr(self, 'rows') else [a[self.rows[j]] for j, a in enumerate(arrs)]

    def run_slices(self, j):
        """(run index, slice of the scored rows of that run in subject j's arrays)."""
        for i, r in enumerate(self.runs[j]):
            s0, s1 = self.starts[j][i], self.starts[j][i + 1]
            yield r, slice(s0 + N_TRIM, s1 - N_TRIM), slice(s0, s1)


# ----------------------------------------------------------------------------------------------------------------------------- moments
def moments(fold, members):
    """Run-level first and second moments of the members and the target over the scored rows.
    members: list of M per-subject array lists.  -> n (S, R), s1 (S, R, M+1, P), s2 (S, R, M+1, M+1, P); the target is the last index."""
    M = len(members)
    n = np.zeros((NS, fold.R))
    s1 = np.zeros((NS, fold.R, M + 1, NP))
    s2 = np.zeros((NS, fold.R, M + 1, M + 1, NP))
    for j in range(NS):
        for r, sl, _ in fold.run_slices(j):
            X = np.stack([m[j][sl] for m in members] + [fold.Y[j][sl]]).astype(np.float64)       # (M+1, n, P)
            n[j, r] = X.shape[1]
            s1[j, r] = X.sum(1)
            s2[j, r] = np.einsum('mnp,knp->mkp', X, X)
    return n, s1, s2


def unit_scale(n, s1, s2):
    """Rescale the moments so that every member has unit std over all scored rows of the subject (per parcel).  Returns the scales too."""
    N = n.sum(1)[:, None, None]                                                         # (S, 1, 1)
    mean = s1.sum(1) / N                                                                 # (S, M+1, P)
    var = np.einsum('smmp->smp', s2.sum(1)) / N - mean ** 2
    sd = np.sqrt(np.maximum(var, 1e-12))
    return s1 / sd[:, None], s2 / (sd[:, None, :, None, :] * sd[:, None, None, :, :]), sd


def pearson_w(N, S1, S2, wa, wb):
    """Pearson r between the linear combinations wa and wb of the members, from aggregated moments.
    N (...,), S1 (..., M1, P), S2 (..., M1, M1, P), wa / wb (M1,).  -> (..., P)"""
    A = np.einsum('m,...mp->...p', wa, S1)
    Bv = np.einsum('m,...mp->...p', wb, S1)
    AA = np.einsum('m,k,...mkp->...p', wa, wa, S2)
    BB = np.einsum('m,k,...mkp->...p', wb, wb, S2)
    AB = np.einsum('m,k,...mkp->...p', wa, wb, S2)
    Nn = N[..., None]
    return (AB - A * Bv / Nn) / np.sqrt(np.maximum((AA - A * A / Nn) * (BB - Bv * Bv / Nn), 1e-24))


def agg(C, n, s1, s2):
    """Aggregate run-level moments with run counts C (..., R) -> N (S, ...), S1 (S, ..., M1, P), S2 (S, ..., M1, M1, P)."""
    C = np.asarray(C, float)
    if C.ndim == 1:
        return n @ C, np.einsum('r,srmp->smp', C, s1), np.einsum('r,srmkp->smkp', C, s2)
    return n @ C.T, np.moveaxis(np.tensordot(C, s1, axes=(1, 1)), 0, 1), np.moveaxis(np.tensordot(C, s2, axes=(1, 1)), 0, 1)      # BLAS


def score_w(C, n, s1, s2, wa, wb):
    """(S, ..., P) correlations of the combinations wa, wb for run counts C."""
    N, S1, S2 = agg(C, n, s1, s2)
    return pearson_w(N, S1, S2, wa, wb)


def boot_counts(clusters, strata, B, rng):
    """(B, R) run counts of a cluster bootstrap, resampling clusters with replacement within every stratum."""
    R = len(clusters)
    C = np.zeros((B, R))
    for st in sorted(set(strata)):
        cl = sorted(set(c for c, s in zip(clusters, strata) if s == st))
        idx = {c: i for i, c in enumerate(cl)}
        draws = rng.multinomial(len(cl), np.ones(len(cl)) / len(cl), size=B)            # (B, n_clusters)
        for r in range(R):
            if strata[r] == st:
                C[:, r] = draws[:, idx[clusters[r]]]
    return C


def halves(clusters, strata):
    """Alternate the sorted clusters of every stratum between two halves -> (R,) 0/1."""
    h = np.zeros(len(clusters), int)
    for st in sorted(set(strata)):
        cl = sorted(set(c for c, s in zip(clusters, strata) if s == st))
        side = {c: i % 2 for i, c in enumerate(cl)}
        for r in range(len(clusters)):
            if strata[r] == st:
                h[r] = side[clusters[r]]
    return h


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def by_net(r, net):
    """(S, P) -> {network: mean over subjects of the mean over the network's parcels}."""
    return {NETS[i]: float(r[:, net == i].mean()) for i in range(len(NETS))}


def unit_arrays(arrs, fold):
    """Scale every (subject, parcel) series to unit std over the scored rows."""
    out = []
    for j in range(NS):
        mask = np.zeros(len(arrs[j]), bool)
        for _, sl, _ in fold.run_slices(j):
            mask[sl] = True
        out.append(arrs[j] / (arrs[j][mask].std(0) + 1e-8))
    return out


def ensemble(members, fold):
    if len(members) == 1:
        return members[0]
    us = [unit_arrays(m, fold) for m in members]
    return [sum(u[j] for u in us) / len(us) for j in range(NS)]


# ----------------------------------------------------------------------------------------------------------------------------- battery
def battery(fold_id, cand_specs, ctrl_specs=None, name='candidate', ref='default', boot=2000, cluster='run', v2=False, stress=None, out_dir=None,
            seed=0, quiet=False):
    t0 = time.time()
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    fold = Fold(fold_id, cluster)
    cand_d = [load_spec(s, fold_id) for s in cand_specs]
    ctrl_d = [load_spec(s, fold_id) for s in (ctrl_specs or [])]
    keep = set(fold.keys)
    for d in cand_d + ctrl_d:
        keep &= set(d)
    res = {'name': name, 'fold': fold_id, 'cand': list(cand_specs), 'ctrl': list(ctrl_specs or []), 'runs_scored': len(keep), 'runs_in_fold': fold.R,
           'cluster_unit': ('stimulus segment (both viewings)' if fold.movie else cluster), 'bootstrap': boot}
    if len(keep) < fold.R:
        say(f'NOTE: only {len(keep)} of {fold.R} runs are present in all predictions; everything below is on that subset')
        fold = fold.restrict(keep)
    strata = fold.film
    net = fold.net
    cand_m = [fold.assemble(d, f'cand[{i}]') for i, d in enumerate(cand_d)]
    ctrl_m = [fold.assemble(d, f'ctrl[{i}]') for i, d in enumerate(ctrl_d)]
    del cand_d, ctrl_d
    cand = ensemble(cand_m, fold)
    ctrl = ensemble(ctrl_m, fold) if ctrl_m else None
    use_ref = ref != 'none' and (ref != 'default' or (REFS / f'ref_f{fold_id}.npy').exists())      # reference ensembles are cached for folds 5 and 7 only
    fams = {}
    if use_ref:
        refd = load_spec('ref' if ref == 'default' else ref, fold_id)
        if not keep <= set(refd):
            say('NOTE: the reference ensemble does not cover all scored runs; blend analysis skipped')
            use_ref = False
        else:
            refa = fold.assemble(refd, 'ref')
            for f in ('fam_deep', 'fam_cf', 'fam_s2'):
                fams[f] = fold.assemble(load_spec(f, fold_id), f)
            del refd
    members = [cand] + ([ctrl] if ctrl is not None else []) + ([refa] + list(fams.values()) if use_ref else [])
    names = ['cand'] + (['ctrl'] if ctrl is not None else []) + (['ref'] + list(fams) if use_ref else [])
    n, s1, s2 = moments(fold, members)
    s1, s2, _ = unit_scale(n, s1, s2)
    M1 = len(members) + 1
    e = lambda i: np.eye(M1)[i]
    iy = M1 - 1
    ix = {nm: i for i, nm in enumerate(names)}
    ones = np.ones(fold.R)
    full = lambda w: score_w(ones, n, s1, s2, w, e(iy))                                 # (S, P)

    # ---- 1  the metric
    def describe(w):
        r = full(w)
        d = {'score': float(r.mean()), 'per_subject': [float(x) for x in r.mean(1)], 'per_network': by_net(r, net)}
        films = sorted(set(strata))
        if len(films) > 1:
            d['per_film'] = {f: float(score_w(np.array([1.0 if s == f else 0.0 for s in strata]), n, s1, s2, w, e(iy)).mean()) for f in films}
        return d
    res['candidate'] = describe(e(ix['cand']))
    say(f"[{name} f{fold_id}] candidate {res['candidate']['score']:.4f}  per subject {np.round(res['candidate']['per_subject'], 4).tolist()}")
    rng = np.random.default_rng(seed)
    if ctrl is not None:
        res['control'] = describe(e(ix['ctrl']))
        # ---- 2  paired difference with a cluster bootstrap
        rc, rk = full(e(ix['cand'])), full(e(ix['ctrl']))
        dpar = rc - rk                                                                  # (S, P)
        D = {'diff': float(dpar.mean()), 'per_subject': [float(x) for x in dpar.mean(1)], 'per_network': by_net(dpar, net)}
        bs_all, bs_sub, bs_net = [], [], []
        sel = [ix['cand'], ix['ctrl'], iy]
        t1, t2 = s1[:, :, sel], s2[:, :, sel][:, :, :, sel]
        for c0 in range(0, boot, 250):
            C = boot_counts(fold.cluster, strata, min(250, boot - c0), rng)
            N, S1, S2 = agg(C, n, t1, t2)
            d = pearson_w(N, S1, S2, np.eye(3)[0], np.eye(3)[2]) - pearson_w(N, S1, S2, np.eye(3)[1], np.eye(3)[2])      # (S, B, P)
            bs_all.append(d.mean((0, 2))); bs_sub.append(d.mean(2).T); bs_net.append(np.stack([d[:, :, net == i].mean((0, 2)) for i in range(len(NETS))], 1))
        bs_all, bs_sub, bs_net = np.concatenate(bs_all), np.concatenate(bs_sub), np.concatenate(bs_net)
        D['ci95'] = ci(bs_all)
        D['boot_se'] = float(bs_all.std())
        D['p_le_0'] = float((bs_all <= 0).mean())
        D['per_subject_ci95'] = [ci(bs_sub[:, j]) for j in range(NS)]
        D['per_network_ci95'] = {NETS[i]: ci(bs_net[:, i]) for i in range(len(NETS))}
        D['subjects_positive'] = int((dpar.mean(1) > 0).sum())
        D['networks_positive'] = int(sum(v > 0 for v in D['per_network'].values()))
        if 'per_film' in res['candidate']:
            D['per_film'] = {f: res['candidate']['per_film'][f] - res['control']['per_film'][f] for f in res['candidate']['per_film']}
        # per-cluster sign test: the metric computed inside every cluster
        cl = sorted(set(fold.cluster))
        dc = []
        for c in cl:
            Cc = np.array([1.0 if x == c else 0.0 for x in fold.cluster])
            okj = [j for j in range(NS) if (Cc * n[j]).sum() > 0]
            dc.append(float(np.mean([(score_w(Cc, n[[j]], s1[[j]], s2[[j]], e(ix['cand']), e(iy)) - score_w(Cc, n[[j]], s1[[j]], s2[[j]], e(ix['ctrl']), e(iy))).mean() for j in okj])))
        dc = np.array(dc)
        k_pos, n_cl = int((dc > 0).sum()), len(dc)
        from math import comb
        p_sign = float(min(1.0, 2 * sum(comb(n_cl, i) for i in range(min(k_pos, n_cl - k_pos) + 1)) / 2 ** n_cl))
        D['clusters'] = n_cl
        D['clusters_positive'] = k_pos
        D['sign_test_p'] = p_sign
        sd_seed = SEED_SD.get(fold_id, SEED_SD[7] if fold.movie else SEED_SD[5])              # other folds: the value of the same kind of fold
        D['seed_noise_sd_of_a_3seed_difference'] = sd_seed
        D['diff_in_seed_noise_sd'] = float(D['diff'] / sd_seed)
        D['within_seed_noise'] = bool(abs(D['diff']) < 2 * sd_seed)
        res['difference'] = D
        say(f"  control {res['control']['score']:.4f} | difference {D['diff']:+.4f}  95% CI [{D['ci95'][0]:+.4f}, {D['ci95'][1]:+.4f}]  subjects positive {D['subjects_positive']}/4  clusters positive {k_pos}/{n_cl}  | = {D['diff_in_seed_noise_sd']:+.1f} seed-noise sd (the CI is over runs only; two 3-seed ensembles of ONE recipe differ by up to 2 sd)")

    # ---- 3  seed spread
    def spread(ms, label):
        if len(ms) < 2:
            return None
        nn, a1, a2 = moments(fold, ms)
        sc = [float(score_w(ones, nn, a1, a2, np.eye(len(ms) + 1)[i], np.eye(len(ms) + 1)[len(ms)]).mean()) for i in range(len(ms))]
        return {'members': sc, 'mean': float(np.mean(sc)), 'sd': float(np.std(sc, ddof=1))}
    sp_c, sp_k = spread(cand_m, 'cand'), spread(ctrl_m, 'ctrl')
    if sp_c:
        res['candidate']['seeds'] = sp_c
    if sp_k:
        res['control']['seeds'] = sp_k
    if sp_c and sp_k and len(sp_c['members']) == len(sp_k['members']):
        pd = np.array(sp_c['members']) - np.array(sp_k['members'])
        res['difference']['paired_seed_diffs'] = [float(x) for x in pd]
        res['difference']['paired_seed_mean_sd'] = [float(pd.mean()), float(pd.std(ddof=1))]
    if sp_c:
        say(f"  candidate members {np.round(sp_c['members'], 4).tolist()} (sd {sp_c['sd']:.4f})" + (f" | control members {np.round(sp_k['members'], 4).tolist()} (sd {sp_k['sd']:.4f})" if sp_k else ''))

    # ---- 4  correlation with the reference and blending
    if use_ref:
        Nt, T1, T2 = agg(ones, n, s1, s2)
        cor = lambda a, b: float(pearson_w(Nt, T1, T2, e(ix[a]), e(ix[b])).mean())
        res['reference'] = {'score': float(full(e(ix['ref'])).mean()), 'expected': REF_SCORE.get(fold_id),
                            'families': {f: float(full(e(ix[f])).mean()) for f in fams}}
        h = halves([c if fold.movie else c[:6] for c in fold.cluster], strata)        # Friends folds: whole episodes go to one half
        cA, cB = (h == 0).astype(float), (h == 1).astype(float)

        def blend(who):
            sel = [ix['ref'], ix[who], iy]
            n_, s1_, s2_ = n, s1[:, :, sel], s2[:, :, sel][:, :, :, sel]
            W = [np.array([1 - l, l, 0.0]) for l in LAMS]
            ey = np.array([0.0, 0.0, 1.0])
            sc_full = np.array([score_w(ones, n_, s1_, s2_, w, ey).mean() for w in W])
            sA = np.array([score_w(cA, n_, s1_, s2_, w, ey).mean() for w in W])
            sB = np.array([score_w(cB, n_, s1_, s2_, w, ey).mean() for w in W])
            la, lb = int(sA.argmax()), int(sB.argmax())                                # weight chosen on A (B), gain measured on B (A)
            nested = 0.5 * ((sB[la] - sB[0]) + (sA[lb] - sA[0]))
            gs = []
            for c0 in range(0, boot, 250):
                b = min(250, boot - c0)
                CA = boot_counts(fold.cluster, [f'{s}|{x}' for s, x in zip(strata, h)], b, rng) * cA
                CB = boot_counts(fold.cluster, [f'{s}|{x}' for s, x in zip(strata, h)], b, rng) * cB
                gB = score_w(CB, n_, s1_, s2_, W[la], ey).mean((0, 2)) - score_w(CB, n_, s1_, s2_, W[0], ey).mean((0, 2))
                gA = score_w(CA, n_, s1_, s2_, W[lb], ey).mean((0, 2)) - score_w(CA, n_, s1_, s2_, W[0], ey).mean((0, 2))
                gs.append(0.5 * (gA + gB))
            gs = np.concatenate(gs)
            return {'corr_with_ref': cor(who, 'ref'), 'corr_with_families': {f: cor(who, f) for f in fams},
                    'lams': list(LAMS), 'blend_scores': [float(x) for x in sc_full], 'gain_in_sample_best': float(sc_full.max() - sc_full[0]),
                    'lam_in_sample_best': LAMS[int(sc_full.argmax())], 'gain_nested': float(nested), 'gain_nested_ci95': ci(gs),
                    'lam_chosen_on_halves': [LAMS[la], LAMS[lb]]}
        res['blend_candidate'] = blend('cand')
        b = res['blend_candidate']
        say(f"  reference {res['reference']['score']:.4f} (expected {REF_SCORE.get(fold_id)}) | corr with ref {b['corr_with_ref']:.3f} | blend gain: in-sample best {b['gain_in_sample_best']:+.4f} (lam {b['lam_in_sample_best']}), NESTED {b['gain_nested']:+.4f}  95% CI [{b['gain_nested_ci95'][0]:+.4f}, {b['gain_nested_ci95'][1]:+.4f}]")
        if ctrl is not None:
            res['blend_control'] = blend('ctrl')
            say(f"  control: corr with ref {res['blend_control']['corr_with_ref']:.3f} | NESTED blend gain {res['blend_control']['gain_nested']:+.4f}  95% CI [{res['blend_control']['gain_nested_ci95'][0]:+.4f}, {res['blend_control']['gain_nested_ci95'][1]:+.4f}]")

    # ---- verdict
    v = {}
    if ctrl is not None:
        D = res['difference']
        v['single_ok'] = bool(D['diff'] >= 0.002 and D['ci95'][0] > 0 and D['subjects_positive'] >= 3)
    if use_ref:
        b = res['blend_candidate']
        v['blend_ok'] = bool(b['gain_nested'] >= 0.001 and b['gain_nested_ci95'][0] > 0)
    v['passes'] = bool(v.get('single_ok') or v.get('blend_ok'))
    res['verdict'] = v
    say(f"  verdict: {v}")

    if v2:
        import arch_battery_v2 as V
        V.extend(res, fold, {'cand': cand, 'ctrl': ctrl}, say, rng, boot)
    if stress:
        res['stress'] = {}
        for item in stress:
            label, _, specs = item.partition('=')
            cs, _, ks = specs.partition('::')
            ent = {}
            for who, sp, base in (('candidate', cs, res['candidate']['score']), ('control', ks, res.get('control', {}).get('score'))):
                if not sp:
                    continue
                a = fold.assemble(load_spec(sp, fold_id), f'stress {label} {who}')
                nn, a1, a2 = moments(fold, [a])
                sc = float(score_w(ones, nn, a1, a2, np.array([1.0, 0.0]), np.array([0.0, 1.0])).mean())
                ent[who] = {'score': sc, 'change': sc - base if base is not None else None}
            if 'candidate' in ent and 'control' in ent:
                ent['change_cand_minus_ctrl'] = ent['candidate']['change'] - ent['control']['change']
            res['stress'][label] = ent
            say(f"  stress {label}: " + ' | '.join(f"{w} {x['score']:.4f} ({x['change']:+.4f})" for w, x in ent.items() if isinstance(x, dict)))

    res['seconds'] = round(time.time() - t0, 1)
    out = Path(out_dir) if out_dir else ARCH / 'battery' / f'{name}_f{fold_id}'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'battery.json').write_text(json.dumps(res, indent=1))
    (out / 'battery.md').write_text(markdown(res))
    say(f'  written {out}/battery.json, battery.md ({res["seconds"]}s)')
    return res


# ----------------------------------------------------------------------------------------------------------------------------- report
def markdown(res):
    L = [f"# battery: {res['name']}, fold {res['fold']} ({ {5: 'held-out S6', 7: 'held-out films life+figures'}.get(res['fold'], 'another held-out block') })", '',
         f"candidate: `{' '.join(res['cand'])}`  ", f"control: `{' '.join(res['ctrl']) or '-'}`  ",
         f"runs scored: {res['runs_scored']} of {res['runs_in_fold']}; bootstrap unit: {res['cluster_unit']}, {res['bootstrap']} resamples", '']
    c, k, D = res['candidate'], res.get('control'), res.get('difference')
    f4 = lambda x: f'{x:.4f}'
    s4 = lambda x: f'{x:+.4f}'
    L += ['## 1-2  metric and paired difference', '', '| | candidate | control | difference | 95% CI |', '|---|---|---|---|---|']
    row = lambda lab, a, b, d, i: f"| {lab} | {f4(a)} | {f4(b) if b is not None else '-'} | {s4(d) if d is not None else '-'} | {('[%+.4f, %+.4f]' % tuple(i)) if i else '-'} |"
    L.append(row('all', c['score'], k['score'] if k else None, D['diff'] if D else None, D['ci95'] if D else None))
    for j, s in enumerate(SUBJECTS):
        L.append(row(f'sub-0{s}', c['per_subject'][j], k['per_subject'][j] if k else None, D['per_subject'][j] if D else None, D['per_subject_ci95'][j] if D else None))
    for f in c.get('per_film', {}):
        L.append(row(f'film {f}', c['per_film'][f], k['per_film'][f] if k else None, D['per_film'][f] if D else None, None))
    for nm in NETS:
        L.append(row(nm, c['per_network'][nm], k['per_network'][nm] if k else None, D['per_network'][nm] if D else None, D['per_network_ci95'][nm] if D else None))
    if D:
        L += ['', f"subjects with a positive difference: {D['subjects_positive']}/4; networks: {D['networks_positive']}/7; clusters: {D['clusters_positive']}/{D['clusters']} (sign test p = {D['sign_test_p']:.3f}); bootstrap SE {D['boot_se']:.4f}, share of resamples with difference <= 0: {D['p_le_0']:.3f}",
              '', f"The interval above is over runs only. Pure seed noise: two 3-seed ensembles of the same recipe differ with sd {D['seed_noise_sd_of_a_3seed_difference']:.5f} on this fold, so this difference is {D['diff_in_seed_noise_sd']:+.1f} seed-noise sd" + (' (WITHIN seed noise: do not interpret).' if D['within_seed_noise'] else '.')]
    if 'seeds' in c or (k and 'seeds' in k):
        L += ['', '## 3  seeds', '']
        for lab, x in (('candidate', c), ('control', k)):
            if x and 'seeds' in x:
                L.append(f"{lab}: members {', '.join(f4(v) for v in x['seeds']['members'])}; mean {f4(x['seeds']['mean'])}, sd {f4(x['seeds']['sd'])}; ensemble {f4(x['score'])}  ")
        if D and 'paired_seed_diffs' in D:
            L.append(f"paired by seed: {', '.join(s4(v) for v in D['paired_seed_diffs'])}; mean {s4(D['paired_seed_mean_sd'][0])}, sd {f4(D['paired_seed_mean_sd'][1])}")
    if 'reference' in res:
        r = res['reference']
        L += ['', '## 4  reference ensemble and blending', '', f"reference {f4(r['score'])} (expected {r['expected']}); families: " + ', '.join(f"{a[4:]} {f4(b)}" for a, b in r['families'].items()), '',
              '| | corr with ref | corr deep / cf / s2 | in-sample best gain (lam) | NESTED gain | 95% CI |', '|---|---|---|---|---|---|']
        for lab, key in (('candidate', 'blend_candidate'), ('control', 'blend_control')):
            if key in res:
                b = res[key]
                L.append(f"| {lab} | {b['corr_with_ref']:.3f} | {' / '.join('%.3f' % v for v in b['corr_with_families'].values())} | {s4(b['gain_in_sample_best'])} ({b['lam_in_sample_best']}) | {s4(b['gain_nested'])} | [{b['gain_nested_ci95'][0]:+.4f}, {b['gain_nested_ci95'][1]:+.4f}] |")
        b = res['blend_candidate']
        L += ['', 'blend scores at lam ' + ', '.join(str(l) for l in b['lams']) + ': ' + ', '.join(f4(x) for x in b['blend_scores'])]
    L += ['', f"**verdict**: {res['verdict']}  (rule: difference >= +0.002 with CI above 0 and >= 3 of 4 subjects, or nested blend gain >= +0.001 with CI above 0)"]
    if 'v2' in res:
        import arch_battery_v2 as V
        L += V.markdown(res)
    if 'stress' in res:
        L += ['', '## 8  stress conditions', '', '| condition | candidate | change | control | change | candidate change minus control change |', '|---|---|---|---|---|---|']
        for lab, x in res['stress'].items():
            a, b = x.get('candidate'), x.get('control')
            L.append(f"| {lab} | {f4(a['score']) if a else '-'} | {s4(a['change']) if a else '-'} | {f4(b['score']) if b else '-'} | {s4(b['change']) if b and b['change'] is not None else '-'} | {s4(x['change_cand_minus_ctrl']) if 'change_cand_minus_ctrl' in x else '-'} |")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fold', type=int, required=True, help='5 = held-out S6, 7 = held-out films life+figures; any other fold of train_tribe.py works once its targets are cached (dg_refs.py --targets F), without the blend analysis')
    ap.add_argument('--name', required=True)
    ap.add_argument('--cand', nargs='+', required=True)
    ap.add_argument('--ctrl', nargs='*', default=[])
    ap.add_argument('--ref', default='default', help="'default' = the cached reference ensemble of the fold, 'none' = skip the blend analysis, or a SPEC")
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--cluster', choices=['run', 'episode'], default='run', help='fold 5 only: resample runs (half episodes, default) or whole episodes')
    ap.add_argument('--v2', action='store_true', help='ceiling share, cross-subject analysis, frequency bands, lag and run-position profiles')
    ap.add_argument('--stress', nargs='*', default=[], help='LABEL=CANDSPEC[::CTRLSPEC]')
    ap.add_argument('--out')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    battery(a.fold, a.cand, a.ctrl, a.name, a.ref, a.boot, a.cluster, a.v2, a.stress, a.out, a.seed)


if __name__ == '__main__':
    main()
