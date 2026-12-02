# -*- coding: utf-8 -*-
"""things_analyze.py (2026-11-30): the pre-registered analysis of the THINGS experiment (q7), as amended after the audit
(pre-specification log).  No torch needed.

Cells.  A cell is (source, subject, outer fold).  For a cell and an arm, T = mean over the 1000 parcels of the Pearson r between the
prediction and the raw response on the test images; it is computed for each of the 3 training seeds separately and averaged
(PRIMARY statistic).  The correlation of the equal-weight seed ensemble (mean of per-parcel z-scored per-seed predictions, saved by
things_train.py as `pred`) is a SECONDARY statistic.  The pooled score of an arm is the equal-weight mean of T over all cells.
Differences between arms are paired (same cells).
Uncertainty.  Cluster bootstrap with the concept as the unit: in every replicate the 144 concepts of each outer fold are resampled
with replacement within the fold (concept split; for the image split concepts are resampled globally); ONE draw is shared by all
subjects, sources, arms and seeds (the four subjects saw the same images); percentile 2.5 / 97.5 interval; B replicates (default
10000).  The interval reflects test-concept sampling only, not training randomness and not new subjects; therefore the pooled
difference is also reported for each seed separately.
Decision rule (per primary contrast, no multiplicity correction; primary contrasts: snr128 - mse and pw128 - mse):
  replicated  = interval lower bound > 0 AND point estimate >= DELTA0 AND positive in every source AND positive in at least 3 of 4
                subjects (contrast averaged over folds and sources) AND positive in at least 4 of 5 folds (averaged over subjects and
                sources) AND positive for each of the 3 seeds (pooled contrast of that seed);
  partial     = interval lower bound > 0 but at least one of the other conditions fails;
  reverse     = interval upper bound < 0;   otherwise "no difference detected" (not "equivalent").
All other contrasts (K sweep, sensitivity arms, snrw256, Kcv, SNR versus PW) are EXPLORATORY: Holm-adjusted bootstrap p-values and
Bonferroni-adjusted intervals over the whole exploratory family are reported; "SNR better than PW" (or the reverse) may only be
written for the four pre-specified contrasts K = 16, 32, 128 and Kcv, when the Bonferroni-adjusted interval lower bound is above 0
in each source separately.
Kcv: within every cell the K of a family with the highest mean (over seeds) inner-validation r among the common candidate set
K in {8, 16, 32, 64, 128} (ties: the smaller K) is used, with its own test predictions (no extra training); pw256 is listed apart.

usage: python3 -I things_analyze.py PARC_DIR OUT_DIR RESULT_PREFIX [--variants all,clipL,dinov2L,no_f0] [--reps 10000] [--split concept|image]
Writes RESULT_PREFIX_<variant>.json for every variant; all variants share ONE scoring pass over the output files.
Variants: all (both sources), clipL, dinov2L (one source), no_f0 (both sources without outer fold 0, the fold that overlaps the learning-rate pilot).
"""
import argparse
import glob
import json
import os
import re

import numpy as np

try:                                # optional: a GPU makes the bootstrap about 100 times faster
    import torch
    DEV = torch.device('cuda') if torch.cuda.is_available() else None
except Exception:               # noqa
    torch, DEV = None, None

SUBS = ['01', '02', '03', '06']
DELTA0 = 0.002          # minimum effect of interest (absolute, mean-over-parcels r), fixed before any arm result was seen
KCV = (8, 16, 32, 64, 128)
PRIMARY = ('snr128 - mse', 'pw128 - mse')
SNR_VS_PW = ('snr16 - pw16', 'snr32 - pw32', 'snr128 - pw128', 'snr_cv - pw_cv')


def load_parc(pdir, split='concept'):
    """identical to things_train.load_parc (checked by a test against it)"""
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
    if split == 'concept':
        perm = np.random.RandomState(0).permutation(len(uc))
        f_of = {c: i % 5 for i, c in enumerate(uc[perm])}
        fold = np.array([f_of[c] for c in concepts])
    else:
        fold = np.random.RandomState(0).permutation(len(common)) % 5
    return common, Y, concepts, fold


def weighted_r(P, Y, W, pre=None):
    """CPU float64: weighted per-parcel Pearson r for B weight vectors at once; P, Y (n,q), W (B,n) -> (B,q)."""
    if pre is None:
        pre = y_side(Y, W)
    Sw, my, syy = pre
    mx = (W @ P) / Sw
    sxx = (W @ (P * P)) / Sw - mx ** 2
    sxy = (W @ (P * Y)) / Sw - mx * my
    return sxy / np.sqrt(np.maximum(sxx * syy, 1e-24))


def y_side(Y, W):
    Sw = W.sum(1, keepdims=True)
    my = (W @ Y) / Sw
    syy = (W @ (Y * Y)) / Sw - my ** 2
    return Sw, my, syy


class Scorer:
    """Weighted per-parcel r for one cell: GPU float32 on centred data when CUDA is available, otherwise CPU float64.
    r is invariant to a per-parcel shift, so centring by the unweighted column mean only improves the float32 conditioning."""

    def __init__(self, Y, W):
        self.gpu = DEV is not None
        if self.gpu:
            self.W = torch.tensor(W, dtype=torch.float32, device=DEV)
            self.Y = torch.tensor(Y - Y.mean(0), dtype=torch.float32, device=DEV)
            self.Sw = self.W.sum(1, keepdim=True)
            self.my = (self.W @ self.Y) / self.Sw
            self.syy = (self.W @ (self.Y * self.Y)) / self.Sw - self.my ** 2
        else:
            self.W, self.Y = W, Y
            self.pre = y_side(Y, W)

    def mean_r(self, P):
        """P (n,q) -> (B,) mean over parcels of the weighted Pearson r, one value per bootstrap weight vector"""
        if not self.gpu:
            return weighted_r(P, self.Y, self.W, self.pre).mean(1)
        Pt = torch.tensor(P - P.mean(0), dtype=torch.float32, device=DEV)
        mx = (self.W @ Pt) / self.Sw
        sxx = (self.W @ (Pt * Pt)) / self.Sw - mx ** 2
        sxy = (self.W @ (Pt * self.Y)) / self.Sw - mx * self.my
        r = sxy / torch.sqrt(torch.clamp(sxx * self.syy, min=1e-24))
        return r.mean(1).double().cpu().numpy()


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def analyse(a, R, RS, RE, INNER, all_sets, all_arms, sources, exclude_fold, name, split):
    """pool the stored per-cell bootstrap arrays over the cells of one variant and apply the pre-registered rules"""
    sets = [s for s in all_sets if s[0] in sources and (exclude_fold is None or s[2] != exclude_fold)]
    arms = sorted(ar for ar in all_arms if all((s + (ar,)) in R for s in sets))
    out = {'variant': name, 'n_cells': len(sets), 'arms': arms, 'reps': a.reps, 'split': split, 'exclude_fold': exclude_fold, 'sources': sources, 'delta0': DELTA0,
           'pooled': {}, 'contrasts': {}}

    def pooled(store, ar, pick=None, seed=None):
        ss = [s for s in sets if pick is None or pick(s)]
        if seed is None:
            return np.mean([store[s + (ar,)] for s in ss], 0)
        return np.mean([store[s + (ar,)][seed] for s in ss], 0)

    kdist = {fam: {} for fam in ('pw', 'snr')}
    for fam in ('pw', 'snr'):
        for s in sets:
            cand = [(INNER[s + ('%s%d' % (fam, k),)], -k, k) for k in KCV if (s + ('%s%d' % (fam, k),)) in R]
            if len(cand) == len(KCV):
                kdist[fam][max(cand)[2]] = kdist[fam].get(max(cand)[2], 0) + 1
    out['kcv_choices'] = kdist
    for ar in arms:
        pb, pe = pooled(R, ar), pooled(RE, ar)
        out['pooled'][ar] = dict(r_primary=float(pb[0]), r_ensemble=float(pe[0]), sd_boot=float(pb[1:].std()), seeds=[float(pooled(RS, ar, seed=k)[0]) for k in range(3)])

    def contrast(A, B):
        d = pooled(R, A) - pooled(R, B)
        lo, hi = np.percentile(d[1:], [2.5, 97.5])
        row = dict(diff=float(d[0]), ci=[float(lo), float(hi)], rel_pct=float(100 * d[0] / pooled(R, B)[0]))
        sg = lambda key, vals: int(sum((pooled(R, A, lambda s: s[key] == v) - pooled(R, B, lambda s: s[key] == v))[0] > 0 for v in vals))
        row['subjects_positive'] = sg(1, SUBS)
        row['folds_positive'] = sg(2, [f for f in range(5) if f != exclude_fold])
        row['sources_positive'] = sg(0, sources)
        row['n_sources'] = len(sources)
        dseed = [float((pooled(RS, A, seed=k) - pooled(RS, B, seed=k))[0]) for k in range(3)]
        row['seed_diffs'] = dseed
        row['seeds_positive'] = int(sum(v > 0 for v in dseed))
        n_le, n_ge = int((d[1:] <= 0).sum()), int((d[1:] >= 0).sum())
        row['p_boot'] = float((1 + 2 * min(n_le, n_ge)) / (a.reps + 1))
        row['ens_diff'] = float((pooled(RE, A) - pooled(RE, B))[0])
        row['_boot'] = d[1:]
        return row

    pairs = []
    if 'mse' in arms:
        pairs += [('%s - mse' % ar, ar, 'mse') for ar in arms if ar != 'mse']
    for K in (8, 16, 32, 64, 128):
        if 'snr%d' % K in arms and 'pw%d' % K in arms:
            pairs.append(('snr%d - pw%d' % (K, K), 'snr%d' % K, 'pw%d' % K))
    if 'snr_cv' in arms and 'pw_cv' in arms:
        pairs.append(('snr_cv - pw_cv', 'snr_cv', 'pw_cv'))
    rows = {n: contrast(A, B) for n, A, B in pairs}
    expl = [n for n in rows if n not in PRIMARY]
    m = max(1, len(expl))
    pa = dict(zip(expl, holm([rows[n]['p_boot'] for n in expl])))
    for n, r in rows.items():
        boot = r.pop('_boot')
        if n in PRIMARY:
            ok_all = (r['ci'][0] > 0 and r['diff'] >= DELTA0 and r['sources_positive'] == r['n_sources'] and r['subjects_positive'] >= 3
                      and r['folds_positive'] >= (4 if exclude_fold is None else 3) and r['seeds_positive'] == 3)
            r['label'] = 'replicated' if ok_all else ('partial' if r['ci'][0] > 0 else ('reverse' if r['ci'][1] < 0 else 'no difference detected'))
            r['role'] = 'primary'
        else:
            r['role'] = 'exploratory'
            r['p_holm'] = float(pa[n])
            r['ci_bonferroni'] = [float(v) for v in np.percentile(boot, [100 * 0.025 / m, 100 * (1 - 0.025 / m)])]
        out['contrasts'][n] = r
    out['snr_vs_pw_by_source'] = {}
    for n in SNR_VS_PW:
        if n in rows:
            A, B = [x.strip() for x in n.split(' - ')]
            res = {}
            for sr in sources:
                d = pooled(R, A, lambda s, sr=sr: s[0] == sr) - pooled(R, B, lambda s, sr=sr: s[0] == sr)
                lo, hi = np.percentile(d[1:], [100 * 0.025 / len(SNR_VS_PW), 100 * (1 - 0.025 / len(SNR_VS_PW))])
                res[sr] = dict(diff=float(d[0]), ci_bonferroni=[float(lo), float(hi)])
            out['snr_vs_pw_by_source'][n] = res
    return out, expl, m


def report(out, expl, m):
    print('\n================ variant %s: %d cells, sources %s, exclude fold %s ================' % (out['variant'], out['n_cells'], out['sources'], out['exclude_fold']))
    print('pooled mean-over-parcels r (primary: mean of per-seed r; ensemble in brackets):')
    for ar in sorted(out['arms'], key=lambda x: -out['pooled'][x]['r_primary']):
        print('  %-10s %.4f  [%.4f]  seeds %s' % (ar, out['pooled'][ar]['r_primary'], out['pooled'][ar]['r_ensemble'], np.round(out['pooled'][ar]['seeds'], 4).tolist()))
    print('PRIMARY contrasts (delta0 = %.4f):' % DELTA0)
    for n in PRIMARY:
        if n in out['contrasts']:
            v = out['contrasts'][n]
            print('  %-14s %+.4f [%+.4f, %+.4f] %+5.1f%%  subj %d/4  folds %d/%d  sources %d/%d  seeds %d/3 %s -> %s' % (n, v['diff'], v['ci'][0], v['ci'][1], v['rel_pct'], v['subjects_positive'], v['folds_positive'], 5 if out['exclude_fold'] is None else 4, v['sources_positive'], v['n_sources'], v['seeds_positive'], np.round(v['seed_diffs'], 4).tolist(), v['label'].upper()))
    print('EXPLORATORY contrasts (Holm-adjusted p and Bonferroni interval over m = %d):' % m)
    for n in expl:
        v = out['contrasts'][n]
        print('  %-16s %+.4f [%+.4f, %+.4f] adj [%+.4f, %+.4f]  p_holm %.4f  subj %d/4 folds %d src %d/%d seeds %d/3' % (n, v['diff'], v['ci'][0], v['ci'][1], v['ci_bonferroni'][0], v['ci_bonferroni'][1], v['p_holm'], v['subjects_positive'], v['folds_positive'], v['sources_positive'], v['n_sources'], v['seeds_positive']))
    print('Kcv choices (cells per K):', out['kcv_choices'])
    print('SNR versus PW by source (Bonferroni over the 4 pre-specified contrasts):', {k: {s: [round(x, 4) for x in [v['diff']] + v['ci_bonferroni']] for s, v in d.items()} for k, d in out['snr_vs_pw_by_source'].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('parc')
    ap.add_argument('out')
    ap.add_argument('prefix')
    ap.add_argument('--variants', default='all,clipL,dinov2L,no_f0')
    ap.add_argument('--sources', default='clipL,dinov2L', help='sources of the variants all and no_f0')
    ap.add_argument('--reps', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split', default='concept', choices=['concept', 'image'])
    a = ap.parse_args()
    print('device: %s' % ('cuda' if DEV is not None else 'cpu (float64)'), flush=True)
    common, Yall, concepts, fold = load_parc(a.parc, a.split)
    ucon = np.array(sorted(set(concepts)))
    cidx = {c: i for i, c in enumerate(ucon)}
    cimg = np.array([cidx[c] for c in concepts])
    cfold = np.zeros(len(ucon), int)
    for i, c in enumerate(concepts):
        cfold[cidx[c]] = fold[i]
    rng = np.random.RandomState(a.seed)
    CW = np.ones((a.reps + 1, len(ucon)))               # row 0 = full data
    for b in range(1, a.reps + 1):
        if a.split == 'concept':
            for f in range(5):
                members = np.where(cfold == f)[0]
                pick = rng.choice(members, size=len(members), replace=True)
                CW[b, members] = np.bincount(pick, minlength=len(ucon))[members]
        else:
            CW[b] = np.bincount(rng.choice(len(ucon), size=len(ucon), replace=True), minlength=len(ucon))
    IW = CW[:, cimg]

    pat = re.compile(r'^(?P<src>[^_]+)_sub-(?P<sub>\d+)_f(?P<f>\d)_(?P<arm>.+)\.npz$')
    files = [p for p in glob.glob('%s/*_sub-*_f*_*.npz' % a.out) if '.tmp' not in p]
    cells = {}
    for p in files:
        m = pat.match(os.path.basename(p))
        if m:
            cells.setdefault((m['src'], m['sub'], int(m['f'])), []).append((m['arm'], p))
    R, RS, RE, INNER = {}, {}, {}, {}
    for cell, items in sorted(cells.items()):
        src, sub, f = cell
        idx, sc = None, None
        for arm, p in items:
            z = np.load(p)
            if idx is None:
                idx = z['test_idx']
                sc = Scorer(Yall[sub][idx], IW[:, idx])
            assert np.array_equal(idx, z['test_idx'])
            ps = z['pred_seed'].astype(np.float64)
            per_seed = np.stack([sc.mean_r(ps[s]) for s in range(ps.shape[0])])      # (S, reps+1)
            RS[cell + (arm,)] = per_seed
            R[cell + (arm,)] = per_seed.mean(0)
            RE[cell + (arm,)] = sc.mean_r(z['pred'].astype(np.float64))
            INNER[cell + (arm,)] = float(np.mean(z['inner_r']))
        print('  scored cell %s sub-%s f%d: %d arms' % (src, sub, f, len(items)), flush=True)
    all_sets = sorted(cells)
    all_arms = sorted({k[3] for k in R})
    # Kcv arms from the common candidate set, selected within every cell
    for fam in ('pw', 'snr'):
        for s in all_sets:
            cand = [(INNER[s + ('%s%d' % (fam, k),)], -k, k) for k in KCV if (s + ('%s%d' % (fam, k),)) in R]
            if len(cand) == len(KCV):
                kbest = max(cand)[2]
                for D_ in (R, RS, RE, INNER):
                    D_[s + (fam + '_cv',)] = D_[s + ('%s%d' % (fam, kbest),)]
        if all((s + (fam + '_cv',)) in R for s in all_sets):
            all_arms.append(fam + '_cv')
    print('cells %d, arms %s' % (len(all_sets), all_arms), flush=True)
    both = a.sources.split(',')
    variants = {'all': (both, None), 'clipL': (['clipL'], None), 'dinov2L': (['dinov2L'], None), 'no_f0': (both, 0)}
    for name in a.variants.split(','):
        sources, excl = variants[name]
        sources = [x for x in sources if any(s[0] == x for s in all_sets)]
        if not sources:
            continue
        out, expl, m = analyse(a, R, RS, RE, INNER, all_sets, all_arms, sources, excl, name, a.split)
        json.dump(out, open('%s_%s.json' % (a.prefix, name), 'w'), indent=1)
        report(out, expl, m)
    print('THINGS_ANALYZE_DONE')


if __name__ == '__main__':
    main()
