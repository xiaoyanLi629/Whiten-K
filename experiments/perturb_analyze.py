# -*- coding: utf-8 -*-
"""perturb_analyze.py (2026-11-30): the pre-registered analysis of the Perturb-seq experiment (q8, pre-specification log).
Derived from the audited things_analyze.py; the logic is the same, the unit and the labels change.  Revised after the independent audit of
2026-11-30 (completeness and provenance checks, tight integrity tolerance, raw-space Pearson delta, fixed delta0 for secondary runs).

Cells.  A cell is (source, cell line, outer fold).  For a cell and an arm, T = mean over the 6546 genes of the Pearson r (across the held-out
perturbations) between the prediction and the raw delta profile; it is computed for each of the 3 training seeds separately and averaged
(PRIMARY statistic).  SECONDARY statistics: the correlation of the equal-weight seed ensemble (mean of per-seed z-scored predictions); the
"Pearson delta" in its conventional form (mean over held-out perturbations of the across-gene Pearson r between the predicted and the observed
delta profile in the original, un-standardised expression units; the prediction is mapped back with the training mean and scale of every
gene), averaged over seeds; and the same quantity in training-standardised units (`pearson_delta_std`).  The pooled score of an arm is the
equal-weight mean of T over all cells.  Differences between arms are paired (same cells).
Uncertainty.  Cluster bootstrap with the embedding cluster as the unit: in every replicate the clusters of each outer fold are resampled
with replacement within the fold; ONE draw is shared by all lines, sources, arms and seeds (a gene has the same cluster and fold in every
line); percentile 2.5 / 97.5 interval; B replicates (default 10000).  The interval reflects test-gene sampling only, not training randomness
and not new cell lines; therefore the pooled difference is also reported for each seed separately.
Decision rule (per primary contrast, no multiplicity correction; primary contrasts: snr_cv - mse and pw_cv - mse, K chosen on the inner
validation fold within every cell from {8, 16, 32, 64}, ties: the smaller K):
  replicated  = interval lower bound > 0 AND point estimate >= DELTA0 (= 3% of the pooled plain-MSE score of the MAIN run, fixed by rule
                before any result; secondary runs take it from the main run with --delta0-from) AND positive in every source AND positive in
                at least 3 of 4 lines AND positive in at least 4 of 5 folds AND positive for each of the 3 seeds;
  partial     = interval lower bound > 0 but at least one of the other conditions fails;
  reverse     = interval upper bound < 0;   otherwise "no difference detected" (not "equivalent").
All other contrasts (fixed-K arms, snrw96, P sensitivity, SNR versus PW) are EXPLORATORY: Holm-adjusted bootstrap p-values and Bonferroni
intervals over the whole exploratory family; "SNR better than PW" (or the reverse) may only be written for the four pre-specified contrasts
K = 16, 32, 64 and Kcv, when the Bonferroni-adjusted interval lower bound (over the four) is above 0 in each source separately.
Completeness.  The script refuses to analyse an incomplete or inconsistent output directory (missing cell or arm, outputs written with
different code / learning rate / data, stored r not reproduced) unless --allow-partial is given (smoke tests only).

usage: python3 -I perturb_analyze.py PREP_DIR OUT_DIR RESULT_PREFIX [--variants all,esm2,genept,no_f0] [--reps 10000]
           [--expect-arms mse,pw8,...] [--expect-lr esm2=0.001,genept=0.0003] [--delta0-from RESULT_JSON | --delta0 X] [--allow-partial]
Variants: all (both sources), esm2, genept (one source), no_f0 (both sources without outer fold 0, the fold that overlaps the learning-rate pilot).
"""
import argparse
import glob
import hashlib
import json
import os
import re

import numpy as np

try:
    import torch
    DEV = torch.device('cuda') if torch.cuda.is_available() else None
except Exception:               # noqa
    torch, DEV = None, None

LINES = ['hepg2', 'jurkat', 'k562', 'rpe1']
KCV = (8, 16, 32, 64)
PRIMARY = ('snr_cv - mse', 'pw_cv - mse')
SNR_VS_PW = ('snr16 - pw16', 'snr32 - pw32', 'snr64 - pw64', 'snr_cv - pw_cv')
DELTA_FRAC = 0.03       # minimum effect of interest as a fraction of the pooled plain-MSE score (fixed before any result was seen)
ARMS13 = 'mse,pw8,pw16,pw32,pw64,pw128,snr8,snr16,snr32,snr64,snrw96,snr16p64,snr32p64'
TOL_STORED = 1e-4       # stored float16 predictions must reproduce the training-time r to this absolute tolerance (observed: < 1e-6)


def load_universe(prep):
    rows = [l.rstrip('\n').split('\t') for l in open(prep + '/universe.tsv')][1:]
    return {r[0]: int(r[2]) for r in rows}, {r[0]: int(r[3]) for r in rows}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()


def resp_hash(prep):
    """provenance hash of the four response files (same function as in perturb_train.py)"""
    return hashlib.sha256(''.join(sha_file('%s/%s_Y.npz' % (prep, l)) for l in LINES).encode()).hexdigest()[:16]


def rowr(a, b):
    """Pearson r across genes (columns) for every row"""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12)


class Scorer:
    """Weighted per-gene Pearson r for one cell: GPU float32 on centred data (CPU float64 without CUDA).  r is invariant to a per-gene shift."""

    def __init__(self, Y, W):
        self.gpu = DEV is not None
        self.Wn = np.asarray(W, dtype=np.float64)             # numpy copy for the per-perturbation statistics
        self.Swn = self.Wn.sum(1)
        if self.gpu:
            self.W = torch.tensor(W, dtype=torch.float32, device=DEV)
            self.Y = torch.tensor(Y - Y.mean(0), dtype=torch.float32, device=DEV)
            self.Sw = self.W.sum(1, keepdim=True)
            self.my = (self.W @ self.Y) / self.Sw
            self.syy = (self.W @ (self.Y * self.Y)) / self.Sw - self.my ** 2
        else:
            self.W, self.Y = W, Y - Y.mean(0)
            self.Sw = W.sum(1, keepdims=True)
            self.my = (W @ self.Y) / self.Sw
            self.syy = (W @ (self.Y * self.Y)) / self.Sw - self.my ** 2

    def mean_r(self, P):
        """P (n,q) -> (B,) mean over genes of the weighted Pearson r, one value per bootstrap weight vector"""
        if self.gpu:
            Pt = torch.tensor(P - P.mean(0), dtype=torch.float32, device=DEV)
            mx = (self.W @ Pt) / self.Sw
            sxx = (self.W @ (Pt * Pt)) / self.Sw - mx ** 2
            sxy = (self.W @ (Pt * self.Y)) / self.Sw - mx * self.my
            return (sxy / torch.sqrt(torch.clamp(sxx * self.syy, min=1e-24))).mean(1).double().cpu().numpy()
        Pc = P - P.mean(0)
        mx = (self.W @ Pc) / self.Sw
        sxx = (self.W @ (Pc * Pc)) / self.Sw - mx ** 2
        sxy = (self.W @ (Pc * self.Y)) / self.Sw - mx * self.my
        return (sxy / np.sqrt(np.maximum(sxx * self.syy, 1e-24))).mean(1)

    def mean_vec(self, v):
        """v (n,) per-perturbation value -> (B,) weighted mean (for the Pearson-delta statistics)"""
        return (self.Wn @ v) / self.Swn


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


def analyse(a, R, RS, RE, RD, RDS, INNER, all_sets, all_arms, sources, exclude_fold, name, delta0):
    sets = [s for s in all_sets if s[0] in sources and (exclude_fold is None or s[2] != exclude_fold)]
    arms = sorted(ar for ar in all_arms if all((s + (ar,)) in R for s in sets))
    out = {'variant': name, 'n_cells': len(sets), 'arms': arms, 'reps': a.reps, 'exclude_fold': exclude_fold, 'sources': sources, 'delta0': delta0, 'pooled': {}, 'contrasts': {}}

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
        pb, pe, pd_, pds = pooled(R, ar), pooled(RE, ar), pooled(RD, ar), pooled(RDS, ar)
        out['pooled'][ar] = dict(r_primary=float(pb[0]), r_ensemble=float(pe[0]), pearson_delta=float(pd_[0]), pearson_delta_std=float(pds[0]), sd_boot=float(pb[1:].std()),
                                 seeds=[float(pooled(RS, ar, seed=k)[0]) for k in range(3)])

    def contrast(A, B):
        d = pooled(R, A) - pooled(R, B)
        lo, hi = np.percentile(d[1:], [2.5, 97.5])
        row = dict(diff=float(d[0]), ci=[float(lo), float(hi)], rel_pct=float(100 * d[0] / pooled(R, B)[0]))

        def sg(key, vals):
            n = 0
            for v in vals:
                if any(s[key] == v for s in sets):
                    n += int((pooled(R, A, lambda s, v=v: s[key] == v) - pooled(R, B, lambda s, v=v: s[key] == v))[0] > 0)
            return n
        row['lines_positive'] = sg(1, LINES)
        row['folds_positive'] = sg(2, [f for f in range(5) if f != exclude_fold])
        row['sources_positive'] = sg(0, sources)
        row['n_sources'] = len(sources)
        row['by_line'] = {l: float((pooled(R, A, lambda s, l=l: s[1] == l) - pooled(R, B, lambda s, l=l: s[1] == l))[0]) for l in LINES if any(s[1] == l for s in sets)}
        row['by_source'] = {sr: float((pooled(R, A, lambda s, sr=sr: s[0] == sr) - pooled(R, B, lambda s, sr=sr: s[0] == sr))[0]) for sr in sources}
        dseed = [float((pooled(RS, A, seed=k) - pooled(RS, B, seed=k))[0]) for k in range(3)]
        row['seed_diffs'] = dseed
        row['seeds_positive'] = int(sum(v > 0 for v in dseed))
        n_le, n_ge = int((d[1:] <= 0).sum()), int((d[1:] >= 0).sum())
        row['p_boot'] = float((1 + 2 * min(n_le, n_ge)) / (a.reps + 1))
        row['ens_diff'] = float((pooled(RE, A) - pooled(RE, B))[0])
        dd = pooled(RD, A) - pooled(RD, B)
        row['pearson_delta_diff'] = float(dd[0])
        row['pearson_delta_ci'] = [float(v) for v in np.percentile(dd[1:], [2.5, 97.5])]
        dds = pooled(RDS, A) - pooled(RDS, B)
        row['pearson_delta_std_diff'] = float(dds[0])
        row['pearson_delta_std_ci'] = [float(v) for v in np.percentile(dds[1:], [2.5, 97.5])]
        row['_boot'] = d[1:]
        return row

    pairs = []
    if 'mse' in arms:
        pairs += [('%s - mse' % ar, ar, 'mse') for ar in arms if ar != 'mse']
    for K in KCV:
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
            ok_all = (r['ci'][0] > 0 and r['diff'] >= delta0 and r['sources_positive'] == r['n_sources'] and r['lines_positive'] >= 3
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
    print('\n================ variant %s: %d cells, sources %s, exclude fold %s, delta0 %.5f ================' % (out['variant'], out['n_cells'], out['sources'], out['exclude_fold'], out['delta0']))
    print('pooled mean-over-genes r (primary: mean of per-seed r; ensemble in brackets; after the bar: Pearson delta in raw units / in standardised units):')
    for ar in sorted(out['arms'], key=lambda x: -out['pooled'][x]['r_primary']):
        v = out['pooled'][ar]
        print('  %-10s %.4f  [%.4f]  seeds %s | %.4f / %.4f' % (ar, v['r_primary'], v['r_ensemble'], np.round(v['seeds'], 4).tolist(), v['pearson_delta'], v['pearson_delta_std']))
    print('PRIMARY contrasts:')
    for n in PRIMARY:
        if n in out['contrasts']:
            v = out['contrasts'][n]
            print('  %-14s %+.4f [%+.4f, %+.4f] %+5.1f%%  lines %d/4  folds %d/%d  sources %d/%d  seeds %d/3 %s -> %s' % (n, v['diff'], v['ci'][0], v['ci'][1], v['rel_pct'], v['lines_positive'], v['folds_positive'], 5 if out['exclude_fold'] is None else 4, v['sources_positive'], v['n_sources'], v['seeds_positive'], np.round(v['seed_diffs'], 4).tolist(), v['label'].upper()))
            print('                 by line %s | by source %s | Pearson delta %+.4f [%+.4f, %+.4f] (standardised %+.4f)' % ({k: round(x, 4) for k, x in v['by_line'].items()}, {k: round(x, 4) for k, x in v['by_source'].items()}, v['pearson_delta_diff'], *v['pearson_delta_ci'], v['pearson_delta_std_diff']))
    print('EXPLORATORY contrasts (Holm-adjusted p and Bonferroni interval over m = %d):' % m)
    for n in expl:
        v = out['contrasts'][n]
        print('  %-16s %+.4f [%+.4f, %+.4f] adj [%+.4f, %+.4f]  p_holm %.4f  lines %d/4 folds %d src %d/%d seeds %d/3' % (n, v['diff'], v['ci'][0], v['ci'][1], v['ci_bonferroni'][0], v['ci_bonferroni'][1], v['p_holm'], v['lines_positive'], v['folds_positive'], v['sources_positive'], v['n_sources'], v['seeds_positive']))
    print('Kcv choices (cells per K):', out['kcv_choices'])
    print('SNR versus PW by source (Bonferroni over the 4 pre-specified contrasts):', {k: {s: [round(x, 4) for x in [v['diff']] + v['ci_bonferroni']] for s, v in d.items()} for k, d in out['snr_vs_pw_by_source'].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prep')
    ap.add_argument('out')
    ap.add_argument('prefix')
    ap.add_argument('--variants', default='all,esm2,genept,no_f0')
    ap.add_argument('--sources', default='esm2,genept', help='sources of the variants all and no_f0')
    ap.add_argument('--reps', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--expect-arms', default=ARMS13, help='every cell must contain exactly these arms')
    ap.add_argument('--expect-lr', default='', help='e.g. esm2=0.001,genept=0.0003: the learning rate every output of a source must have been trained with')
    ap.add_argument('--delta0-from', default='', help='result JSON of the main run: its delta0 is used (secondary runs)')
    ap.add_argument('--delta0', type=float, default=None)
    ap.add_argument('--allow-partial', action='store_true', help='smoke tests only: do not insist on a complete, consistent output directory')
    a = ap.parse_args()
    print('device: %s' % ('cuda' if DEV is not None else 'cpu (float64) -- slow for the full 10000 replicates'), flush=True)
    problems = []

    def problem(msg):
        problems.append(msg)
        print('PROBLEM: ' + msg, flush=True)

    cluster_of, fold_of = load_universe(a.prep)
    uc = sorted(set(cluster_of.values()))
    assert uc == list(range(len(uc))), 'cluster labels must be 0..K-1 (they are used as array indices)'
    cfold = np.zeros(len(uc), int)
    for g, c in cluster_of.items():
        cfold[c] = fold_of[g]
    for g, c in cluster_of.items():
        assert cfold[c] == fold_of[g], 'a cluster spans two folds'
    rng = np.random.RandomState(a.seed)
    CW = np.ones((a.reps + 1, len(uc)))                    # row 0 = full data
    for b in range(1, a.reps + 1):
        for f in range(5):
            members = np.where(cfold == f)[0]
            pick = rng.choice(members, size=len(members), replace=True)
            CW[b, members] = np.bincount(pick, minlength=len(uc))[members]
    Yline, Cline, Fline = {}, {}, {}
    for l in LINES:
        z = np.load('%s/%s_Y.npz' % (a.prep, l))
        Yline[l] = (z['ids'].tolist(), z['delta'].astype(np.float64))
        Cline[l] = np.array([cluster_of[g] for g in Yline[l][0]])
        Fline[l] = np.array([fold_of[g] for g in Yline[l][0]])

    pat = re.compile(r'^(?P<src>[^_]+)_(?P<line>[^_]+)_f(?P<f>\d)_(?P<arm>.+)\.npz$')
    files = [p for p in glob.glob('%s/*_f*_*.npz' % a.out) if '.tmp' not in p]
    cells = {}
    for p in files:
        m = pat.match(os.path.basename(p))
        if m:
            cells.setdefault((m['src'], m['line'], int(m['f'])), []).append((m['arm'], p))
    # ---- completeness: every expected cell with exactly the expected arms
    exp_src, exp_arms = a.sources.split(','), a.expect_arms.split(',')
    missing = [(s, l, f) for s in exp_src for l in LINES for f in range(5) if (s, l, f) not in cells]
    if missing:
        problem('%d expected cells have no outputs, e.g. %s' % (len(missing), missing[:4]))
    for c, items in sorted(cells.items()):
        have = {arm for arm, _ in items}
        if have != set(exp_arms):
            problem('cell %s: missing arms %s, unexpected arms %s' % (c, sorted(set(exp_arms) - have), sorted(have - set(exp_arms))))
    unexp = [c for c in cells if c[0] not in exp_src or c[1] not in LINES]
    if unexp:
        problem('cells outside the expected sources/lines: %s' % unexp[:4])
    # ---- provenance: one cfg per source (everything but the line), matching the data in PREP
    seen = {}
    for c, items in cells.items():
        for arm, p in items:
            z = np.load(p)
            if 'cfg' not in z.files:
                problem('output without provenance (cfg): %s' % p)
                continue
            cfg = json.loads(str(z['cfg']))
            for k, v in cfg.items():
                if k != 'line':
                    seen.setdefault(c[0], {}).setdefault(k, set()).add(json.dumps(v, sort_keys=True))
    want_u, want_r = hashlib.sha256(open(a.prep + '/universe.tsv', 'rb').read()).hexdigest()[:16], resp_hash(a.prep)
    for src, d in sorted(seen.items()):
        for k, vals in sorted(d.items()):
            if len(vals) != 1:
                problem('source %s: outputs differ in %s: %s' % (src, k, sorted(vals)))
        if 'universe_sha' in d and d['universe_sha'] != {json.dumps(want_u)}:
            problem('source %s: outputs were produced with a different universe.tsv than %s' % (src, a.prep))
        if 'resp_sha' in d and d['resp_sha'] != {json.dumps(want_r)}:
            problem('source %s: outputs were produced with different response files than %s' % (src, a.prep))
        print('provenance %s: code %s lr %s seeds %s epochs %s' % (src, d.get('code'), d.get('lr'), d.get('seeds'), d.get('eval_epochs')), flush=True)
    for kv in [x for x in a.expect_lr.split(',') if x]:
        s_, lr_ = kv.split('=')
        got = {float(json.loads(v)) for v in seen.get(s_, {}).get('lr', [])}
        if got != {float(lr_)}:
            problem('source %s: learning rate(s) %s, expected %s' % (s_, sorted(got), lr_))
    if problems and not a.allow_partial:
        raise SystemExit('REFUSING TO ANALYSE (%d problems above); use --allow-partial only for smoke tests' % len(problems))

    R, RS, RE, RD, RDS, INNER = {}, {}, {}, {}, {}, {}
    worst = 0.0
    zs = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-12)
    for cell, items in sorted(cells.items()):
        src, line, f = cell
        if src not in exp_src:
            continue
        idx, sc = None, None
        ids_l, Y_l = Yline[line]
        trm = Fline[line] != f                              # training rows of the final phase (statistics of the standardisation)
        mu = Y_l[trm].mean(0)
        sd = Y_l[trm].std(0)
        scale = np.where(sd > 1e-6 * np.median(sd), sd + 1e-8, 1.0)     # identical to standardise_like in perturb_train.py
        for arm, p in items:
            z = np.load(p)
            if idx is None:
                idx = z['test_idx']
                assert np.array_equal(np.where(Fline[line] == f)[0], idx), 'test rows are not the fold-%d rows of %s' % (f, line)
                sc = Scorer(Y_l[idx], CW[:, Cline[line][idx]])
            assert np.array_equal(idx, z['test_idx'])
            assert [ids_l[i] for i in idx] == z['test_ids'].tolist()
            ps = z['pred_seed'].astype(np.float64)
            assert np.isfinite(ps).all(), 'non-finite stored predictions: %s' % p
            per_seed = np.stack([sc.mean_r(ps[s]) for s in range(ps.shape[0])])      # (S, reps+1)
            pe = sc.mean_r(np.mean([zs(ps[s]) for s in range(ps.shape[0])], 0))
            # integrity: the weight-1 row must reproduce what the training script computed (float16 storage allows a tiny difference)
            d_int = float(max(np.abs(per_seed[:, 0] - z['r_seed']).max(), abs(float(pe[0]) - float(z['r_ens']))))
            assert np.isfinite(d_int) and d_int < TOL_STORED, 'stored predictions do not reproduce the training-time r: %s %s %s' % (p, per_seed[:, 0], z['r_seed'])
            worst = max(worst, d_int)
            RS[cell + (arm,)] = per_seed
            R[cell + (arm,)] = per_seed.mean(0)
            RE[cell + (arm,)] = pe
            RDS[cell + (arm,)] = np.mean([sc.mean_vec(v) for v in z['rd_pert_seed']], 0)          # standardised units (computed at training time)
            Yte = Y_l[idx]
            RD[cell + (arm,)] = np.mean([sc.mean_vec(rowr(ps[s] * scale + mu, Yte)) for s in range(ps.shape[0])], 0)       # raw units (conventional Pearson delta)
            INNER[cell + (arm,)] = float(np.mean(z['inner_r']))
        print('  scored cell %s %s f%d: %d arms (max |stored - recomputed| so far %.1e)' % (src, line, f, len(items), worst), flush=True)
    all_sets = sorted(c for c in cells if c[0] in exp_src)
    all_arms = sorted({k[3] for k in R})
    for fam in ('pw', 'snr'):
        for s in all_sets:
            cand = [(INNER[s + ('%s%d' % (fam, k),)], -k, k) for k in KCV if (s + ('%s%d' % (fam, k),)) in R]
            if len(cand) == len(KCV):
                kbest = max(cand)[2]
                for D_ in (R, RS, RE, RD, RDS, INNER):
                    D_[s + (fam + '_cv',)] = D_[s + ('%s%d' % (fam, kbest),)]
        if all((s + (fam + '_cv',)) in R for s in all_sets):
            all_arms.append(fam + '_cv')
    print('cells %d, arms %s' % (len(all_sets), all_arms), flush=True)
    both = exp_src
    sets_both = [s for s in all_sets if s[0] in both]
    if a.delta0 is not None:
        delta0 = float(a.delta0)
        print('delta0 = %.5f (given)' % delta0, flush=True)
    elif a.delta0_from:
        delta0 = float(json.load(open(a.delta0_from))['delta0'])
        print('delta0 = %.5f (taken from the main run %s)' % (delta0, a.delta0_from), flush=True)
    else:
        delta0 = DELTA_FRAC * float(np.mean([R[s + ('mse',)][0] for s in sets_both])) if all((s + ('mse',)) in R for s in sets_both) else float('nan')
        print('delta0 = %.0f%% of the pooled plain-MSE score of this run = %.5f' % (100 * DELTA_FRAC, delta0), flush=True)
    if not np.isfinite(delta0):
        problem('delta0 is not finite (some cell has no plain-MSE arm)')
        if not a.allow_partial:
            raise SystemExit('delta0 not finite')
    variants = {'all': (both, None), 'esm2': (['esm2'], None), 'genept': (['genept'], None), 'no_f0': (both, 0)}
    n_pairs_vs_mse = len(exp_arms) - 1 + 2
    expected_m = n_pairs_vs_mse + (len(KCV) + 1) - len(PRIMARY)         # exploratory family: all contrasts except the two primary ones
    for name in a.variants.split(','):
        sources, excl = variants[name]
        if not all(any(s[0] == x for s in all_sets) for x in sources):
            problem('variant %s needs sources %s but outputs exist only for %s' % (name, sources, sorted({s[0] for s in all_sets})))
            if not a.allow_partial:
                raise SystemExit('variant %s cannot be analysed' % name)
            sources = [x for x in sources if any(s[0] == x for s in all_sets)]
            if not sources:
                continue
        out, expl, m = analyse(a, R, RS, RE, RD, RDS, INNER, all_sets, all_arms, sources, excl, name, delta0)
        if m != expected_m and not a.allow_partial:
            raise SystemExit('exploratory family has %d contrasts, expected %d: an arm is missing' % (m, expected_m))
        out['problems'] = problems
        json.dump(out, open('%s_%s.json' % (a.prefix, name), 'w'), indent=1)
        report(out, expl, m)
    print('PERTURB_ANALYZE_DONE (problems: %d)' % len(problems))


if __name__ == '__main__':
    main()
