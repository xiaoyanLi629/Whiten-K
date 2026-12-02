# -*- coding: utf-8 -*-
"""q18_analyze.py (2026-11-30): q16_analyze.py for q18; the best baseline is chosen among ridge, mse, corr, corrmse and msecorr only (no recalibrated variant); readings G1-G4 of the
README note written before q18.  Original docstring follows.

analysis of q16, the fair-baseline experiment (pre-specification log and 14:43; written before any q16 cell had finished).

Every cell npz of fair_train.py holds, per arm and readout, the cluster-bootstrap vectors of the test score (draw 0 = point estimate; the draws are shared by all cells, arms and readouts).
A cell score is the mean over seeds; the pooled score is the mean over the 40 cells (20 per input encoder).  Choices inside a cell use inner-validation scores only:
  pw_cv   the pwK arm with the highest mean inner score          snr_cv  the same over the snr arms
  best    the baseline with the highest mean inner score among ridge, mse, corr, corrmse, msecorr and mse_recal
Primary readout 'per' (one lambda per output), secondary 'shared'.  Percentile intervals over the 10000 draws of the paired differences.  Pre-registered readings F1-F4 (F5 was withdrawn).
usage: python3 -I q16_analyze.py OUTPUT_DIR_OF_CELLS OUT.json"""
import json
import sys

import numpy as np

SRC = {'things': ['clipL', 'dinov2L'], 'perturb': ['esm2', 'genept']}
UNITS = {'things': ['01', '02', '03', '06'], 'perturb': ['hepg2', 'jurkat', 'k562', 'rpe1']}
BASE = ['ridge', 'mse', 'corr', 'corrmse', 'msecorr']
DELTA0 = 0.00656            # the Perturb-seq equivalence margin of the main pre-registration
READ = ['per', 'shared']


def ci(v):
    return [float(x) for x in np.percentile(v[1:], [2.5, 97.5])]


def diff(a, b):
    d = a - b
    return dict(d=float(d[0]), ci=ci(d))


def main():
    root, out_path = sys.argv[1], sys.argv[2]
    res = {}
    for ds in ('things', 'perturb'):
        cells = []
        for src in SRC[ds]:
            for u in UNITS[ds]:
                for f in range(5):
                    p = '%s/%s_%s_%s_f%d.npz' % (root, ds, src, u, f)
                    cells.append((src, u, f, np.load(p)))
        codes = {json.dumps(json.loads(str(z['cfg']))['code']) for *_, z in cells}
        assert len(codes) == 1, 'cells were produced by different code versions: %s' % codes
        cfg0 = json.loads(str(cells[0][3]['cfg']))
        assert not cfg0['smoke'] and cfg0['reps'] == 10000
        arms = [str(a) for a in cells[0][3]['arms']]
        pws = [a for a in arms if a.startswith('pw')]
        snrs = [a for a in arms if a.startswith('snr')]
        r = dict(arms=arms, readouts={}, n_cells=len(cells))
        for rd in READ:
            def score(z, arm):
                base, suf = (arm[:-6], '_recal') if arm.endswith('_recal') else (arm, '')
                return z['boot_%s_%s%s' % (base, rd, suf)].astype(np.float64).mean(0)

            def inner(z, arm):
                base, suf = (arm[:-6], '_recal') if arm.endswith('_recal') else (arm, '')
                return float(z['inner_%s_%s%s' % (base, rd, suf)].mean())
            per_cell = {}
            names = arms + [a + '_recal' for a in arms]
            for a in names:
                per_cell[a] = np.stack([score(z, a) for *_, z in cells])
            choice = {}
            for key, cand in (('pw_cv', pws), ('snr_cv', snrs), ('best', BASE), ('pw_cv_recal', [a + '_recal' for a in pws])):
                ch = [max(cand, key=lambda a: inner(z, a)) for *_, z in cells]
                choice[key] = ch
                per_cell[key] = np.stack([score(z, c) for (*_, z), c in zip(cells, ch)])
            srcs = np.array([c[0] for c in cells])
            groups = dict(pooled=np.ones(len(cells), bool), **{s: srcs == s for s in SRC[ds]})
            g = {}
            for gname, m in groups.items():
                P = {a: v[m].mean(0) for a, v in per_cell.items()}
                e = dict(score={a: float(v[0]) for a, v in P.items()}, vs_mse={a: diff(P[a], P['mse']) for a in P if a != 'mse'}, pw_cv_vs={a: diff(P['pw_cv'], P[a]) for a in
                         ['mse', 'best', 'ridge', 'corr', 'corrmse', 'msecorr', 'mse_recal', 'snr_cv']})
                e['choice_counts'] = {k: {c: int(sum(1 for ch, mm in zip(v, m) if mm and ch == c)) for c in sorted(set(v))} for k, v in choice.items()}
                g[gname] = e
            ends = {}
            n_lr = len(cfg0['lrs'])
            for a in [x for x in arms if x != 'ridge']:
                lr = np.concatenate([z['lr_%s_%s' % (a, rd)] for *_, z in cells])
                ep = np.concatenate([z['epoch_%s_%s' % (a, rd)] for *_, z in cells])
                lo = np.array([z['lrs'][0] for *_, z in cells for _ in range(3)])
                hi = np.array([z['lrs'][n_lr - 1] for *_, z in cells for _ in range(3)])
                ends[a] = dict(lr_lowest=float(np.mean(lr == lo)), lr_highest=float(np.mean(lr == hi)), epoch_1=float(np.mean(ep == cfg0['epochs'][0])), epoch_max=float(np.mean(ep == cfg0['epochs'][-1])),
                               median_epoch=float(np.median(ep)))
            for a in arms:
                L = [z['lam_%s_%s' % (a, rd)] for *_, z in cells]
                if rd == 'per':
                    h = np.sum([x.sum(0) for x in L], 0)
                    ends.setdefault(a, {}).update(lam_lowest=float(h[0] / h.sum()), lam_1e11=float(h[-2] / h.sum()), lam_inf=float(h[-1] / h.sum()))
                else:
                    v = np.concatenate(L)
                    nl = len(cfg0['lams'])
                    ends.setdefault(a, {}).update(lam_lowest=float(np.mean(v == 0)), lam_1e11=float(np.mean(v == nl - 1)), lam_inf=float(np.mean(v == nl)))
            r['readouts'][rd] = dict(groups=g, endpoints=ends)
        F = {}
        word = lambda x: 'above_0' if x['ci'][0] > 0 else ('below_0' if x['ci'][1] < 0 else 'includes_0')
        for rd in READ:
            pr = r['readouts'][rd]['groups']['pooled']
            mr = pr['vs_mse']['ridge']                      # ridge minus mse
            F[rd] = dict(G1_pwcv_minus_ridge=word(pr['pw_cv_vs']['ridge']), G2_mse_minus_ridge=word(dict(ci=[-mr['ci'][1], -mr['ci'][0]])), G3_pwcv_minus_mse=word(pr['pw_cv_vs']['mse']),
                         G3_pwcv_minus_best=word(pr['pw_cv_vs']['best']), G3_pwcv_minus_mse_recal=word(pr['pw_cv_vs']['mse_recal']))
            F[rd]['G4_arms_with_30pct_at_a_grid_edge'] = {a: {k: round(v, 2) for k, v in e.items() if k in ('lr_lowest', 'lr_highest', 'epoch_max') and v >= 0.3}
                                                          for a, e in r['readouts'][rd]['endpoints'].items() if any(e.get(k, 0) >= 0.3 for k in ('lr_lowest', 'lr_highest', 'epoch_max'))}
        r['readings'] = F
        res[ds] = r
        print('\n================ %s (%d cells)' % (ds, len(cells)))
        for rd in READ:
            e = r['readouts'][rd]['groups']
            print(' readout %s: pooled scores: %s' % (rd, '  '.join('%s %.4f' % (a, e['pooled']['score'][a]) for a in arms + ['mse_recal', 'pw_cv', 'snr_cv', 'best'])))
            for gname, v in e.items():
                print('   %-8s pw_cv minus: %s' % (gname, ' | '.join('%s %+.4f [%+.4f,%+.4f]' % (k, d['d'], *d['ci']) for k, d in v['pw_cv_vs'].items())))
            print('   against MSE (pooled): ' + ' | '.join('%s %+.4f' % (a, e['pooled']['vs_mse'][a]['d']) for a in arms + ['mse_recal'] if a != 'mse'))
            print('   chosen: ' + json.dumps(e['pooled']['choice_counts']))
            print('   endpoints: ' + json.dumps({a: {k: round(x, 2) for k, x in v.items()} for a, v in r['readouts'][rd]['endpoints'].items() if a in ('mse', 'pw32', 'corr', 'ridge')}))
        print(' readings: %s' % json.dumps(F))
    json.dump(res, open(out_path, 'w'), indent=1)
    print('Q18_ANALYZE_DONE')


if __name__ == '__main__':
    main()
