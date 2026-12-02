# -*- coding: utf-8 -*-
"""perdir_compare.py (2026-11-30): puts the per-direction attributions of the Algonauts stored predictions at four training budgets side by side (step 0 of follow-up 2 of the theory synthesis;
no training).  Triples (MSE epochs, PCA-white epochs, SNR epochs): b9 = (6, 9, 9), b15 = (9, 15, 15), b18 = (12, 18, 18) from outputs/omni/arch/perdir_<tag>/perdir_all.json (made by an_perdir_b.py --combine),
and the 12-epoch triple (12, 12, 12) from outputs/omni/arch/perdir/perdir_all.json.  For every triple: the contribution of each PCA rank bin to the gain of the headline mean r over MSE (x1e3, mean over the four
folds 5, 7, 2, 8; per-fold values and the number of positive folds), the mean r_k of each loss in the bin, and the amplitude of the projected prediction.  Descriptive: four folds, no intervals; the per-fold values show the spread.
usage: python3 -I perdir_compare.py OUT.json
"""
import json
import sys

P = '${PROJECT}/outputs/omni/arch'
TRIPLES = [('b9', 'MSE 6 / PW 9 / SNR 9', P + '/perdir_b9/perdir_all.json'), ('b12', 'MSE 12 / PW 12 / SNR 12', P + '/perdir/perdir_all.json'),
           ('b15', 'MSE 9 / PW 15 / SNR 15', P + '/perdir_b15/perdir_all.json'), ('b18', 'MSE 12 / PW 18 / SNR 18', P + '/perdir_b18/perdir_all.json')]


def main():
    out = {}
    for tag, lab, path in TRIPLES:
        d = json.load(open(path))
        assert [int(f) for f in d['folds']] == [5, 7, 2, 8] or sorted(int(f) for f in d['folds']) == [2, 5, 7, 8], (tag, d['folds'])
        A = d['mean_over_folds']['attribution']
        bins = A['bins']
        r = dict(label=lab, bins=bins, pw_minus_mse=[1e3 * x for x in A['diff']['pw_minus_mse']['mean']], snr_minus_mse=[1e3 * x for x in A['diff']['snr_minus_mse']['mean']],
                 pw_per_fold_total=[1e3 * x for x in A['diff']['pw_minus_mse']['total_per_fold']], snr_per_fold_total=[1e3 * x for x in A['diff']['snr_minus_mse']['total_per_fold']],
                 pw_per_fold_bins=[[1e3 * x for x in row] for row in A['diff']['pw_minus_mse']['per_fold']], snr_per_fold_bins=[[1e3 * x for x in row] for row in A['diff']['snr_minus_mse']['per_fold']],
                 mean_r_k={m: A['models'][m] for m in ('mse', 'pw', 'snr')})
        out[tag] = r
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    bins = out['b12']['bins']
    print('contribution of each PCA rank bin to the gain over MSE of the headline mean r (x1e3), mean over folds 5, 7, 2, 8 [folds positive]')
    for fam, key in (('PW - MSE', 'pw_minus_mse'), ('SNR - MSE', 'snr_minus_mse')):
        print('\n%s' % fam)
        print('%-24s ' % 'triple' + ' '.join('%9s' % b for b in bins) + '  |  total  per fold')
        for tag, lab, _ in TRIPLES:
            r = out[tag]
            pf = r['pw_per_fold_bins' if key == 'pw_minus_mse' else 'snr_per_fold_bins']
            tot = r['pw_per_fold_total' if key == 'pw_minus_mse' else 'snr_per_fold_total']
            cells = []
            for i in range(len(bins)):
                pos = sum(1 for row in pf if row[i] > 0)
                cells.append('%+6.2f[%d]' % (r[key][i], pos))
            print('%-24s ' % lab + ' '.join('%9s' % c for c in cells) + '  | %+6.2f  ' % sum(r[key]) + ' '.join('%+.2f' % t for t in tot))
    print('\nmean r_k per bin (mean over folds)')
    for m in ('mse', 'pw', 'snr'):
        print(m)
        for tag, lab, _ in TRIPLES:
            print('  %-24s ' % lab + ' '.join('%9.4f' % x for x in out[tag]['mean_r_k'][m]))
    print('PERDIR_COMPARE_DONE')


if __name__ == '__main__':
    main()
