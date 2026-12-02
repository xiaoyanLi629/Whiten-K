# leak_compare.py: compares the outputs of the leakage test.  usage: python3 leak_compare.py RUN_DIR ARMS(comma) SOURCE LINE FOLD
import sys, numpy as np
D, arms, src, line, f = sys.argv[1], sys.argv[2].split(','), sys.argv[3], sys.argv[4], sys.argv[5]
def load(tag, arm):
    return np.load('%s/%s/%s_%s_f%s_%s.npz' % (D, tag, src, line, f, arm))
FIELDS = ['pred_seed', 'inner_curve', 'best_epoch', 'best_lam', 'inner_r', 'r_seed']
def maxdiff(a, b, key):
    x, y = a[key].astype(np.float64), b[key].astype(np.float64)
    return float(np.abs(x - y).max())
print('%-10s %-8s ' % ('variant', 'arm') + ' '.join('%12s' % k for k in FIELDS))
for tag in ['base2', 'tgt_test', 'oth_test', 'oth_iv', 'feat_test', 'feat_iv', 'tgt_iv']:
    for arm in arms:
        try:
            a, b = load('base', arm), load(tag, arm)
        except Exception as e:
            print(tag, arm, 'missing', e); continue
        print('%-10s %-8s ' % (tag, arm) + ' '.join('%12.3g' % maxdiff(a, b, k) for k in FIELDS))
