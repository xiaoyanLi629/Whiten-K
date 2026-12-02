import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/audit/leakage/code')
import things_train as tt
S = '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad'
D = S + '/audit/leakage/data'
c0, Y0, concepts, fold = tt.load_parc(S + '/things_parc')
for tag, subs, k in [('tgt_test', ['01'], 0), ('oth_test', ['02', '03', '06'], 0), ('tgt_iv', ['01'], 1), ('oth_iv', ['02', '03', '06'], 1)]:
    c1, Y1, _, f1 = tt.load_parc('%s/parc_%s' % (D, tag))
    assert c1 == c0 and (f1 == fold).all()
    for s in tt.SUBS:
        diff_rows = np.where((Y1[s] != Y0[s]).any(1))[0]
        expect = np.where(fold == k)[0] if s in subs else np.array([], dtype=int)
        print('%-9s sub-%s changed rows %4d  == fold-%d rows: %s' % (tag, s, len(diff_rows), k, bool(np.array_equal(diff_rows, expect))))
c1, Y1, _, f1 = tt.load_parc(D + '/parc_nonshared')
print('nonshared: shared-image Y identical in all subjects:', all(np.array_equal(Y1[s], Y0[s]) for s in tt.SUBS))
