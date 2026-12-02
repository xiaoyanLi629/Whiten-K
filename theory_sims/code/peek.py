import json, sys, numpy as np
f = sys.argv[1]
rows = [json.loads(l) for l in open(f)]
bins = [(0,1),(1,3),(3,8),(8,20),(20,64),(64,128),(128,150)]
for r in rows:
    ee = r['eval_epochs']
    print('==', r['arm'], 'sel', r['sel']['epoch'], 'big %.4f' % r['sel']['big'])
    print('  epochs      ', ee)
    print('  val max-lam ', np.round(np.max(r['val_r'], 1), 3).tolist())
    print('  big_r       ', np.round(r['big_r'], 3).tolist())
    if 'mode_refit' in r:
        mr = np.array(r['mode_refit']); mw = np.array(r['mode_raw'])
        for lab, arr in [('refit', mr), ('raw', mw)]:
            for (a, b) in bins:
                print('  mode %-5s k%3d-%3d' % (lab, a+1, b), np.round(arr[:, a:b].mean(1), 2).tolist())
