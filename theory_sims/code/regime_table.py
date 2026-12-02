import json, sys, collections
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.OrderedDict()
for r in rows:
    by.setdefault(r['tag'], {})[r['arm']] = r
for tag, d in by.items():
    base = d.get('mse')
    print('== %s' % tag)
    for arm, r in d.items():
        s = r['sel']
        g = (s['big'] - base['sel']['big']) if base else float('nan')
        gs = (s['big_rsig'] - base['sel']['big_rsig']) if base else float('nan')
        print('  %-7s epoch %3d val %.4f test %.4f big %.4f (gain %+.4f)  big_rsig %.4f (gain %+.4f)' % (arm, s['epoch'], s['val'], s['test'], s['big'], g, s['big_rsig'], gs))
