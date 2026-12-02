# -*- coding: utf-8 -*-
"""make_summary.py: merges the results_*.json files into one results_summary.json and lists every output file."""
import glob
import json
import os

SIM = '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim'
out = {'note': 'all gains are validation-selected test r minus validation-selected MSE test r of the same data seed (paired), on 3200 held-out samples; ci = 95% t-interval over seeds'}
for name in ['E1', 'E2', 'E3_T', 'E3o', 'E9', 'misc', 'basis', 'heuristic']:
    f = '%s/out/results_%s.json' % (SIM, name)
    if os.path.exists(f):
        out[name] = json.load(open(f))
files = sorted(glob.glob(SIM + '/figs/*.png')) + sorted(glob.glob(SIM + '/out/results_*.json')) + sorted(glob.glob(SIM + '/code/*.py'))
out['files'] = files
json.dump(out, open(SIM + '/results_summary.json', 'w'), indent=1, default=float)
print('wrote results_summary.json; %d files listed' % len(files))
for f in files:
    print(f)
