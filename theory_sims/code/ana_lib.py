# -*- coding: utf-8 -*-
"""ana_lib.py: loading and paired statistics for the synthetic experiments (all selection was done on validation inside run_job.py)."""
import glob
import json
import re
import sys

import numpy as np

SIM = '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim'
sys.path.insert(0, SIM + '/code')


def load_rows(patterns, keep=None):
    rows = []
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            for line in open(f):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if keep is not None and not keep(r):
                    continue
                rows.append(r)
    return rows


def index(rows):
    """idx[(tag, n, lr)][arm][seed] = row"""
    idx = {}
    for r in rows:
        idx.setdefault((r['tag'], r['n'], r['lr']), {}).setdefault(r['arm'], {})[r['seed']] = r
    return idx


def kval(arm):
    m = re.match(r'^[a-z]+(\d+)', arm)
    return int(m.group(1)) if m else 0


def tcrit(df):
    from scipy import stats
    return float(stats.t.ppf(0.975, max(df, 1)))


def paired(idx_cell, arm, ref='mse', metric='big'):
    """per-seed differences arm - ref for the validation-selected score; returns (diffs array, seeds)"""
    a, b = idx_cell.get(arm, {}), idx_cell.get(ref, {})
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s]['sel'][metric] - b[s]['sel'][metric] for s in seeds])
    return d, seeds


def summ(d):
    """mean, standard error, 95 percent t-interval half width, n"""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return dict(mean=np.nan, se=np.nan, ci=np.nan, n=0)
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return dict(mean=float(d.mean()), se=float(se), ci=float(tcrit(n - 1) * se) if n > 1 else np.nan, n=n)


def level(idx_cell, arm, metric='big'):
    v = [r['sel'][metric] for r in idx_cell.get(arm, {}).values()]
    return summ(v)


def kstar(Ks, g):
    """location of the maximum of the mean gain curve: argmax, plus a parabola through the three points around the maximum in log2 K"""
    Ks, g = np.asarray(Ks, float), np.asarray(g, float)
    i = int(np.nanargmax(g))
    if 0 < i < len(Ks) - 1:
        x = np.log2(Ks[i - 1:i + 2])
        y = g[i - 1:i + 2]
        A = np.vstack([x ** 2, x, np.ones(3)]).T
        c = np.linalg.solve(A, y)
        if c[0] < 0:
            xm = -c[1] / (2 * c[0])
            xm = float(np.clip(xm, x[0], x[2]))
            return float(Ks[i]), float(2 ** xm)
    return float(Ks[i]), float(Ks[i])


def fmt(s, nd=4):
    if not np.isfinite(s['mean']):
        return 'n/a'
    ci = s['ci']
    return '%+.*f +-%.*f' % (nd, s['mean'], nd, ci) if np.isfinite(ci) else '%+.*f' % (nd, s['mean'])
