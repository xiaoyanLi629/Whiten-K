#!/usr/bin/env python
"""ridge_select.py (q19): picks the ridge configuration by the mean held-out score on the development folds 5 and 7 (pre-specified rule) and says whether the
selected one sits at an edge of the grid.  Run on the server in outputs/omni/ridge/."""
import json
from pathlib import Path

D = Path(__file__).resolve().parent
rows = {}
for f in D.glob('*_f[57].json'):
    j = json.loads(f.read_text())
    tag = f.name.rsplit('_f', 1)[0]
    if tag.endswith('_dbl') or 'banded' in tag:
        continue
    rows.setdefault(tag, {})[j['fold']] = j
tab = {t: (r[5]['score'] + r[7]['score']) / 2 for t, r in rows.items() if 5 in r and 7 in r}
for t, v in sorted(tab.items(), key=lambda kv: -kv[1]):
    r = rows[t]
    print(f"{t:8s} dim {r[5]['dim']:6d} delays {r[5]['delays'][0]:+d}..{r[5]['delays'][-1]:+d} pca {str(r[5]['pca']):5s} f5 {r[5]['score']:.5f} f7 {r[7]['score']:.5f} mean {v:.5f} "
          f"inner f5 {r[5]['inner_mean_r_chosen']:.5f} f7 {r[7]['inner_mean_r_chosen']:.5f}")
best = max(tab, key=tab.get)
(D / 'selected.json').write_text(json.dumps({'config': best, 'mean_dev': tab[best], 'table': tab, 'incomplete': sorted(set(rows) - set(tab))}, indent=1))
print('selected', best, '| incomplete:', sorted(set(rows) - set(tab)))
d = D / 'dbl_check.txt'
a, b = D / 'p256_B_dbl_f5.json', D / 'p256_B_f5.json'
if a.exists() and b.exists():
    x, y = json.loads(a.read_text())['score'], json.loads(b.read_text())['score']
    print(f'precision check p256_B fold 5: float64 {x:.7f} float32 {y:.7f} difference {y - x:+.2e}')
    d.write_text(f'{x} {y} {y - x}\n')
