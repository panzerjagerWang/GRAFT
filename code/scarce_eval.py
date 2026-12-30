"""Scores of the runs of the public settings with a scarce class (Fig. 10 of the paper): DUO or RUOD with one class reduced to
about ten boxes and the J-EDI archive.

For every finished run: AP50 of the scarce class, of the two other classes that the archive holds and their mean, on the test set
of the target data set, with the matching and the 101-point interpolation of evaluate.py.  Means and standard deviations over the
seeds, and Welch t-tests of GRAFT against the default augmentation and against plain copy-paste for each scarce class,
Holm-corrected over the six tests.

    python code/scarce_eval.py --root data_scarce --runs runs/scarce --out results/my_scarce_boot0.csv
    python code/scarce_eval.py --root data_scarce --runs runs/scarce_ruod --target ruod --out results/my_scarce_ruod_boot0.csv

The csv holds one row per run, in the format of results/scarce_boot0.csv and results/scarce_ruod_boot0.csv.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
from scipy import stats

import evaluate as ev

RARE = dict(sta='seastar', ech='urchin', hol='cucumber')
DUO = dict(sta='starfish', ech='echinus', hol='holothurian')
ORDER = ['B0_base', 'B6_photo', 'B11_rfs_paste', 'B10_context_collage', 'B3_naive_paste', 'GRAFT_s_norelight', 'GRAFT_s', 'GRAFT_s_photo']


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--target', default='duo', choices=['duo', 'ruod'])
    a = ap.parse_args()
    tag = 'k' if a.target == 'duo' else 'k2'
    names = ev.names_of(a.root, a.target + '_test')
    rows = []
    for d in sorted(glob.glob(os.path.join(a.runs, tag + '_*_s*'))):
        m = re.match(tag + r'_(.+)_r(sta|ech|hol)(_n\d+)?_s(\d+)$', os.path.basename(d))
        f = os.path.join(d, f'pred_{a.target}_test.json')
        if not m or not os.path.exists(os.path.join(d, 'done.json')) or not os.path.exists(f):
            continue
        meth, c, dose, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
        r = ev.evaluate(a.root, json.load(open(f)), names)
        rows.append(dict(scarce_class=DUO[c], boxes=int(dose[2:]) if dose else 10, method=meth, seed=seed, AP50_scarce=r['AP50'][RARE[c]],
                         AP50_starfish=r['AP50']['seastar'], AP50_echinus=r['AP50']['urchin'], AP50_holothurian=r['AP50']['cucumber'],
                         AP50_other_two=float(np.mean([r['AP50'][t] for k, t in RARE.items() if k != c]))))
    rows.sort(key=lambda r: (list(DUO.values()).index(r['scarce_class']), r['boxes'], ORDER.index(r['method']) if r['method'] in ORDER else 99, r['seed']))
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report(rows, a.target)


def report(rows, target='duo'):
    """Means over the seeds and the planned tests, from rows in the format of results/scarce_boot0.csv."""
    val = lambda c, n, m, k='AP50_scarce': [100 * float(r[k]) for r in rows if r['scarce_class'] == c and int(r['boxes']) == n and r['method'] == m]  # noqa: E731
    out = {}
    print(f'AP50 (%) of the scarce class on the {target.upper()} test set, mean and standard deviation over the seeds')
    for c in DUO.values():
        for m in ORDER:
            v = val(c, 10, m)
            if v:
                out[(c, m)] = v
                print(f"  {c:12s} {m:20s} {np.mean(v):5.1f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:4.1f}  (n={len(v)})   other two classes {np.mean(val(c, 10, m, 'AP50_other_two')):5.1f}")
    keys, ps = [], []
    for c in DUO.values():
        for o in ('B0_base', 'B3_naive_paste'):
            g, b = out.get((c, 'GRAFT_s_photo'), []), out.get((c, o), [])
            if len(g) > 1 and len(b) > 1:
                keys.append((c, o, np.mean(g) - np.mean(b)))
                ps.append(stats.ttest_ind(g, b, equal_var=False)[1])
    for (c, o, d), p, q in zip(keys, ps, holm(np.array(ps)) if ps else []):
        print(f'  {c:12s} GRAFT - {o:16s} {d:+6.2f}  p {p:.4f}  Holm {q:.4f}')
    for n in (30, 100):
        v = {m: val('starfish', n, m) for m in ('B0_base', 'GRAFT_s')}
        if all(v.values()):
            print(f"  {n} starfish boxes: default {np.mean(v['B0_base']):.1f} (n={len(v['B0_base'])}), GRAFT without the photometric step {np.mean(v['GRAFT_s']):.1f} (n={len(v['GRAFT_s'])})")
    return out


if __name__ == '__main__':
    main()
