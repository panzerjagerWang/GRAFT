"""Scores of the runs on the public data sets (Table VIII of the paper).

For every finished run of the run folder and every test list: AP50 and AP (mean over IoU 0.5 to 0.95) of each class with the matching
and the 101-point interpolation of evaluate.py, their means over the classes that have boxes in that list, and precision and recall
at a confidence of 0.25.  Boxes of other RUOD classes are ignore regions.  Means and standard deviations over the seeds.

    python code/pub_eval.py --root data_pub --runs runs/public --out results/my_pub_boot0.csv

The csv holds one row per run and test list, in the format of results/pub_boot0.csv.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

import pub_common

pub_common.patch()
import evaluate as ev  # noqa: E402

LISTS = ['duo_test', 'oc_ruod_test', 'udd_test']


def score(pred, names, gt):
    per, agn, n_gt, _ = ev.collect(pred, gt, names, 0.25)
    out = {}
    tp_n = fp_n = 0
    for c, cname in enumerate(pub_common.CLASSES):
        s, tp, img, keep = per[c]
        g = float(n_gt[:, c].sum())
        aps = [ev.ap_from(s[keep[:, t]], tp[keep[:, t], t], g) for t in range(len(ev.IOUS))]
        out['AP50_' + cname] = aps[0]
        out['AP_' + cname] = float(np.mean(aps)) if g > 0 else float('nan')
        m = keep[:, 0] & (s >= 0.25)
        tp_n += int(tp[m, 0].sum())
        fp_n += int((~tp[m, 0]).sum())
    out['mAP50'] = float(np.nanmean([out['AP50_' + c] for c in pub_common.CLASSES]))
    out['mAP'] = float(np.nanmean([out['AP_' + c] for c in pub_common.CLASSES]))
    out['precision'] = tp_n / max(tp_n + fp_n, 1)
    out['recall'] = tp_n / max(int(n_gt.sum()), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='data folder written by build_public.py')
    ap.add_argument('--runs', required=True, help='folder with the runs p_<method>_s<seed>')
    ap.add_argument('--out', default=None, help='csv with one row per run and test list')
    a = ap.parse_args()
    names = {l: ev.names_of(a.root, l) for l in LISTS if os.path.exists(os.path.join(a.root, 'lists', l + '.txt'))}
    gts = {l: ev.load_gt(a.root, n) for l, n in names.items()}
    runs, rows = {}, []
    for d in sorted(glob.glob(os.path.join(a.runs, 'p_*_s*'))):
        if not os.path.exists(os.path.join(d, 'done.json')):
            continue
        m = re.match(r'p_(.+)_s(\d+)$', os.path.basename(d))
        cache = os.path.join(d, 'pub_scores.json')
        if os.path.exists(cache):
            sc = json.load(open(cache))
        else:
            sc = {l: score(json.load(open(os.path.join(d, f'pred_{l}.json'))), names[l], gts[l]) for l in names}
            json.dump(sc, open(cache, 'w'), indent=1)
        runs.setdefault(m.group(1), {})[int(m.group(2))] = sc
        rows += [dict(method=m.group(1), seed=int(m.group(2)), list=l, **v) for l, v in sc.items()]
    for meth, by_seed in runs.items():
        seeds = sorted(by_seed)
        o = {}
        for l in names:
            o[l] = {k: [float(np.mean([by_seed[s][l][k] for s in seeds])),
                        float(np.std([by_seed[s][l][k] for s in seeds], ddof=1)) if len(seeds) > 1 else 0.0] for k in by_seed[seeds[0]][l]}
        print(f"{meth:22s} seeds {seeds} " + '  '.join(f"{l}: AP50 {100 * o[l]['mAP50'][0]:.1f}±{100 * o[l]['mAP50'][1]:.1f} AP {100 * o[l]['mAP'][0]:.1f}"
                                                         for l in names))
    if a.out and rows:
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
