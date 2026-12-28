"""Further metrics of the test runs of YOLO26n from their predictions (columns mAP75, precision and recall of Tables 2 and S13,
results/test_extra_boot0.csv).

For every finished run t_<method>_s<seed> of the given folders: the mAP at an intersection over union of 0.75 over the main taxa,
and the precision and recall of the named taxa at a confidence threshold of 0.25 and an intersection over union of 0.5, with the
matching of evaluate.py.

    python code/extra_metrics.py --root data --runs runs/test,runs/test_more,runs/components --out results/my_test_extra.csv
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

import evaluate as ev

T75 = int(np.argmin(np.abs(np.asarray(ev.IOUS) - 0.75)))


def extra(pred, names, gt, main):
    per, agn, n_gt, _ = ev.collect(pred, gt, names, 0.25)
    ap75 = []
    for c in main:
        s, tp, img, keep = per[c]
        m = keep[:, T75]
        ap75.append(ev.ap_from(s[m], tp[m, T75], float(n_gt[:, c].sum())))
    tp_n = fp_n = 0
    named = [c for c in range(len(ev.TAXA)) if ev.TAXA[c] != 'otherbio']
    for c in named:
        s, tp, img, keep = per[c]
        m = keep[:, 0] & (s >= 0.25)
        tp_n += int(tp[m, 0].sum())
        fp_n += int((~tp[m, 0]).sum())
    g = int(n_gt[:, named].sum())
    return dict(mAP75=float(np.nanmean(ap75)), precision=tp_n / max(tp_n + fp_n, 1), recall=tp_n / g, tp=tp_n, fp=fp_n, n_gt=g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--runs', required=True, help='comma-separated folders with runs t_<method>_s<seed>')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    main_c, rare_c = ev.load_classes(a.root)
    names = ev.names_of(a.root, 'test_cruise')
    gt = ev.load_gt(a.root, names)
    rows = []
    for base in a.runs.split(','):
        for d in sorted(glob.glob(os.path.join(base, 't_*_s*'))):
            m = re.match(r't_(.+)_s(\d+)$', os.path.basename(d))
            if not m or not os.path.exists(os.path.join(d, 'done.json')):
                continue
            ex = extra(json.load(open(os.path.join(d, 'pred_test_cruise.json'))), names, gt, main_c)
            rows.append(dict(method=m.group(1), seed=int(m.group(2)), **ex))
            print(rows[-1], flush=True)
    rows.sort(key=lambda r: (r['method'], r['seed']))
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
