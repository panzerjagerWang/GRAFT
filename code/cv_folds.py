"""Cross-validation scores as used in the paper (Tables II and III, results/cv_boot0.csv).

Each fold model is scored on its own held-out dives, and the paper averages the mAP50 of the four folds.  aggregate.py without
--test instead merges the predictions of the four folds and scores them as one set.

    python code/cv_folds.py --root data --runs runs/cv --out results/my_cv_boot0.csv

One csv row per method and seed with the mAP50 of the four folds, for the runs cv_<method>_f<k>_s<seed> that have all four folds.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate import evaluate, names_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--runs', required=True, help='comma-separated folders with the cross-validation runs')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    runs = {}
    for base in a.runs.split(','):
        for d in sorted(glob.glob(os.path.join(base, 'cv_*'))):
            m = re.match(r'cv_(.+)_f(\d)_s(\d+)$', os.path.basename(d))
            if m and os.path.exists(os.path.join(d, 'done.json')):
                runs.setdefault((m.group(1), int(m.group(3))), {}).setdefault(int(m.group(2)), d)
    names = {k: names_of(a.root, f'fold{k}_heldout') for k in range(4)}
    rows = []
    for (method, seed), folds in sorted(runs.items()):
        if len(folds) < 4:
            continue
        row = dict(method=method, seed=seed)
        for k in range(4):
            pred = json.load(open(os.path.join(folds[k], f'pred_fold{k}_heldout.json')))
            row[f'fold{k}_mAP50'] = evaluate(a.root, pred, names[k])['mAP50']
        rows.append(row)
        print(method, seed, ' '.join(f"{100 * row[f'fold{k}_mAP50']:.1f}" for k in range(4)), flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
