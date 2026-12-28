"""Review effort: share of the annotated animals in situ that a biologist finds for a given number of candidate boxes (Fig. 8 and
Table S14, results/review_effort.csv).

The candidates of the 12 named taxa are ranked by confidence over all test frames.  Boxes at the same place with an intersection over
union of at least 0.7 count as one candidate with the higher confidence.  An animal is found when one of the inspected candidates
overlaps it with an intersection over union of at least 0.5, whatever the taxon of the candidate.  For a load of w boxes per frame the
first w times the number of frames candidates are inspected.

    python code/review_effort.py --root data --runs runs/test,runs/test_more,runs/components --out results/my_review_effort.csv
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

from evaluate import TAXA, ioa, iou, load_classes, load_gt, names_of

NAMED = [i for i, t in enumerate(TAXA) if t != 'otherbio']
SETS = ['T1', 'T2', 'T3', 'T4', 'T5']
LOADS = np.round(np.arange(0.1, 3.01, 0.1), 1)


def score(root, d):
    names = names_of(root, 'test_cruise')
    gt = load_gt(root, names, 'labels14_insitu')
    split = {x: t for t in SETS for x in names_of(root, 'test_' + t)}
    rare = load_classes(root)[1]
    pred = json.load(open(os.path.join(d, 'pred_test_cruise.json')))
    rows, meta = [], []                       # one row per candidate: confidence, animal found (any taxon) or -1, with the right taxon or -1
    for x in names:
        gb, gc, ign = gt[x]
        ok = np.isin(gc, NAMED)
        gb, gc = gb[ok], gc[ok]
        base = len(meta)
        meta += [(split[x], int(c)) for c in gc]
        p = pred[x]
        if not p['conf']:
            continue
        b, c, f = np.array(p['xyxyn'], float).reshape(-1, 4), np.array(p['cls'], int), np.array(p['conf'], float)
        keep = np.isin(c, NAMED)
        if len(ign):
            keep &= ioa(b, ign).max(1) < 0.5
        b, c, f = b[keep], c[keep], f[keep]
        o = np.argsort(-f, kind='stable')
        b, c, f = b[o], c[o], f[o]
        m_, sup = iou(b, b), np.zeros(len(b), bool)
        for i in range(len(b)):
            if not sup[i]:
                sup[i + 1:] |= m_[i, i + 1:] >= 0.7
        b, c, f = b[~sup], c[~sup], f[~sup]
        g = iou(b, gb) if len(gb) else np.zeros((len(b), 0))
        ua, ut = np.zeros(len(gb), bool), np.zeros(len(gb), bool)
        for i in range(len(b)):
            a = t = -1
            q = np.where(~ua & (g[i] >= 0.5))[0]
            if len(q):
                a = q[np.argmax(g[i, q])]
                ua[a] = True
            q = np.where(~ut & (g[i] >= 0.5) & (gc == c[i]))[0]
            if len(q):
                t = q[np.argmax(g[i, q])]
                ut[t] = True
            rows.append((f[i], base + a if a >= 0 else -1, base + t if t >= 0 else -1))
    r = np.array(rows)
    r = r[np.argsort(-r[:, 0], kind='stable')]
    cls = np.array([c for _, c in meta])
    st = np.array([t for t, _ in meta])
    israre = np.isin(cls, rare)
    out = []
    for w in LOADS:
        k = r[:int(round(w * len(names)))]
        found = np.zeros(len(cls), bool)
        found[k[k[:, 1] >= 0, 1].astype(int)] = True
        right = np.zeros(len(cls), bool)
        right[k[k[:, 2] >= 0, 2].astype(int)] = True
        out.append([w, found.mean(), right.mean(), found[israre].mean()] + [found[st == t].mean() for t in SETS])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data', help='data folder with lists/ and labels14_insitu/')
    ap.add_argument('--runs', required=True, help='run folders, separated by commas')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'seed', 'boxes_per_frame', 'any_taxon', 'right_taxon', 'rare_taxa'] + SETS)
        for d in sorted(x for r in a.runs.split(',') for x in glob.glob(os.path.join(r, 't_*_s*'))):
            if not os.path.exists(os.path.join(d, 'done.json')):
                continue
            m = re.match(r't_(.+)_s(\d+)$', os.path.basename(d))
            for q in score(a.root, d):
                w.writerow([m.group(1), m.group(2), q[0]] + [f'{x:.6f}' for x in q[1:]])
            print(m.group(1), m.group(2))


if __name__ == '__main__':
    main()
