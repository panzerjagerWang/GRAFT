"""Precision-recall curves and confusion matrices of the test comparison (Fig. 6(b), Figs. S2 and S3, results/pr_confusion.json).

From the test predictions of the seven methods and ten seeds on the pooled cruise test frames (test_cruise):
- precision-recall curve of every main taxon at IoU 0.5 as the monotone envelope sampled at 101 recall points (as
  evaluate.ap_from), averaged over the main taxa, so that the area under the mean curve is the mAP50 of evaluate.py;
  the rare group pools its taxa into one curve, as rare_AP50; curves are then averaged over the ten seeds;
- confusion matrix at a confidence threshold of 0.25: detections and annotated boxes are matched class-agnostically at
  IoU 0.5 (greedy by confidence, as the Ultralytics confusion matrix); a matched pair counts in (annotated taxon,
  detected taxon), an unmatched box in (annotated taxon, background), an unmatched detection in (background, detected
  taxon) unless it lies for at least half of its area inside an animal of unknown taxon; counts are summed over seeds.

    python code/pr_confusion.py --root data --runs runs/test --stats results/my_stats.json --out results/my_pr_confusion.json
"""
import argparse
import json
import os

import numpy as np

import evaluate as ev

METHODS = ['B0_base', 'B11_rfs_paste', 'B10_context_collage', 'B3_naive_paste', 'B6_photo', 'GRAFT_s', 'GRAFT_s_photo']
X = np.linspace(0, 1, 101)
CONF = 0.25


def envelope(scores, tp, n_gt):
    """Monotone precision envelope at the 101 recall points, the curve whose trapezoid area is evaluate.ap_from."""
    o = np.argsort(-scores, kind='stable')
    t = tp[o].astype(float)
    ctp, cfp = np.cumsum(t), np.cumsum(1 - t)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], rec, [rec[-1] if len(rec) else 1.0], [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0], [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    return np.interp(X, mrec, mpre)


def confusion(pred, gt, names):
    K = len(ev.TAXA)                       # 13 classes, index K = background
    cm = np.zeros((K + 1, K + 1), int)     # rows annotated, columns detected
    for n in names:
        gb, gc, ign = gt[n]
        p = pred.get(n, dict(xyxyn=[], conf=[], cls=[]))
        db = np.asarray(p['xyxyn'], float).reshape(-1, 4)
        ds = np.asarray(p['conf'], float)
        dc = np.asarray(p['cls'], int)
        sel = ds >= CONF
        db, ds, dc = db[sel], ds[sel], dc[sel]
        m = ev.iou(db, gb)
        used = np.zeros(len(gb), bool)
        near_ign = (ev.ioa(db, ign).max(1) >= 0.5) if len(ign) and len(db) else np.zeros(len(db), bool)
        for i in np.argsort(-ds, kind='stable'):
            if len(gb):
                cand = np.where(~used & (m[i] >= 0.5))[0]
                if len(cand):
                    j = cand[np.argmax(m[i, cand])]
                    used[j] = True
                    cm[gc[j], dc[i]] += 1
                    continue
            if not near_ign[i]:
                cm[K, dc[i]] += 1
        for j in np.where(~used)[0]:
            cm[gc[j], K] += 1
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--runs', required=True, help='folder with the runs t_<method>_s<seed> of the test comparison')
    ap.add_argument('--stats', required=True, help='output of test_stats.py, to check the area under the mean curve')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ROOT = a.root
    main_t, rare_t = ev.load_classes(ROOT)
    names = ev.names_of(ROOT, 'test_cruise')
    gt = ev.load_gt(ROOT, names)
    stats = json.load(open(a.stats))
    out = {'recall': X.tolist(), 'conf_threshold': CONF, 'taxa': ev.TAXA, 'main': [ev.TAXA[c] for c in main_t],
           'rare': [ev.TAXA[c] for c in rare_t], 'methods': {}}
    for m in METHODS:
        curves_main, curves_rare, cms, areas = [], [], [], []
        for s in range(10):
            pred = json.load(open(os.path.join(a.runs, f't_{m}_s{s}', 'pred_test_cruise.json')))
            per, agn, n_gt, _ = ev.collect(pred, gt, names, CONF)
            cs = []
            for c in main_t:
                sc, tp, img, keep = per[c]
                k = keep[:, 0]
                cs.append(envelope(sc[k], tp[k, 0], n_gt[:, c].sum()))
            mc = np.mean(cs, 0)
            curves_main.append(mc)
            areas.append(float(np.trapezoid(mc, X)))
            rs = [per[c] for c in rare_t]
            sc, tp, img, keep = (np.concatenate([r[i] for r in rs]) for i in range(4))
            k = keep[:, 0]
            curves_rare.append(envelope(sc[k], tp[k, 0], n_gt[:, rare_t].sum()))
            cms.append(confusion(pred, gt, names))
        key = 'GRAFT' if m == 'GRAFT_s_photo' else m
        rep = stats['methods'][key]['test']['mAP50'][0]
        assert abs(np.mean(areas) - rep) < 1e-6, (m, np.mean(areas), rep)    # same mAP50 as the paper
        out['methods'][key] = {'pr_main': np.mean(curves_main, 0).tolist(), 'pr_rare': np.mean(curves_rare, 0).tolist(),
                               'mAP50_from_curve': float(np.mean(areas)), 'confusion': np.sum(cms, 0).tolist()}
        print(m, 'mAP50 from the mean curve %.4f (paper %.4f)' % (np.mean(areas), rep))
    json.dump(out, open(a.out, 'w'))


if __name__ == '__main__':
    main()
