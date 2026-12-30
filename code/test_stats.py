"""Statistics of the planned test comparison (the tests and intervals of results/test_stats.json).

    python code/test_stats.py --root data --runs runs/test --graft GRAFT_s_photo --b0 B0_base --b3 B3_naive_paste \
        --existing B3_naive_paste,B10_context_collage,B11_rfs_paste --boot 1000 --out results/my_stats.json

For every test run t_<method>_s<seed> the predictions on test_cruise are scored on the pooled test frames, on each of T1 to T5 and
on the condition subsets (lists/cond_*.txt) and, when labels14_insitu exists, on the in-situ labels, with an image bootstrap whose resamples are shared by all runs (same seed, same image
list).  Reported per method: mean and standard deviation over seeds of mAP50, mAP50-95, rare-group AP50, class-agnostic AP50 and
false positives per empty frame; 95% intervals of the seed-averaged mAP50 per set, from the shared resamples.  Planned comparisons:
GRAFT against B0, against the existing method with the highest mean pooled mAP50 among --existing, and against plain copy-paste,
each a Welch t-test over the per-seed pooled mAP50, Holm-corrected over the three.  Scores of each run are cached in the run folder.
The runs of GRAFT (--graft, its run name) are reported under the key GRAFT, and the run name is kept as graft_config.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate import evaluate, names_of  # noqa: E402

METRICS = ['mAP50', 'mAP50-95', 'rare_AP50', 'agnostic_AP50', 'fp_per_empty_image']


def sets_of(root):
    import csv
    names = names_of(root, 'test_cruise')
    split = {r['name']: r['split'] for r in csv.DictReader(open(os.path.join(root, 'images.csv')))}
    out = {'test': names}
    for s in ['T1', 'T2', 'T3', 'T4', 'T5']:
        out[s] = [n for n in names if split.get(n) == s]
    for f in sorted(glob.glob(os.path.join(root, 'lists', 'cond_*.txt'))):
        out[os.path.basename(f)[5:-4]] = names_of(root, os.path.basename(f)[:-4])
    return out


def score_run(job):
    d, root, boot = job
    cache = os.path.join(d, f'e2_scores_boot{boot}.json')
    pred_f = os.path.join(d, 'pred_test_cruise.json')
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(pred_f):
        return d, json.load(open(cache))
    pred = json.load(open(pred_f))
    out = {}
    for s, names in sets_of(root).items():
        if not names:
            continue
        r = evaluate(root, pred, names, boot=boot, seed=0, keep_boot=True)
        out[s] = {k: r[k] for k in METRICS} | {'boot_mAP50': r.get('boot_values', {}).get('mAP50', [])}
    if os.path.isdir(os.path.join(root, 'labels14_insitu')):  # specimens on the vehicle as ignore regions (make_insitu_labels.py)
        r = evaluate(root, pred, sets_of(root)['test'], boot=boot, seed=0, keep_boot=True, gt_dir='labels14_insitu')
        out['test_insitu'] = {k: r[k] for k in METRICS} | {'boot_mAP50': r.get('boot_values', {}).get('mAP50', [])}
    json.dump(out, open(cache, 'w'))
    return d, out


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--graft', default='GRAFT_s_photo')
    ap.add_argument('--b0', default='B0_base')
    ap.add_argument('--b3', default='B3_naive_paste')
    ap.add_argument('--existing', required=True)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dirs = [d for d in glob.glob(os.path.join(a.runs, 't_*_s*')) if os.path.exists(os.path.join(d, 'done.json'))]
    with Pool(a.workers) as pool:
        scores = dict(pool.map(score_run, [(d, a.root, a.boot) for d in dirs]))
    by = defaultdict(dict)
    for d, sc in scores.items():
        m = re.match(r't_(.+)_s(\d+)$', os.path.basename(d))
        by[m.group(1)][int(m.group(2))] = sc
    res = {'methods': {}, 'comparisons': [], 'graft_config': a.graft}
    if a.graft != 'GRAFT' and a.graft in by:
        assert 'GRAFT' not in by, 'test runs named t_GRAFT exist next to the final configuration'
        by['GRAFT'] = by.pop(a.graft)
        a.graft = 'GRAFT'
    for meth, seeds in sorted(by.items()):
        r = {'seeds': sorted(seeds)}
        for s in next(iter(seeds.values())):
            r[s] = {k: [float(np.nanmean([v[s][k] for v in seeds.values()])), float(np.nanstd([v[s][k] for v in seeds.values()], ddof=1))]
                    for k in METRICS}
            bm = np.nanmean(np.array([v[s]['boot_mAP50'] for v in seeds.values()]), axis=0)
            r[s]['mAP50_ci95_seedmean'] = [float(np.nanpercentile(bm, 2.5)), float(np.nanpercentile(bm, 97.5))]
        res['methods'][meth] = r
    ex = [m for m in a.existing.split(',') if m in by]
    best = max(ex, key=lambda m: res['methods'][m]['test']['mAP50'][0]) if ex else None
    comps = [c for c in [a.b0, best, a.b3] if c and c in by and c != a.graft]
    comps = list(dict.fromkeys(comps))
    g = [by[a.graft][s]['test']['mAP50'] for s in sorted(by[a.graft])] if a.graft in by else []
    ps = []
    for c in comps:
        x = [by[c][s]['test']['mAP50'] for s in sorted(by[c])]
        t = stats.ttest_ind(g, x, equal_var=False)
        diff_boot = (np.nanmean(np.array([v['test']['boot_mAP50'] for v in by[a.graft].values()]), axis=0)
                     - np.nanmean(np.array([v['test']['boot_mAP50'] for v in by[c].values()]), axis=0))
        res['comparisons'].append(dict(against=c, graft_mean=float(np.mean(g)), other_mean=float(np.mean(x)), diff=float(np.mean(g) - np.mean(x)),
                                       t=float(t.statistic), p=float(t.pvalue),
                                       diff_ci95_boot=[float(np.nanpercentile(diff_boot, 2.5)), float(np.nanpercentile(diff_boot, 97.5))]))
        ps.append(t.pvalue)
    for c, pa in zip(res['comparisons'], holm(np.array(ps)) if ps else []):
        c['p_holm'] = float(pa)
    res['best_existing'] = best
    json.dump(res, open(a.out, 'w'), indent=1)
    for meth, r in res['methods'].items():
        print(f"{meth:24s} n={len(r['seeds'])}  mAP50 {r['test']['mAP50'][0]:.4f} +- {r['test']['mAP50'][1]:.4f}  rare {r['test']['rare_AP50'][0]:.4f}"
              f"  agn {r['test']['agnostic_AP50'][0]:.4f}  fp/empty {r['test']['fp_per_empty_image'][0]:.3f}")
    for c in res['comparisons']:
        print(f"GRAFT vs {c['against']}: diff {c['diff']:+.4f}  p {c['p']:.4g}  p_holm {c['p_holm']:.4g}  boot CI {c['diff_ci95_boot']}")


if __name__ == '__main__':
    main()
