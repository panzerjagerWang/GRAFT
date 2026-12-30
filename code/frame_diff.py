"""Per-frame comparison of the two augmentations: correctly detected annotated animals (confidence >= 0.25, IoU >= 0.5, class right)
and false detections per test frame, for seeds 0-9 of the test comparison (results/frame_diff.json).  Frames with collected specimens
(class 13 of labels14_insitu) are left out, as in the figure of the frames on which the two models differ.

    python code/frame_diff.py data results/my_frame_diff.json runs/test
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import iou, ioa, load_gt  # noqa: E402

root, out, RUNS = sys.argv[1], sys.argv[2], sys.argv[3]
THR = 0.25


def counts(gb, gc, ign, p):
    keep = np.array(p['conf']) >= THR
    db = np.array(p['xyxyn'], float).reshape(-1, 4)[keep]
    ds = np.array(p['conf'], float)[keep]
    dc = np.array(p['cls'], int)[keep]
    used = np.zeros(len(gb), bool)
    m = iou(db, gb)
    near = (ioa(db, ign).max(1) >= 0.5) if len(ign) and len(db) else np.zeros(len(db), bool)
    tp = fp = 0
    for i in np.argsort(-ds, kind='stable'):
        cand = np.where(~used & (gc == dc[i]) & (m[i] >= 0.5))[0] if len(gb) else []
        if len(cand):
            used[cand[np.argmax(m[i, cand])]] = True
            tp += 1
        elif not near[i]:
            fp += 1
    return tp, fp


res = {}
for t in ['T1', 'T2', 'T3', 'T4', 'T5']:
    stems = [os.path.basename(l.strip())[:-4] for l in open(os.path.join(root, 'lists', f'test_{t}.txt')) if l.strip()]
    keep = []
    for s in stems:
        spec = os.path.join(root, 'labels14_insitu', s + '.txt')
        if not any(l.strip() and int(l.split()[0]) == 13 for l in open(spec)):
            keep.append(s)
    gt = load_gt(root, keep)
    animals = [s for s in keep if len(gt[s][0])]
    per_seed = []
    for seed in range(10):
        pd = json.load(open(os.path.join(RUNS, f't_B0_base_s{seed}', 'pred_test_cruise.json')))
        pg = json.load(open(os.path.join(RUNS, f't_GRAFT_s_photo_s{seed}', 'pred_test_cruise.json')))
        more = fewer = same = 0
        tpd = tpg = fpd = fpg = 0
        for s in keep:
            gb, gc, ign = gt[s]
            a, fa = counts(gb, gc, ign, pd[s])
            b, fb = counts(gb, gc, ign, pg[s])
            tpd += a; tpg += b; fpd += fa; fpg += fb
            if s in animals:
                more += b > a; fewer += b < a; same += b == a
        per_seed.append(dict(graft_more=more, graft_fewer=fewer, same=same, tp_default=tpd, tp_graft=tpg, fp_default=fpd, fp_graft=fpg))
    agg = {k: [float(np.mean([p[k] for p in per_seed])), float(np.std([p[k] for p in per_seed], ddof=1))] for k in per_seed[0]}
    res[t] = dict(frames=len(keep), frames_with_animals=len(animals), animals=int(sum(len(gt[s][0]) for s in keep)), mean_sd=agg,
                  seed0=per_seed[0])
    print(t, res[t]['frames'], res[t]['frames_with_animals'], res[t]['animals'], {k: round(v[0], 1) for k, v in agg.items()})
json.dump(res, open(out, 'w'), indent=1)
