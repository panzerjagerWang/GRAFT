"""Time each compared augmentation on single training frames (one process, CPU), the training cost reported in the paper
(aug_ms of results/training_cost.json).

    python code/aug_timing.py --root data --bank bank --out results/my_aug_timing.json [--n 400] [--methods a,b]

The frames are the first n cruise frames of cruise_trainval in list order, loaded once into memory; each augmentation is applied to
every frame with its training probability, and the mean and the 95th percentile of the wall time per frame are reported in ms.
Augmentations that act inside the Ultralytics loader (repeat-factor sampling, MixUp) are not timed here.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import augment  # noqa: E402
from aug_samples import ListDataset  # noqa: E402

METHODS = ['B3_naive_paste', 'B5_poisson_paste', 'B6_photo', 'B7_ocenv', 'B8_ampmix', 'B9_lumiaug', 'B10_context_collage', 'GRAFT_s', 'GRAFT_s_photo']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--bank', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--methods', default=','.join(METHODS))
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, 'methods.json')))
    names = [os.path.basename(l.strip())[:-4] for l in open(os.path.join(a.root, 'lists', 'cruise_trainval.txt')) if l.strip()][:a.n]
    ds = ListDataset(a.root, names)
    labels = [ds.label(i) for i in range(len(names))]
    out = {}
    for m in a.methods.split(','):
        c = cfg[m]
        args = dict(c['args'])
        args = {'bank': a.bank, 'root': a.root, 'train_lists': 'cruise_trainval', **({'graft': args} if '+' in c['aug'] else args)}
        aug = augment.build(c['aug'], args)
        rng = np.random.default_rng(0)
        for lab in labels[:20]:  # warm-up: file caches and lazy loads
            aug(dict(lab, img=lab['img'].copy(), instances=lab['instances'].__class__(lab['instances'].bboxes.copy(), lab['instances'].segments, None, bbox_format='xywh', normalized=True)), rng, ds)
        t = []
        for lab in labels:
            l2 = dict(lab, img=lab['img'].copy(), instances=lab['instances'].__class__(lab['instances'].bboxes.copy(), lab['instances'].segments, None, bbox_format='xywh', normalized=True))
            t0 = time.perf_counter()
            aug(l2, rng, ds)
            t.append((time.perf_counter() - t0) * 1000)
        out[m] = dict(mean_ms=round(float(np.mean(t)), 2), p95_ms=round(float(np.percentile(t, 95)), 2), frames=len(t))
        print(m, out[m], flush=True)
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
