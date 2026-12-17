"""Time of each detector for one frame (column Time of Table VII, results/latency.json).

Batch 1, 640 pixels, the first 200 frames of the cruise test list after 20 warm-up frames, weights of the seed-0 run with the default
augmentation.  The times are those that Ultralytics measures around its own stages with the GPU synchronized: preprocessing,
network forward pass, and post-processing.  Run it only while nothing else uses the GPU.

    python code/latency.py --root data --test runs/test --detectors runs/detectors --out results/my_latency.json [--device 0]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train import names_of  # noqa: E402

DETS = ['yolo26n', 'yolo26s', 'yolo11n', 'yolov8n', 'yolov10n', 'yolo12n', 'yolov9t', 'yolov5nu', 'rtdetr-l']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--test', required=True, help='folder with the run t_B0_base_s0 of YOLO26n')
    ap.add_argument('--detectors', required=True, help='folder with the runs t_B0_base_<detector>_s0')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='0')
    ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--warmup', type=int, default=20)
    a = ap.parse_args()
    import cv2
    import torch
    from ultralytics import YOLO
    names = names_of(a.root, 'test_cruise')[:a.warmup + a.frames]
    frames = [cv2.imread(os.path.join(a.root, 'images', n + '.jpg')) for n in names]
    res = dict(device=torch.cuda.get_device_name(0) if a.device != 'cpu' else 'cpu', frames=a.frames, warmup=a.warmup, imgsz=640,
               batch=1, detectors={})
    for det in DETS:
        run = 't_B0_base_s0' if det == 'yolo26n' else f't_B0_base_{det}_s0'
        w = os.path.join(a.test if det == 'yolo26n' else a.detectors, run, 'weights', 'last.pt')
        if not os.path.exists(w):
            print('missing', w)
            continue
        model = YOLO(w)
        t = []
        for i, im in enumerate(frames):
            r = model.predict(im, imgsz=640, conf=0.25, device=a.device, verbose=False)[0]
            if i >= a.warmup:
                t.append([r.speed['preprocess'], r.speed['inference'], r.speed['postprocess']])
        t = np.array(t)
        res['detectors'][det] = dict(run=run, preprocess_ms=round(float(t[:, 0].mean()), 2), inference_ms=round(float(t[:, 1].mean()), 2),
                                     postprocess_ms=round(float(t[:, 2].mean()), 2), total_ms=round(float(t.sum(1).mean()), 2),
                                     inference_ms_std=round(float(t[:, 1].std(ddof=1)), 2))
        print(det, res['detectors'][det])
        del model
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
