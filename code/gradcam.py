"""Grad-CAM heat maps of YOLO26n trained with the default augmentation and with GRAFT (Fig. 12, results/cam_energy.json).

    python code/gradcam.py energy --root data --runs runs/test --out results/my_cam_energy.json [--seeds 0-9]
    python code/gradcam.py frames --root data --runs runs/test --frames frames.json --out cam.npz
    python code/gradcam.py check  --root data --runs runs/test       (forward pass and NMS against the stored predictions)

energy gives the share of the heat inside the annotated animals over all test frames with annotated animals.  frames stores the
heat maps of the frames named in a json file {"<tag>": {"frame": "<frame name>"}, ...}.

Input geometry as in train.py predict(): the 640 x 360 frame padded (no scaling) to the shape of Ultralytics validation, NMS at
IoU 0.7 as in model.predict().  Target: the sum of the class scores of the detections with confidence 0.25 or more (else the best
detection).  Grad-CAM on the three feature maps that enter the detection head; each scale ReLU(sum_c mean(grad_c) * A_c), resized
bilinearly to the padded input, cropped to the frame; the scales are averaged and scaled to [0, 1].
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train import letterbox_val  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.nms import non_max_suppression  # noqa: E402

METHODS = {'default': 't_B0_base_s{}', 'graft': 't_GRAFT_s_s{}'}
THR = 0.25


class CAM:
    def __init__(self, weights, device):
        self.model = YOLO(weights).model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.device = device
        self.feats = None
        self.model.model[-1].register_forward_pre_hook(self._grab)

    def _grab(self, module, args):
        self.feats = args[0]
        for f in self.feats:
            f.retain_grad()

    def __call__(self, im_bgr):
        h, w = im_bgr.shape[:2]
        pim, dx, dy = letterbox_val(im_bgr)
        x = torch.from_numpy(np.ascontiguousarray(pim[:, :, ::-1].transpose(2, 0, 1))).float().div(255).unsqueeze(0).to(self.device)
        self.model.zero_grad(set_to_none=True)
        out = self.model(x)
        y = out[0] if isinstance(out, (tuple, list)) else out          # (1, 4 + nc, anchors), class scores after sigmoid
        det, idx = non_max_suppression(y.detach(), conf_thres=0.001, iou_thres=0.7, max_det=300, return_idxs=True)
        det, idx = det[0], idx[0]
        keep = det[:, 4] >= THR
        if len(det) == 0:                       # nothing above 0.001: the best class score anywhere
            target = y[0, 4:].max()
        else:
            if keep.sum() == 0:
                keep = torch.zeros_like(keep)
                keep[0] = True                  # detections come sorted by confidence
            cls = det[keep, 5].long()
            target = y[0, 4 + cls, idx[keep]].sum()
        target.backward()
        maps = []
        for f in self.feats:
            wgt = f.grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((wgt * f).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=pim.shape[:2], mode='bilinear', align_corners=False)[0, 0, dy:dy + h, dx:dx + w]
            maps.append(cam.detach())
        cam = torch.stack(maps).mean(0)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-12)
        b = det[:, :4].detach().cpu().numpy().copy()
        b[:, [0, 2]] = ((b[:, [0, 2]] - dx) / w).clip(0, 1)
        b[:, [1, 3]] = ((b[:, [1, 3]] - dy) / h).clip(0, 1)
        dets = dict(xyxyn=b.tolist(), conf=det[:, 4].tolist(), cls=det[:, 5].long().tolist())
        return cam.cpu().numpy().astype(np.float32), dets


def gt_boxes(root, stem, named_only=True):
    out = []
    for l in open(os.path.join(root, 'labels14', stem + '.txt')):
        if l.strip():
            c, cx, cy, bw, bh = l.split()
            c = int(c)
            if named_only and c > 11:
                continue
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            out.append((c, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return out


def energy_inside(cam, boxes):
    h, w = cam.shape
    m = np.zeros_like(cam, dtype=bool)
    for _, x0, y0, x1, y1 in boxes:
        m[int(round(y0 * h)):int(round(y1 * h)), int(round(x0 * w)):int(round(x1 * w))] = True
    return float(cam[m].sum() / (cam.sum() + 1e-12))


def stems_of(root, lst):
    return [os.path.basename(l.strip())[:-4] for l in open(os.path.join(root, 'lists', lst + '.txt')) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['frames', 'energy', 'check'])
    ap.add_argument('--root', required=True)
    ap.add_argument('--runs', required=True, help='folder with the runs t_B0_base_s<seed> and t_GRAFT_s_s<seed>')
    ap.add_argument('--frames')
    ap.add_argument('--out')
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    RUNS = a.runs
    if a.mode == 'check':
        stems = stems_of(a.root, 'test_T1')[:40]
        for meth, run in METHODS.items():
            d = os.path.join(RUNS, run.format(0))
            stored = json.load(open(os.path.join(d, 'pred_test_cruise.json')))
            cam = CAM(os.path.join(d, 'weights', 'last.pt'), a.device)
            worst = 0.0
            for s in stems:
                _, dets = cam(cv2.imread(os.path.join(a.root, 'images', s + '.jpg')))
                mine = sorted((round(c, 3), k) for c, k in zip(dets['conf'], dets['cls']) if c >= THR)
                ref = sorted((round(c, 3), k) for c, k in zip(stored[s]['conf'], stored[s]['cls']) if c >= THR)
                if len(mine) != len(ref):
                    print('count differs', meth, s, mine, ref)
                    continue
                for (c1, k1), (c2, k2) in zip(mine, ref):
                    worst = max(worst, abs(c1 - c2) + (k1 != k2))
            print(meth, 'frames', len(stems), 'largest confidence difference', round(worst, 4))
        return
    if a.mode == 'frames':
        frames = json.load(open(a.frames))
        arrays, meta = {}, {}
        for meth, run in METHODS.items():
            cam = CAM(os.path.join(RUNS, run.format(0), 'weights', 'last.pt'), a.device)
            for t, v in frames.items():
                c, dets = cam(cv2.imread(os.path.join(a.root, 'images', v['frame'] + '.jpg')))
                arrays[f'{meth}_{t}'] = c
                meta[f'{meth}_{t}'] = dict(frame=v['frame'], n_target=int(sum(1 for x in dets['conf'] if x >= THR)),
                                           energy=energy_inside(c, gt_boxes(a.root, v['frame'])))
        np.savez_compressed(a.out, **arrays)
        json.dump(meta, open(a.out.replace('.npz', '.json'), 'w'), indent=1)
        print(json.dumps(meta, indent=1))
        return
    lo, hi = map(int, a.seeds.split('-'))
    tests = {t: [s for s in stems_of(a.root, f'test_{t}') if gt_boxes(a.root, s)] for t in ['T1', 'T2', 'T3', 'T4', 'T5']}
    res = {m: {} for m in METHODS}
    for seed in range(lo, hi + 1):
        for meth, run in METHODS.items():
            cam = CAM(os.path.join(RUNS, run.format(seed), 'weights', 'last.pt'), a.device)
            per = {}
            for t, stems in tests.items():
                per[t] = [energy_inside(cam(cv2.imread(os.path.join(a.root, 'images', s + '.jpg')))[0], gt_boxes(a.root, s)) for s in stems]
            res[meth][seed] = {t: float(np.mean(v)) for t, v in per.items()}
            res[meth][seed]['pooled'] = float(np.mean([x for v in per.values() for x in v]))
            print(seed, meth, {k: round(v, 3) for k, v in res[meth][seed].items()}, flush=True)
            del cam
            torch.cuda.empty_cache()
    summ = {}
    for key in ['T1', 'T2', 'T3', 'T4', 'T5', 'pooled']:
        d = np.array([res['default'][s][key] for s in range(lo, hi + 1)])
        g = np.array([res['graft'][s][key] for s in range(lo, hi + 1)])
        diff = g - d
        summ[key] = dict(default=[float(d.mean()), float(d.std(ddof=1))], graft=[float(g.mean()), float(g.std(ddof=1))],
                         diff=[float(diff.mean()), float(diff.std(ddof=1))], graft_higher=int((diff > 0).sum()),
                         frames=len(tests[key]) if key in tests else sum(len(v) for v in tests.values()))
    json.dump(dict(seeds=[lo, hi], per_seed=res, summary=summ), open(a.out, 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
