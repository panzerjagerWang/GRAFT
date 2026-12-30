"""Train RT-DETR-l with one training-time augmentation, then predict the evaluation lists.

    python code/train_rtdetr.py --root data --train cruise_trainval,oc_train --val oc_val --aug graft --aug-args '{...}' \
        --seed 0 --name t_GRAFT_s_photo_rtdetr-l --project runs/detectors --predict test_cruise,oc_test,cruise_val --batch 8

The recipe is that of train.py (COCO weights, 640 px, MuSGD with lr0 0.01 and momentum 0.9, 100 epochs, weights of the last
epoch) with a batch size of 8, as in the paper.  Two things differ, because Ultralytics stretches every frame to 640 x 640 for RT-DETR without
keeping its aspect ratio:
  - the augmentation under study acts on the frame at its own aspect ratio, as for the other detectors, and the augmented
    frame is then stretched, so that pasted animals are stretched like the annotated ones;
  - the predictions use the stretched frame, as Ultralytics validation does for RT-DETR, with boxes normalized to the image.
train.py and augment.py are not changed by this script.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train import TAXA, names_of, write_list  # noqa: E402


def install_native(kind, args, seed=0):
    """augment.install for the RT-DETR data set: the frame at its own aspect ratio is augmented and then stretched."""
    if kind == 'base':
        return None
    import cv2
    import torch
    import augment
    from ultralytics.models.rtdetr.val import RTDETRDataset
    aug = augment.build(kind, args)
    orig = RTDETRDataset.get_image_and_label
    state = {'rng': None}

    def get_image_and_label(self, index):
        label = orig(self, index)
        if not self.augment:
            return label
        if state['rng'] is None:  # one generator per dataloader worker, as in augment.install
            info = torch.utils.data.get_worker_info()
            state['rng'] = np.random.default_rng([seed, 0 if info is None else info.id + 1, int(np.random.randint(1 << 30))])
        im = cv2.imread(self.im_files[index])
        h0, w0 = im.shape[:2]
        r = self.imgsz / max(h0, w0)
        if r != 1:  # long side to the training size, as the data set of the other detectors does
            im = cv2.resize(im, (min(math.ceil(w0 * r), self.imgsz), min(math.ceil(h0 * r), self.imgsz)),
                            interpolation=cv2.INTER_LINEAR)
        label['img'] = im
        label = aug(label, state['rng'], self)
        label['img'] = cv2.resize(label['img'], (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        return label

    RTDETRDataset.get_image_and_label = get_image_and_label
    return aug


def predict(model, root, lst, out, device, batch=32):
    """Predictions on the frames stretched to 640 x 640 by the RT-DETR predictor of Ultralytics, boxes normalized to the image."""
    import cv2
    res, chunk = {}, []

    def flush():
        for (n, _), r in zip(chunk, model.predict([x[1] for x in chunk], imgsz=640, conf=0.001, max_det=300, device=device,
                                                  verbose=False)):
            b = r.boxes.xyxyn.cpu().numpy().clip(0, 1)
            res[n] = dict(xyxyn=[[round(float(v), 5) for v in x] for x in b], conf=[round(float(v), 5) for v in r.boxes.conf.tolist()],
                          cls=[int(v) for v in r.boxes.cls.tolist()])
        chunk.clear()

    for n in names_of(root, lst):
        chunk.append((n, cv2.imread(os.path.join(root, 'images', n + '.jpg'))))
        if len(chunk) == batch:
            flush()
    if chunk:
        flush()
    json.dump(res, open(out, 'w'))
    return len(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--train', required=True)
    ap.add_argument('--val', default='oc_val')
    ap.add_argument('--predict', default='')
    ap.add_argument('--aug', default='base')
    ap.add_argument('--aug-args', default='{}')
    ap.add_argument('--model', default='rtdetr-l')
    ap.add_argument('--weights-dir', default='', help='folder with the COCO weights <model>.pt; empty: Ultralytics downloads them')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name', required=True)
    ap.add_argument('--project', required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--device', default='0')
    ap.add_argument('--optimizer', default='MuSGD')
    ap.add_argument('--lr0', type=float, default=0.01)
    ap.add_argument('--amp', type=int, default=1, help='mixed precision, 1 or 0')
    a = ap.parse_args()
    a.root, a.project = os.path.abspath(a.root), os.path.abspath(a.project)

    run = f'{a.name}_s{a.seed}'
    run_dir = os.path.join(a.project, run)
    if os.path.exists(os.path.join(run_dir, 'done.json')):
        print('already done', run_dir)
        return
    os.makedirs(run_dir, exist_ok=True)
    train_txt, n_train = write_list(a.root, run_dir, a.train, 'train', seed=a.seed)
    val_txt, n_val = write_list(a.root, run_dir, a.val, 'val')
    data_yaml = os.path.join(run_dir, 'data.yaml')
    yaml.safe_dump(dict(path=a.root, train=train_txt, val=val_txt, names={i: n for i, n in enumerate(TAXA)}), open(data_yaml, 'w'))

    aug_args = json.loads(a.aug_args)
    if 'bank' in aug_args:
        aug_args['bank'] = os.path.abspath(aug_args['bank'])
    aug_args.setdefault('root', a.root)
    aug_args.setdefault('train_lists', ','.join(x.partition('=')[0] for x in a.train.split(',') if not x.startswith('oc_')))
    aug = install_native(a.aug, aug_args, seed=a.seed)
    if aug is not None and hasattr(aug, 'describe'):
        json.dump(aug.describe(), open(os.path.join(run_dir, 'aug_describe.json'), 'w'), indent=1)
    from ultralytics import YOLO  # noqa: E402
    import ultralytics.models.yolo.detect.train as detect_train  # noqa: E402

    build = detect_train.build_dataloader  # validation loader with the training workers, as in train.py
    detect_train.build_dataloader = lambda dataset, batch, workers, shuffle=True, **kw: build(
        dataset, batch, workers if shuffle else min(workers, a.workers), shuffle=shuffle, **kw)

    init = os.path.join(a.weights_dir, f'{a.model}.pt')
    wdir = os.path.join(run_dir, 'weights')
    csv = os.path.join(run_dir, 'results.csv')
    rows = open(csv).read().strip().splitlines() if os.path.exists(csv) else []
    if os.path.exists(os.path.join(wdir, 'last.pt')) and len(rows) > 1 and int(float(rows[-1].split(',')[0])) == a.epochs:
        train_min = float(rows[-1].split(',')[1]) / 60
        print('training already finished, predicting with', os.path.join(wdir, 'last.pt'))
    else:
        model = YOLO(init)
        assert type(model).__name__ == 'RTDETR', type(model).__name__

        def same_batch(trainer):  # Ultralytics halves the batch after a memory error in the first epoch; stop instead
            if trainer.batch_size != a.batch:
                print(f'batch reduced from {a.batch} to {trainer.batch_size} by a memory error, run stopped', flush=True)
                os._exit(3)

        model.add_callback('on_train_epoch_start', same_batch)
        t0 = time.time()
        model.train(data=data_yaml, epochs=a.epochs, patience=a.epochs, batch=a.batch, imgsz=640, seed=a.seed, deterministic=False,
                    optimizer=a.optimizer, lr0=a.lr0, momentum=0.9, project=a.project, name=run, exist_ok=True, workers=a.workers,
                    device=a.device, plots=False, val=True, save_period=-1, amp=bool(a.amp), cache=False)
        train_min = (time.time() - t0) / 60
    if os.path.exists(os.path.join(wdir, 'best.pt')):
        os.remove(os.path.join(wdir, 'best.pt'))
    last = YOLO(os.path.join(wdir, 'last.pt'))
    preds = {}
    for lst in [x for x in a.predict.split(',') if x]:
        preds[lst] = predict(last, a.root, lst, os.path.join(run_dir, f'pred_{lst}.json'), a.device)
    done = dict(name=a.name, seed=a.seed, aug=a.aug, aug_args=json.loads(a.aug_args), hyp={}, rfs=0.0, model=a.model, init=init,
                train=a.train, val=a.val, n_train=n_train, n_val=n_val, epochs=a.epochs, batch=a.batch, optimizer=a.optimizer,
                lr0=a.lr0, amp=bool(a.amp), train_min=round(train_min, 1), predicted=preds, host=os.uname().nodename,
                predict_geometry='ultralytics-rtdetr-stretch')
    json.dump(done, open(os.path.join(run_dir, 'done.json'), 'w'), indent=1)
    print(json.dumps(done))


if __name__ == '__main__':
    main()
