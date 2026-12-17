"""Public data sets in the layout of the data folder, for the experiment on DUO, RUOD and UDD (Table VIII of the paper).

DUO takes the role of the target survey (frame names D_*), RUOD that of the archive from other cameras (names S_*, so that the
transplantation treats its images as archive frames), and UDD is only tested (names U_*).  The classes are the four of DUO:
0 holothurian, 1 echinus, 2 scallop, 3 starfish.  Other RUOD classes are not trained; in labels14 their boxes are ignore regions
(class 13), like the animals of unknown taxon in the cruise frames.  Images are stored at a long side of 640 pixels, and
fullres/images holds links to the original files for SAM 2.1.

    python code/build_public.py --duo <DUO> --ruod <RUOD> --udd <UDD> --out data_pub [--check-duplicates]

    <DUO>/images/{train,test}/*.jpg     <DUO>/annotations/instances_{train,test}.json
    <RUOD>/{train,val}/*.jpg            <RUOD>/annotations/instances_{train,val}.json     (COCO layout, val is the RUOD test split)
    <UDD>/images/test/*.jpg             <UDD>/annotations/instances_test.json

The splits are those of the paper and are read from data/public_lists (--lists):
  duo_train, duo_train_p10, duo_train_p25   DUO training images without duplicates of test images, and the nested subsets that hold
                                            the first 10% and 25% of them in the order of the SHA-1 of the frame name
  oc_ruod_train                             RUOD training images with at least one of the four classes, without such duplicates
  oc_val                                    RUOD training images kept out of the training and of the bank, only for the logged curve
  duo_test, oc_ruod_test, udd_test          DUO test set, RUOD test images with at least one of the four classes, UDD test set
  duo_bank, oc_ruod_bank                    images whose boxes are segmented for the instance bank
The three sets share images.  removed_duplicates.json names the training images that were removed because their 64-bit difference
hash lies within a Hamming distance of 4 of a test image of another set; --check-duplicates recomputes them from the downloads.
The recomputation finds 1196 of the 1197 listed DUO images and all 352 listed RUOD images.  The remaining DUO image has a distance of
5 to a UDD test image on the original files and of 4 on the 640-pixel copies.  It also finds two RUOD images that had been set
aside for oc_val; they are in none of the lists.
"""
import argparse
import csv
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ['holothurian', 'echinus', 'scallop', 'starfish']
ALIAS = {'holothurian': 0, 'echinus': 1, 'scallop': 2, 'starfish': 3, 'seacucumber': 0, 'seaurchin': 1, 'sea cucumber': 0,
         'sea urchin': 1}
IGNORE = 13


def dhash(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    s = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((s[:, 1:] > s[:, :-1]).ravel())


def coco(path):
    d = json.load(open(path))
    cats = {c['id']: c['name'].lower() for c in d['categories']}
    by = {}
    for a in d['annotations']:
        by.setdefault(a['image_id'], []).append((cats[a['category_id']], a['bbox']))
    return [(os.path.basename(im['file_name']), by.get(im['id'], [])) for im in d['images']]


def near(hs_a, hs_b):
    """Indices of a whose hash lies within 4 bits of some hash of b."""
    B = np.array(hs_b)
    return [i for i, h in enumerate(hs_a) if np.unpackbits(B ^ h, axis=1).sum(1).min() <= 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--duo', required=True)
    ap.add_argument('--ruod', required=True)
    ap.add_argument('--udd', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lists', default=os.path.join(HERE, '..', 'data', 'public_lists'))
    ap.add_argument('--check-duplicates', action='store_true')
    a = ap.parse_args()
    for sub in ('images', 'labels', 'labels14', 'lists', 'fullres/images'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    raw = {}      # frame name -> (original file, boxes, split of the source)
    for s in ('train', 'test'):
        for f, b in coco(os.path.join(a.duo, 'annotations', f'instances_{s}.json')):
            raw[f'D_{s}_{os.path.splitext(f)[0]}'] = (os.path.join(a.duo, 'images', s, f), b, f'duo_{s}')
    for s, t in (('train', 'train'), ('val', 'test')):
        for f, b in coco(os.path.join(a.ruod, 'annotations', f'instances_{s}.json')):
            raw[f'S_ruod_{os.path.splitext(f)[0]}'] = (os.path.join(a.ruod, s, f), b, f'oc_ruod_{t}')
    for f, b in coco(os.path.join(a.udd, 'annotations', 'instances_test.json')):
        raw[f'U_test_{os.path.splitext(f)[0]}'] = (os.path.join(a.udd, 'images', 'test', f), b, 'udd_test')
    lists = {}
    for f in sorted(os.listdir(a.lists)):
        if f.endswith('.txt'):
            lists[f[:-4]] = [l.strip()[:-4] for l in open(os.path.join(a.lists, f)) if l.strip()]
            shutil.copy(os.path.join(a.lists, f), os.path.join(a.out, 'lists', f))
    shutil.copy(os.path.join(a.lists, 'eval_classes.json'), os.path.join(a.out, 'eval_classes.json'))
    names = sorted({n for v in lists.values() for n in v})
    missing = [n for n in names if n not in raw or not os.path.exists(raw[n][0])]
    assert not missing, f'{len(missing)} listed frames are not in the downloads, e.g. {missing[:3]}'

    def write(name):
        path, boxes, split = raw[name]
        im = cv2.imread(path)
        H, W = im.shape[:2]
        s = 640 / max(H, W)
        if s < 1:
            im = cv2.resize(im, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(a.out, 'images', name + '.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        link = os.path.join(a.out, 'fullres', 'images', name + '.jpg')
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(path), link)
        l4, l14 = [], []
        for c, (x, y, bw, bh) in boxes:
            x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(W), x + bw), min(float(H), y + bh)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            line = f'{(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}'
            if c in ALIAS:
                l4.append(f'{ALIAS[c]} {line}')
                l14.append(f'{ALIAS[c]} {line}')
            else:
                l14.append(f'{IGNORE} {line}')
        open(os.path.join(a.out, 'labels', name + '.txt'), 'w').write('\n'.join(l4) + ('\n' if l4 else ''))
        open(os.path.join(a.out, 'labels14', name + '.txt'), 'w').write('\n'.join(l14) + ('\n' if l14 else ''))
        return dict(name=name, source='oc' if name.startswith('S_') else 'cruise', split=split, dive='', camera='', n_boxes=len(l4),
                    n_ignore=len(l14) - len(l4), width=im.shape[1], height=im.shape[0], flags='')

    with ThreadPoolExecutor(12) as ex:
        rows = list(ex.map(write, names))
    with open(os.path.join(a.out, 'images.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print({k: len(v) for k, v in lists.items()})

    if a.check_duplicates:
        group = {}
        for n, (path, boxes, split) in raw.items():
            if split in ('duo_train', 'duo_test', 'udd_test') or any(c in ALIAS for c, _ in boxes):
                group.setdefault(split, []).append((n, path))
        with ThreadPoolExecutor(12) as ex:
            hs = {k: list(ex.map(dhash, [p for _, p in v])) for k, v in group.items()}
        listed = json.load(open(os.path.join(a.lists, 'removed_duplicates.json')))['removed']
        for k, tests in (('duo_train', ('oc_ruod_test', 'udd_test')), ('oc_ruod_train', ('duo_test', 'udd_test'))):
            found = {group[k][i][0] + '.jpg' for t in tests for i in near(hs[k], hs[t])}
            print(f'{k}: {len(found)} duplicates of test images found, {len(listed[k])} listed, {len(found & set(listed[k]))} in both')


if __name__ == '__main__':
    main()
