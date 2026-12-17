"""Check of the assumption behind the relighting of GRAFT on the instance bank (Fig. 5, results/range_check.json).  No model is
involved.

Assumption: an animal spans an intensity range similar to that of the seafloor around it in a frame of
the same camera and lamp.  For every instance of the bank that passed the quality rules, the range q95 - q5 of each channel is
taken inside the mask (crop pixels with alpha > 0) and in the background ring around it in its own source frame (bank.csv, written
by build_bank.py).  Reported for the cruise instances (the assumption concerns them) and for the archive instances (which GRAFT
relights): the ratio of the two ranges and the difference of the 5th percentiles, per channel and over the three channels.

    python code/range_check.py --bank bank --out results/my_range_check.json
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank', required=True, help='instance bank at the training scale')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    BANK = args.bank
    rows = [r for r in csv.DictReader(open(os.path.join(BANK, 'bank.csv'))) if r['ok'] == '1' and r['taxon'] != 'otherbio']
    rec = []
    for r in rows:
        im = cv2.imread(os.path.join(BANK, 'crops', r['crop_file']), cv2.IMREAD_UNCHANGED)
        if im is None or im.shape[2] < 4:
            continue
        m = im[:, :, 3] > 127
        if m.sum() < 30:
            continue
        px = im[:, :, :3][m].astype(np.float32)
        a = np.percentile(px, [5, 95], axis=0)                       # 2 x 3, channels b g r
        ring = np.array([[float(r[f'{c}_q05']) for c in 'bgr'], [float(r[f'{c}_q95']) for c in 'bgr']])
        rec.append(dict(source='cruise' if r['source'] != 'oc' else 'archive', taxon=r['taxon'],
                        a5=a[0].tolist(), a95=a[1].tolist(), r5=ring[0].tolist(), r95=ring[1].tolist()))
    out = {}
    for src in ('cruise', 'archive'):
        s = [x for x in rec if x['source'] == src]
        ar = np.array([np.array(x['a95']) - np.array(x['a5']) for x in s])
        rr = np.array([np.array(x['r95']) - np.array(x['r5']) for x in s])
        ratio = np.maximum(ar, 4.0) / np.maximum(rr, 4.0)             # ranges below four grey levels are raised to four, as in GRAFT
        off = np.array([np.array(x['a5']) - np.array(x['r5']) for x in s])
        lr = np.log2(ratio)
        q = lambda v: [float(t) for t in np.percentile(v, [25, 50, 75])]
        out[src] = dict(n=len(s), ratio_quartiles=q(ratio.mean(1)), ratio_quartiles_bgr=[q(ratio[:, c]) for c in range(3)],
                        within_factor_1p5=float((np.abs(lr.mean(1)) <= np.log2(1.5)).mean()),
                        within_factor_2=float((np.abs(lr.mean(1)) <= 1.0).mean()),
                        offset_q5_quartiles=q(off.mean(1)), animal_range_quartiles=q(ar.mean(1)), ring_range_quartiles=q(rr.mean(1)),
                        animal_range=ar.mean(1).round(2).tolist(), ring_range=rr.mean(1).round(2).tolist(),
                        animal_q5=np.array([x['a5'] for x in s]).mean(1).round(2).tolist(),
                        ring_q5=np.array([x['r5'] for x in s]).mean(1).round(2).tolist())
        print(src, {k: v for k, v in out[src].items() if not isinstance(v, list) or len(v) <= 3})
    json.dump(out, open(args.out, 'w'))


if __name__ == '__main__':
    main()
