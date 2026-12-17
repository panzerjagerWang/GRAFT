"""Final instance bank of the experiment on public data sets: of the instances that passed the
quality rules, keep those whose image is in the final training lists, and at most 3000 per source and class in the order of the
SHA-1 of the image name (then of the instance id).

    python code/pub_cap.py --bank bank_pub --mix data_pub
"""
import argparse
import csv
import hashlib
import json
import os
import shutil

CLASSES = ['holothurian', 'echinus', 'scallop', 'starfish']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank', required=True)
    ap.add_argument('--mix', required=True)
    ap.add_argument('--cap', type=int, default=3000)
    a = ap.parse_args()
    path = os.path.join(a.bank, 'bank.csv')
    allp = os.path.join(a.bank, 'bank_all.csv')
    if not os.path.exists(allp):
        shutil.copy(path, allp)
    rows = list(csv.DictReader(open(allp)))
    valid = set()
    for lst in ('duo_train', 'oc_ruod_train'):
        valid |= {l.strip()[:-4] for l in open(os.path.join(a.mix, 'lists', lst + '.txt')) if l.strip()}
    rows = [r for r in rows if r['ok'] == '1' and r['image'] in valid]
    rows.sort(key=lambda r: (hashlib.sha1(r['image'].encode()).hexdigest(), r['id']))
    kept, n = [], {}
    for r in rows:
        k = (r['source'], int(r['cls']))
        if n.get(k, 0) < a.cap:
            n[k] = n.get(k, 0) + 1
            kept.append(r)
    kept.sort(key=lambda r: r['id'])
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0]))
        w.writeheader()
        w.writerows(kept)
    info = {f'{s}_{CLASSES[c]}': v for (s, c), v in sorted(n.items())}
    json.dump(dict(passed_quality_and_in_training=len(rows), kept=len(kept), per_source_class=info), open(os.path.join(a.bank, 'cap_info.json'), 'w'),
              indent=1)
    print(len(rows), 'usable instances,', len(kept), 'kept', info)


if __name__ == '__main__':
    main()
