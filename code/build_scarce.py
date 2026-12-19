"""Data folder and instance banks of the public settings with a scarce class (Table VIII of the paper): DUO or RUOD with one class
reduced to about ten boxes as the target survey and the J-EDI archive of the cruise experiments as the archive, in the classes of
the paper.

    python code/build_scarce.py --pub data_pub --base data --pub-bank bank_pub --base-bank bank --out data_scarce \
        --bank bank_scarce --bank-ruod bank_scarce_ruod

    data_pub, bank_pub    the public data folder and its instance bank (build_public.py, pub_bank.py, shrink_bank.py, pub_cap.py)
    data, bank            the data folder of the cruise experiments with the archive lists oc_train and oc_val, and its bank

DUO classes go to the classes of the paper: starfish to sea star, echinus to sea urchin, holothurian to sea cucumber and scallop to
other fauna.  The training lists come from data/public_lists:
  duo_rare_sta, duo_rare_ech, duo_rare_hol   all DUO training images without the class, plus the first images with the class in the
                                             order of the SHA-1 of the frame name until the class has at least ten boxes
  duo_rare_sta_n30, duo_rare_sta_n100        the same with at least 30 and 100 starfish boxes
  ruod_rare_sta, ruod_rare_ech, ruod_rare_hol   the same rule on the RUOD training images of the public folder (oc_ruod_train)
The test lists are duo_test and ruod_test (oc_ruod_test of the public folder).
Each bank holds the archive instances of the cruise bank and the instances of its target data set from the public bank; a run uses
only the target instances of its own training images.  The training code takes the file-name prefix S_ as the mark of an archive
frame, so the RUOD files (S_ruod_* in the public folder, where RUOD is the archive) are linked here under the prefix R_.
"""
import argparse
import collections
import csv
import json
import os

TAXA = ['fish', 'seastar', 'brittlestar', 'urchin', 'cucumber', 'crinoid', 'coral', 'anemone', 'seapen', 'sponge', 'crustacean', 'worm', 'otherbio', 'unknown']
MAP = {0: 4, 1: 3, 2: 12, 3: 1}          # holothurian, echinus, scallop, starfish
LISTS = [('duo_rare_sta', 'duo_rare_sta'), ('duo_rare_ech', 'duo_rare_ech'), ('duo_rare_hol', 'duo_rare_hol'), ('duo_rare_sta_n30', 'duo_rare_sta_n30'),
         ('duo_rare_sta_n100', 'duo_rare_sta_n100'), ('duo_test', 'duo_test'), ('ruod_rare_sta', 'ruod_rare_sta'), ('ruod_rare_ech', 'ruod_rare_ech'),
         ('ruod_rare_hol', 'ruod_rare_hol'), ('oc_ruod_test', 'ruod_test')]      # (list of the public folder, list written here)


def tname(n):
    return 'R' + n[1:] if n.startswith('S_ruod_') else n  # RUOD as the target: not an archive frame


def link(src, dst):
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(src), dst)


def main():
    ap = argparse.ArgumentParser()
    for k in ('pub', 'base', 'pub-bank', 'base-bank', 'out', 'bank', 'bank-ruod'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    for d in ('images', 'labels', 'labels14', 'lists'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    info = {}
    for src_key, key in LISTS:
        lst = [l.strip() for l in open(os.path.join(a.pub, 'lists', src_key + '.txt')) if l.strip()]
        open(os.path.join(a.out, 'lists', key + '.txt'), 'w').writelines(tname(n) + '\n' for n in lst)
        cnt = collections.Counter()
        for n in lst:
            stem = n[:-4]
            link(os.path.join(a.pub, 'images', n), os.path.join(a.out, 'images', tname(n)))
            for d in ('labels', 'labels14'):
                src = os.path.join(a.pub, 'labels' if n.startswith('S_ruod_') else d, stem + '.txt')   # RUOD: only the four classes
                rows = [l.split() for l in open(src) if l.strip()] if os.path.exists(src) else []
                with open(os.path.join(a.out, d, tname(stem) + '.txt'), 'w') as f:
                    for r in rows:
                        f.write(' '.join([str(MAP[int(r[0])])] + r[1:]) + '\n')
                if d == 'labels':
                    for r in rows:
                        cnt[TAXA[MAP[int(r[0])]]] += 1
        info[key] = dict(images=len(lst), boxes=dict(cnt))
    for lst in ('oc_train', 'oc_val'):                    # archive of the paper: lists, links to images and labels
        an = [os.path.basename(l.strip()) for l in open(os.path.join(a.base, 'lists', lst + '.txt')) if l.strip()]
        open(os.path.join(a.out, 'lists', lst + '.txt'), 'w').writelines(n + '\n' for n in an)
        for n in an:
            link(os.path.join(a.base, 'images', n), os.path.join(a.out, 'images', n))
            for d in ('labels', 'labels14'):
                link(os.path.join(a.base, d, n[:-4] + '.txt'), os.path.join(a.out, d, n[:-4] + '.txt'))
        info[lst] = dict(images=len(an))
    # the score of the paper is the AP50 of the scarce class; the rare group of the cruise evaluation is not used here
    json.dump(dict(main=['seastar', 'urchin', 'cucumber'], rare=['seastar', 'urchin', 'cucumber']), open(os.path.join(a.out, 'eval_classes.json'), 'w'), indent=1)
    json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1)
    for k, v in info.items():
        print(k, v)
    arc = [r for r in csv.DictReader(open(os.path.join(a.base_bank, 'bank.csv'))) if r['source'] == 'oc']
    fields = list(arc[0])
    # in the public bank the DUO instances carry the source 'cruise' and the RUOD instances the source 'oc'
    for bank, src, pre in ((a.bank, 'cruise', 'k'), (a.bank_ruod, 'oc', 'r')):
        os.makedirs(os.path.join(bank, 'crops'), exist_ok=True)
        out = []
        for r in arc:
            link(os.path.join(a.base_bank, 'crops', r['crop_file']), os.path.join(bank, 'crops', r['crop_file']))
            out.append(r)
        for r in csv.DictReader(open(os.path.join(a.pub_bank, 'bank.csv'))):
            if r['source'] != src:
                continue
            f = pre + r['crop_file']
            link(os.path.join(a.pub_bank, 'crops', r['crop_file']), os.path.join(bank, 'crops', f))
            c = MAP[int(r['cls'])]
            r = dict(r, id=pre + r['id'], crop_file=f, cls=str(c), taxon=TAXA[c], source='cruise', image=tname(r['image']))
            out.append({k: r.get(k, '') for k in fields})
        with open(os.path.join(bank, 'bank.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(out)
        n = collections.Counter((r['source'], r['taxon']) for r in out if r['ok'] == '1')
        print(bank, len(out), 'instances:', {f'{s}_{t}': v for (s, t), v in sorted(n.items()) if t in ('seastar', 'urchin', 'cucumber', 'otherbio')})

if __name__ == '__main__':
    main()
