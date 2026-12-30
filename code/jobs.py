"""Print the training commands of one experiment of the paper, one line per run.

    python code/jobs.py --experiment test [--root data --bank bank --project runs] > jobs.sh
    bash jobs.sh

Experiments (the run folders are <project>/<experiment>/<run name>_s<seed>):
  cv          cross-validation over the training dives (Tables S7, S8 and the CV column of Table S13): each method on the four
              folds, with seeds 0 to 2 or seed 0 as in the paper
  test        the seven methods with ten seeds, seeds 0 to 9 (Tables 2, 3 and S9)
  test_more   the other six augmentations, seeds 0 to 2 (Table 2)
  components  GRAFT with one component removed, plain copy-paste with the photometric step, and GRAFT without the photometric step
              with one component changed or with a relighting to the whole frame, seeds 0 to 4 (Fig. 5(c) and Table S13)
  budget      default augmentation and GRAFT with and without the photometric step with 10, 25 and 50% of the cruise training
              frames, seeds 0 to 4 (Fig. 9)
  detectors   seven other YOLO detectors and RT-DETR-l with the same three augmentations, seeds 0 to 2 (Fig. 9)
  public      DUO, RUOD and UDD with three shares of the DUO training images, seeds 0 to 2 (Table S16); --root and --bank are the
              folders written by build_public.py and pub_cap.py
  scarce      DUO with one class reduced to ten boxes and the J-EDI archive, eight methods, seeds 0 to 4, and the series with 30
              and 100 starfish boxes, seeds 0 to 2 (Fig. 10); --root and --bank are the folders written by build_scarce.py
  scarce_ruod the same setting with RUOD as the target data set, five methods, seeds 0 to 4 (Fig. 10); --bank is the second
              bank written by build_scarce.py (bank_scarce_ruod)

The configurations of the methods are in methods.json.  A run whose folder holds done.json is skipped by the training scripts.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(HERE, 'methods.json')))
CV3 = ['GRAFT_s', 'GRAFT_k', 'GRAFT_s_norelight', 'GRAFT_s_noempty', 'GRAFT', 'GRAFT_s_snow', 'GRAFT_s_temporal', 'GRAFT_s_gear',
       'GRAFT_s_photo', 'GRAFT_s_dense', 'GRAFT_s_full', 'GRAFT_s_wide', 'GRAFT_s_rot', 'GRAFT_s_a025', 'GRAFT_s_a100', 'GRAFT_s_r10',
       'GRAFT_s_r25', 'B3_naive_paste', 'B5_poisson_paste', 'B6_photo', 'B10_context_collage', 'B11_rfs_paste']
CV1 = ['B0_base', 'B1_rfs', 'B2_mixup', 'B7_ocenv', 'B8_ampmix', 'B9_lumiaug']
THREE = ['B0_base', 'GRAFT_s', 'GRAFT_s_photo']                       # default, GRAFT without and with the photometric step
YOLO = ['yolo26s', 'yolo11n', 'yolov8n', 'yolov10n', 'yolo12n', 'yolov9t', 'yolov5nu']


def command(a, script, method, name, seed, train, val, predict, project, model='yolo26n', extra=''):
    c = M[method]
    line = (f'python code/{script} --root {a.root} --train {train} --val {val} --predict {predict} --name {name} --seed {seed} '
            f'--model {model} --epochs 100 --project {a.project}/{project} --aug {c["aug"]}')
    if c['aug'] != 'base':
        args = dict(c['args'])
        if a.experiment in ('public', 'scarce', 'scarce_ruod') and c['aug'] in ('graft', 'graft+photo'):
            args.setdefault('avoid_gear', False)     # the public images have no equipment masks
        args = {'bank': a.bank, **({'graft': args} if '+' in c['aug'] else args)}
        line += " --aug-args '" + json.dumps(args, separators=(',', ':')) + "'"
    if c.get('rfs') and script != 'train_rtdetr.py':
        line += f' --rfs {c["rfs"]}'
    if c.get('hyp') and script != 'train_rtdetr.py':
        line += " --hyp '" + json.dumps(c['hyp'], separators=(',', ':')) + "'"
    return line + extra


def lines(a):
    e, out = a.experiment, []

    def test(method, seeds, project, cruise='cruise_trainval', tag='', model='yolo26n', script='train.py', extra=''):
        t = cruise + (f',temporal_{cruise}' if M[method].get('temporal') else '') + ',oc_train'
        for s in seeds:
            out.append(command(a, script, method, f't_{method}{tag}', s, t, 'oc_val', 'test_cruise,oc_test,cruise_val', project,
                               model, extra))

    if e == 'cv':
        for seeds, methods in ((range(3), CV3), (range(1), CV1)):
            for m in methods:
                for s in seeds:
                    for k in range(4):
                        t = f'fold{k}_train' + (f',temporal_fold{k}_train' if M[m].get('temporal') else '') + ',oc_train'
                        out.append(command(a, 'train.py', m, f'cv_{m}_f{k}', s, t, f'fold{k}_heldout', f'fold{k}_heldout', 'cv'))
    elif e == 'test':
        for m in ('B0_base', 'B3_naive_paste', 'B10_context_collage', 'B11_rfs_paste', 'B6_photo', 'GRAFT_s', 'GRAFT_s_photo'):
            test(m, range(10), 'test')
    elif e == 'test_more':
        for m in ('B1_rfs', 'B2_mixup', 'B5_poisson_paste', 'B7_ocenv', 'B8_ampmix', 'B9_lumiaug'):
            test(m, range(3), 'test_more')
    elif e == 'components':
        for m in ('GRAFT_s_photo_norelight', 'GRAFT_s_photo_k', 'GRAFT_s_photo_noempty', 'B3_naive_paste_photo',
                  'GRAFT_s_norelight', 'GRAFT_s_frame', 'GRAFT_s_reinhard', 'GRAFT_k', 'GRAFT_s_noempty'):
            test(m, range(5), 'components')
    elif e == 'budget':
        for p in ('p10', 'p25', 'p50'):
            for m in THREE:
                test(m, range(5), 'budget', cruise=f'cruise_trainval_{p}', tag=f'_{p}')
    elif e == 'detectors':
        for d in YOLO:
            for m in THREE:
                test(m, range(3), 'detectors', tag=f'_{d}', model=d)
        for m in THREE:
            test(m, range(3), 'detectors', tag='_rtdetr-l', model='rtdetr-l', script='train_rtdetr.py', extra=' --batch 8')
    elif e == 'public':
        for p in ('', '_p10', '_p25'):
            for s in range(3):
                for m in ('B0_base', 'B3_naive_paste', 'GRAFT_s'):
                    out.append(command(a, 'pub_train.py', m, f'p_{m}{p}', s, f'duo_train{p},oc_ruod_train', 'oc_val',
                                       'duo_test,oc_ruod_test,udd_test', 'public'))
    elif e == 'scarce':
        for c in ('sta', 'ech', 'hol'):
            for s in range(5):
                for m in ('B0_base', 'B6_photo', 'B11_rfs_paste', 'B10_context_collage', 'B3_naive_paste', 'GRAFT_s_norelight', 'GRAFT_s', 'GRAFT_s_photo'):
                    out.append(command(a, 'scarce_train.py', m, f'k_{m}_r{c}', s, f'duo_rare_{c},oc_train', 'oc_val', 'duo_test', 'scarce'))
        for n in ('n30', 'n100'):
            for s in range(3):
                for m in ('B0_base', 'GRAFT_s'):
                    out.append(command(a, 'scarce_train.py', m, f'k_{m}_rsta_{n}', s, f'duo_rare_sta_{n},oc_train', 'oc_val', 'duo_test', 'scarce'))
    elif e == 'scarce_ruod':
        for c in ('sta', 'ech', 'hol'):
            for s in range(5):
                for m in ('B0_base', 'B6_photo', 'B3_naive_paste', 'GRAFT_s', 'GRAFT_s_photo'):
                    out.append(command(a, 'scarce_train.py', m, f'k2_{m}_r{c}', s, f'ruod_rare_{c},oc_train', 'oc_val', 'ruod_test', 'scarce_ruod'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment', required=True, choices=['cv', 'test', 'test_more', 'components', 'budget', 'detectors', 'public', 'scarce', 'scarce_ruod'])
    ap.add_argument('--root', default='data', help='data folder (data_pub for the public experiment, data_scarce for the scarce-class setting)')
    ap.add_argument('--bank', default='bank', help='instance bank at the training scale (bank_pub for the public experiment, bank_scarce for the scarce-class setting)')
    ap.add_argument('--project', default='runs')
    a = ap.parse_args()
    print('\n'.join(lines(a)))


if __name__ == '__main__':
    main()
