"""Print the result tables of the paper from the per-run scores in results/ (no data, no GPU).

    python code/paper_tables.py [--results results]

Table II    cross-validation of the components and extensions of GRAFT          cv_boot0.csv
Table III   cross-validation of GRAFT with one parameter changed                cv_boot0.csv
Table IV    test results of YOLO26n                                             test_boot0.csv, e6_boot0.csv, e7_boot0.csv,
                                                                                test_extra_boot0.csv, cv_boot0.csv
Table V     AP50 of each taxon                                                  test_boot0.csv
Table VI    in-situ labels, imaging-condition subsets, archive test set         test_extra_boot0.csv, test_boot0.csv
Table VII   label budget and other detectors                                    e4_boot0.csv, e5_boot0.csv, test_boot0.csv,
                                                                                latency.json, detector_size.json
Table VIII  public data sets with a scarce class, J-EDI as the archive           scarce_boot0.csv, scarce_ruod_boot0.csv
Section V-F further runs on the starfish of DUO (more boxes, fewer cut-outs,     scarce_boot0.csv
            other pasting methods, other detectors)
Section VI  public data sets with RUOD as the archive (influence of the          pub_boot0.csv
            archive; full table in the supplement)

Every value is a mean over the seeds of the row, with the standard deviation over seeds (n - 1) where the paper gives one.
The scores in the csv files are fractions and are printed in percent.
"""
import argparse
import csv
import json
import os
from statistics import mean, stdev

HERE = os.path.dirname(os.path.abspath(__file__))
LABEL = {'B0_base': 'Default', 'B1_rfs': 'RFS', 'B2_mixup': 'MixUp', 'B3_naive_paste': 'Copy-paste', 'B5_poisson_paste': 'Poisson pasting',
         'B6_photo': 'Generic photometric', 'B7_ocenv': 'Habitat presets', 'B8_ampmix': 'AmpMix', 'B9_lumiaug': 'LumiAug',
         'B10_context_collage': 'Collage', 'B11_rfs_paste': 'RFS + paste', 'GRAFT_s': 'GRAFT',
         'GRAFT_k': '  uniform taxon sampling', 'GRAFT_s_norelight': '  no relighting',
         'GRAFT_s_noempty': '  no pasting into empty frames', 'GRAFT': '  row-conditional placement',
         'GRAFT_s_snow': '  real marine snow', 'GRAFT_s_temporal': '  temporal neighbours', 'GRAFT_s_gear': '  equipment distractors',
         'GRAFT_s_photo': '  with generic photometric', 'GRAFT_s_dense': '  denser pasting', 'GRAFT_s_full': '  full-strength relighting',
         'GRAFT_s_wide': '  wider size range', 'GRAFT_s_rot': '  in-plane rotation', 'GRAFT_s_a025': '  alpha = 0.25',
         'GRAFT_s_a100': '  alpha = 1.0', 'GRAFT_s_r10': '  ring width 10%', 'GRAFT_s_r25': '  ring width 25%'}
TAXA = ['fish', 'seastar', 'brittlestar', 'crinoid', 'coral', 'seapen', 'sponge', 'urchin', 'cucumber', 'anemone', 'crustacean', 'worm']
DETECTORS = [('YOLO26n', 'yolo26n'), ('YOLO26s', 'yolo26s'), ('YOLO11n', 'yolo11n'), ('YOLOv8n', 'yolov8n'), ('YOLOv10n', 'yolov10n'),
             ('YOLO12n', 'yolo12n'), ('YOLOv9t', 'yolov9t'), ('YOLOv5nu', 'yolov5nu'), ('RT-DETR-l', 'rtdetr-l')]


def read(folder, name):
    """method -> seed -> row of floats."""
    out = {}
    for r in csv.DictReader(open(os.path.join(folder, name))):
        out.setdefault(r['method'], {})[int(r['seed'])] = {k: float(v) for k, v in r.items() if k not in ('method', 'seed') and v != ''}
    return out


def ms(rows, col, seeds=None, scale=100.0):
    v = [scale * rows[s][col] for s in sorted(rows) if seeds is None or s in seeds]
    return mean(v), (stdev(v) if len(v) > 1 else 0.0), len(v)


def pm(x, nd=1):
    return f'{x[0]:.{nd}f} ± {x[1]:.{nd}f}'


def show(title, head, rows):
    print('\n' + title)
    width = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    for r in [head] + rows:
        print('  '.join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, width))))


def cv_stats(cv, k):
    """Mean and standard deviation over seeds of the four-fold mean, and the mean of each fold over seeds."""
    per_seed = [mean(cv[k][s][f'fold{i}_mAP50'] for i in range(4)) for s in sorted(cv[k])]
    folds = [mean(cv[k][s][f'fold{i}_mAP50'] for s in cv[k]) for i in range(4)]
    return 100 * mean(per_seed), 100 * (stdev(per_seed) if len(per_seed) > 1 else 0.0), folds


def tables(R):
    """The tables as a list of (title, header, rows)."""
    out = []

    def table(title, head, rows):
        out.append((title, head, rows))

    cv, test, extra = read(R, 'cv_boot0.csv'), read(R, 'test_boot0.csv'), read(R, 'test_extra_boot0.csv')
    test.update(read(R, 'e6_boot0.csv'))
    test.update(read(R, 'e7_boot0.csv'))
    g_mean, g_sd, g_folds = cv_stats(cv, 'GRAFT_s')

    def cv_rows(keys, f234=False):
        rows = []
        for k in keys:
            m, sd, folds = cv_stats(cv, k)
            r = [LABEL[k], pm((m, sd))]
            if k == 'GRAFT_s':
                r += ['', '']
            else:
                r += [f'{m - g_mean:+.1f}', f'{sum(x > y for x, y in zip(folds, g_folds))} of 4']
            if f234:
                r.append(f'{100 * mean(folds[1:]):.1f}')
            rows.append(r)
        return rows

    table('Table II. Cross-validation of the components and extensions of GRAFT (mAP50 on the held-out dives)',
          ['Configuration', 'mAP50', 'Change', 'Folds higher'],
          cv_rows(['GRAFT_s', 'GRAFT_k', 'GRAFT_s_norelight', 'GRAFT_s_noempty', 'GRAFT', 'GRAFT_s_snow', 'GRAFT_s_temporal',
                   'GRAFT_s_gear', 'GRAFT_s_photo', 'GRAFT_s_dense', 'GRAFT_s_full', 'GRAFT_s_wide', 'GRAFT_s_rot', 'B3_naive_paste']))
    table('Table III. Cross-validation of GRAFT with one parameter changed',
          ['Setting', 'mAP50', 'Change', 'Folds higher', 'Folds 2 to 4'],
          cv_rows(['GRAFT_s', 'GRAFT_s_a025', 'GRAFT_s_a100', 'GRAFT_s_r10', 'GRAFT_s_r25'], f234=True))

    def test_row(k, seeds):
        t, e = test[k], extra[k]
        r = [LABEL[k], len([s for s in t if s in seeds]), f'{cv_stats(cv, k)[0]:.1f}']
        r += [f'{ms(t, c + "_mAP50", seeds)[0]:.1f}' for c in ('T1', 'T2', 'T3', 'T4', 'T5')]
        r += [pm(ms(t, 'test_mAP50', seeds)), f'{ms(t, "test_mAP50-95", seeds)[0]:.1f}', f'{ms(e, "mAP75", seeds)[0]:.1f}',
              f'{ms(e, "precision", seeds)[0]:.1f}', f'{ms(e, "recall", seeds)[0]:.1f}', f'{ms(t, "test_rare_AP50", seeds)[0]:.1f}',
              f'{ms(t, "test_fp_per_empty", seeds, 1.0)[0]:.2f}']
        return r

    head = ['Method', 'Seeds', 'CV', 'T1', 'T2', 'T3', 'T4', 'T5', 'mAP50', 'mAP50-95', 'mAP75', 'Precision', 'Recall', 'Rare AP50', 'FP']
    blocks = [(range(10), ['B0_base', 'B3_naive_paste', 'B10_context_collage', 'B11_rfs_paste', 'GRAFT_s']),
              (range(3), ['B0_base', 'B1_rfs', 'B2_mixup', 'B6_photo', 'B7_ocenv', 'B8_ampmix', 'B9_lumiaug', 'B5_poisson_paste', 'GRAFT_s',
                          'GRAFT_s_photo']),
              (range(5), ['GRAFT_s', 'GRAFT_s_norelight', 'GRAFT_k', 'GRAFT_s_noempty'])]
    table('Table IV. Test results of YOLO26n (three blocks: 10 seeds, seeds 0 to 2, seeds 0 to 4)', head,
          [test_row(k, set(seeds)) for seeds, keys in blocks for k in keys])
    five = ['B0_base', 'B11_rfs_paste', 'B10_context_collage', 'B3_naive_paste', 'GRAFT_s']
    table('Table V. AP50 of each taxon on the pooled test frames over 10 seeds', ['Method'] + TAXA,
          [[LABEL[k]] + [f'{ms(test[k], "test_AP50_" + t)[0]:.1f}' for t in TAXA] for k in five])
    table('Table VI. Test mAP50 on the in-situ labels, the imaging-condition subsets, and the archive test set',
          ['Method', 'In situ', 'Dark', 'Low contrast', 'Blur', 'Archive'],
          [[LABEL[k]] + [f'{ms(extra[k], c + "_mAP50")[0]:.1f}' for c in ('insitu', 'dark', 'lowcontrast', 'blur')]
           + [f'{ms(test[k], "oc_mAP50")[0]:.1f}'] for k in five])

    e4, e5 = read(R, 'e4_boot0.csv'), read(R, 'e5_boot0.csv')
    rows = []
    for name, suf in (('10% (177)', '_p10'), ('25% (446)', '_p25'), ('50% (892)', '_p50'), ('100% (1785)', '')):
        b, g = (e4['B0_base' + suf], e4['GRAFT_s' + suf]) if suf else (test['B0_base'], test['GRAFT_s'])
        s = set(range(5))
        rows.append([name, pm(ms(b, 'test_mAP50', s)), pm(ms(g, 'test_mAP50', s)), pm(ms(b, 'test_rare_AP50', s)),
                     pm(ms(g, 'test_rare_AP50', s))])
    table('Table VII, upper part. Label budget: pooled test results of YOLO26n over five seeds',
          ['Cruise training frames', 'mAP50, Default', 'mAP50, GRAFT', 'Rare AP50, Default', 'Rare AP50, GRAFT'], rows)
    lat = json.load(open(os.path.join(R, 'latency.json')))['detectors']
    size = json.load(open(os.path.join(R, 'detector_size.json')))
    rows = []
    for name, d in DETECTORS:
        b, g = (test['B0_base'], test['GRAFT_s']) if d == 'yolo26n' else (e5['B0_base_' + d], e5['GRAFT_s_' + d])
        s = {0, 1, 2}
        rows.append([name, f'{size[d]["params_M"]:.1f}', f'{size[d]["gflops"]:.1f}', f'{lat[d]["total_ms"]:.1f}',
                     pm(ms(b, 'test_mAP50', s)), pm(ms(g, 'test_mAP50', s)), f'{ms(b, "test_rare_AP50", s)[0]:.1f}',
                     f'{ms(g, "test_rare_AP50", s)[0]:.1f}', f'{ms(g, "test_mAP50", s)[0] - ms(b, "test_mAP50", s)[0]:+.1f}'])
    table('Table VII, lower part. Other detectors: pooled test results over seeds 0 to 2',
          ['Detector', 'Params (M)', 'FLOPs (G)', 'Time (ms)', 'mAP50, Default', 'mAP50, GRAFT', 'Rare AP50, Default',
           'Rare AP50, GRAFT', 'Gain'], rows)

    pub = {}
    for r in csv.DictReader(open(os.path.join(R, 'pub_boot0.csv'))):
        pub.setdefault((r['method'], r['list']), {})[int(r['seed'])] = {'mAP50': float(r['mAP50']), 'mAP': float(r['mAP'])}
    rows = []
    for suf, name in (('_p10', '10% of the DUO training images (547)'), ('_p25', '25% (1368)'), ('', 'All DUO training images (5474)')):
        rows.append([name] + [''] * 6)
        for k in ('B0_base', 'B3_naive_paste', 'GRAFT_s'):
            r = ['  ' + LABEL[k]]
            for lst in ('duo_test', 'oc_ruod_test', 'udd_test'):
                r += [pm(ms(pub[(k + suf, lst)], 'mAP50')), f'{ms(pub[(k + suf, lst)], "mAP")[0]:.1f}']
            rows.append(r)
    table('Section VI-C. YOLO26n on three public test sets over three seeds (DUO as the target survey, RUOD as the archive)',
          ['Method', 'DUO AP50', 'DUO AP', 'RUOD AP50', 'RUOD AP', 'UDD AP50', 'UDD AP'], rows)

    # Table VIII: AP50 of the class left with about ten boxes, five seeds; and the descriptive runs on the starfish of DUO
    classes = ('starfish', 'echinus', 'holothurian')
    SC = {}
    for f, target in (('scarce_boot0.csv', 'DUO'), ('scarce_ruod_boot0.csv', 'RUOD')):
        if not os.path.exists(os.path.join(R, f)):
            continue
        SC[target] = {}
        for r in csv.DictReader(open(os.path.join(R, f))):
            SC[target].setdefault((r['method'], r['scarce_class'], int(r['boxes'])), {})[int(r['seed'])] = {'AP50_scarce': float(r['AP50_scarce'])}
    sc_duo = SC.get('DUO', {})
    # the generic photometric augmentation alone and after GRAFT are rows of the table when both have five seeds everywhere
    photo = len(SC) == 2 and all(len(sc.get((k, c, 10), {})) == 5 for sc in SC.values() for k in ('B6_photo', 'GRAFT_s_photo') for c in classes)
    viii = [('Default', 'B0_base')] + ([('Generic photometric', 'B6_photo')] if photo else []) + [('Copy-paste', 'B3_naive_paste'), ('GRAFT', 'GRAFT_s')] + \
        ([('GRAFT + photometric', 'GRAFT_s_photo')] if photo else [])
    rows = []
    for target, sc in SC.items():
        for n, (name, k) in enumerate(viii):
            assert all(len(sc[(k, c, 10)]) == 5 for c in classes), (target, k)
            rows.append([target if n == 0 else '', name] + [pm(ms(sc[(k, c, 10)], 'AP50_scarce')) for c in classes])
    if rows:
        table('Table VIII. AP50 of the scarce class of each column on the test set of the target data set, with J-EDI as the archive (YOLO26n, five seeds)',
              ['Target', 'Method', 'Starfish', 'Echinus', 'Holothurian'], rows)
    more = [('Default, 30 starfish boxes', 'B0_base', 30), ('GRAFT, 30 starfish boxes', 'GRAFT_s', 30), ('Default, 100 starfish boxes', 'B0_base', 100),
            ('GRAFT, 100 starfish boxes', 'GRAFT_s', 100), ('GRAFT with 20 archive cut-outs of sea stars', 'GRAFT_s_a20', 10),
            ('GRAFT with 50 archive cut-outs of sea stars', 'GRAFT_s_a50', 10), ('RFS + paste', 'B11_rfs_paste', 10), ('Collage', 'B10_context_collage', 10),
            ('GRAFT without relighting', 'GRAFT_s_norelight', 10)] + ([] if photo else [('GRAFT + generic photometric', 'GRAFT_s_photo', 10)]) + [
            ('YOLO11n, Default', 'B0_base_yolo11n', 10), ('YOLO11n, GRAFT', 'GRAFT_s_yolo11n', 10), ('YOLOv8n, Default', 'B0_base_yolov8n', 10),
            ('YOLOv8n, GRAFT', 'GRAFT_s_yolov8n', 10)]
    rows = [[name, str(len(sc_duo[(k, 'starfish', n)])), pm(ms(sc_duo[(k, 'starfish', n)], 'AP50_scarce'))] for name, k, n in more if (k, 'starfish', n) in sc_duo]
    if rows:
        table('Section V-F, further runs. AP50 of starfish on the DUO test set with J-EDI as the archive (ten starfish boxes unless stated)',
              ['Run', 'Seeds', 'AP50'], rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, '..', 'results'))
    a = ap.parse_args()
    for t in tables(a.results):
        show(*t)


if __name__ == '__main__':
    main()
