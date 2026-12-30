"""Print the result tables of the paper and the values behind its result figures from the per-run scores in results/ (no data, no GPU).

    python code/paper_tables.py [--results results]

Table 2     test results of YOLO26n                                             test_boot0.csv, e6_boot0.csv, e7_boot0.csv,
                                                                                test_extra_boot0.csv
Fig. 5(c)   change of the score when one part of GRAFT is removed               test_boot0.csv, e7_boot0.csv, e9_boot0.csv
Table 3     animals in situ, imaging-condition subsets, archive test images     test_extra_boot0.csv, test_boot0.csv
Fig. 8      review effort                                                       review_effort.csv
Fig. 9      annotation effort and other detectors                               e4_boot0.csv, e5_boot0.csv, e9_boot0.csv, test_boot0.csv,
                                                                                e7_boot0.csv, latency.json, detector_size.json
Fig. 10     public data sets with a scarce class, J-EDI as the archive          scarce_boot0.csv, scarce_ruod_boot0.csv
Tables S6 to S9, S13, S14, S16, S18 and S22 of the supplement                   the same files, cv_boot0.csv, e8_boot0.csv,
                                                                                test_boot0_before_label_check.csv, pub_boot0.csv

Every value is a mean over the seeds of the row, with the standard deviation over seeds (n - 1) where the paper gives one.
The scores in the csv files are fractions and are printed in percent.
"""
import argparse
import csv
import json
import os
import re
from statistics import mean, stdev

HERE = os.path.dirname(os.path.abspath(__file__))
NP = 'GRAFT, no photometric step'
LABEL = {'B0_base': 'Default', 'B1_rfs': 'RFS', 'B2_mixup': 'MixUp', 'B3_naive_paste': 'Copy-paste', 'B5_poisson_paste': 'Poisson pasting',
         'B6_photo': 'Photometric', 'B7_ocenv': 'Habitat presets', 'B8_ampmix': 'AmpMix', 'B9_lumiaug': 'LumiAug',
         'B10_context_collage': 'Collage', 'B11_rfs_paste': 'RFS + paste', 'GRAFT_s_photo': 'GRAFT', 'GRAFT_s': NP,
         'GRAFT_s_photo_norelight': '  no relighting', 'GRAFT_s_photo_k': '  uniform taxon sampling',
         'GRAFT_s_photo_noempty': '  no pasting into empty frames', 'B3_naive_paste_photo': 'Copy-paste + photometric',
         'GRAFT_k': '  uniform taxon sampling', 'GRAFT_s_norelight': '  no relighting',
         'GRAFT_s_noempty': '  no pasting into empty frames', 'GRAFT': '  row-conditional placement',
         'GRAFT_s_snow': '  real marine snow', 'GRAFT_s_temporal': '  temporal neighbours', 'GRAFT_s_gear': '  equipment distractors',
         'GRAFT_s_frame': '  percentiles of the whole frame', 'GRAFT_s_reinhard': '  colour transfer in Lab', 'GRAFT_s_dense': '  denser pasting', 'GRAFT_s_full': '  full-strength relighting',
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
    test.update(read(R, 'e8_boot0.csv'))
    test.update(read(R, 'e9_boot0.csv'))
    ten = ['B0_base', 'B6_photo', 'B11_rfs_paste', 'B10_context_collage', 'B3_naive_paste', 'GRAFT_s', 'GRAFT_s_photo']
    g_mean, g_sd, g_folds = cv_stats(cv, 'GRAFT_s')

    CVL = {'GRAFT_s': 'Transplantation of GRAFT', 'GRAFT_s_photo': '  photometric step added (GRAFT)'}

    def cv_rows(keys, f234=False):
        rows = []
        for k in keys:
            m, sd, folds = cv_stats(cv, k)
            r = [CVL.get(k, LABEL[k]), pm((m, sd))]
            if k == 'GRAFT_s':
                r += ['', '']
            else:
                r += [f'{m - g_mean:+.1f}', f'{sum(x > y for x, y in zip(folds, g_folds))} of 4']
            if f234:
                r.append(f'{100 * mean(folds[1:]):.1f}')
            rows.append(r)
        return rows

    later = []

    def table_s(title, head, rows):
        later.append((title, head, rows))

    table_s('Table S7, extract. Cross-validation of the components and extensions of the transplantation (mAP50 on the held-out dives)',
          ['Configuration', 'mAP50', 'Change', 'Folds higher'],
          cv_rows(['GRAFT_s', 'GRAFT_k', 'GRAFT_s_norelight', 'GRAFT_s_noempty', 'GRAFT', 'GRAFT_s_snow', 'GRAFT_s_temporal',
                   'GRAFT_s_gear', 'GRAFT_s_photo', 'GRAFT_s_dense', 'GRAFT_s_full', 'GRAFT_s_wide', 'GRAFT_s_rot', 'B3_naive_paste']))
    table_s('Table S8. Cross-validation of GRAFT without the photometric step and with one parameter changed',
          ['Setting', 'mAP50', 'Change', 'Folds higher', 'Folds 2 to 4'],
          cv_rows(['GRAFT_s', 'GRAFT_s_a025', 'GRAFT_s_a100', 'GRAFT_s_r10', 'GRAFT_s_r25'], f234=True))

    def test_row(k, seeds, full):
        t, e = test[k], extra[k]
        r = [LABEL[k], len([s for s in t if s in seeds])] + ([f'{cv_stats(cv, k)[0]:.1f}' if k in cv else ''] if full else [])
        r += [f'{ms(t, c + "_mAP50", seeds)[0]:.1f}' for c in ('T1', 'T2', 'T3', 'T4', 'T5')]
        r += [pm(ms(t, 'test_mAP50', seeds)), f'{ms(t, "test_mAP50-95", seeds)[0]:.1f}'] + ([f'{ms(e, "mAP75", seeds)[0]:.1f}'] if full else [])
        r += [f'{ms(e, "precision", seeds)[0]:.1f}', f'{ms(e, "recall", seeds)[0]:.1f}', f'{ms(t, "test_rare_AP50", seeds)[0]:.1f}',
              f'{ms(t, "test_fp_per_empty", seeds, 1.0)[0]:.2f}']
        return r

    three = ['B0_base', 'B1_rfs', 'B2_mixup', 'B7_ocenv', 'B8_ampmix', 'B9_lumiaug', 'B5_poisson_paste', 'GRAFT_s_photo']
    three_full = three[:3] + ['B6_photo'] + three[3:-1] + ['GRAFT_s', 'GRAFT_s_photo']
    parts = ['B3_naive_paste_photo', 'GRAFT_s_photo', 'GRAFT_s_photo_norelight', 'GRAFT_s_photo_k', 'GRAFT_s_photo_noempty',
             'GRAFT_s', 'GRAFT_s_norelight', 'GRAFT_s_frame', 'GRAFT_s_reinhard', 'GRAFT_k', 'GRAFT_s_noempty']
    table('Table 2. Test results of YOLO26n (upper block: 10 seeds, lower block: seeds 0 to 2)',
          ['Method', 'Seeds', 'T1', 'T2', 'T3', 'T4', 'T5', 'mAP50', 'mAP50-95', 'Precision', 'Recall', 'Rare AP50', 'FP'],
          [test_row(k, set(range(10)), False) for k in ten] + [test_row(k, {0, 1, 2}, False) for k in three])
    table_s('Table S13. All scores of the test comparison (10 seeds, seeds 0 to 2, seeds 0 to 4)',
            ['Method', 'Seeds', 'CV', 'T1', 'T2', 'T3', 'T4', 'T5', 'mAP50', 'mAP50-95', 'mAP75', 'Precision', 'Recall', 'Rare AP50', 'FP'],
            [test_row(k, set(range(10)), True) for k in ten] + [test_row(k, {0, 1, 2}, True) for k in three_full]
            + [test_row(k, set(range(5)), True) for k in parts])
    full = [100 * test['GRAFT_s_photo'][s]['test_mAP50'] for s in sorted(test['GRAFT_s_photo'])]
    rows = []
    for name, k in (('Photometric step', 'GRAFT_s'), ('Relighting', 'GRAFT_s_photo_norelight'), ('Scarcity sampling', 'GRAFT_s_photo_k'), ('Pasting into empty frames', 'GRAFT_s_photo_noempty')):
        v = [100 * test[k][s]['test_mAP50'] for s in sorted(test[k])]
        rows.append([name, len(v), pm((mean(v), stdev(v))), f'{mean(v) - mean(full):+.1f}'])
    table('Fig. 5(c). mAP50 on all test frames when one part of GRAFT is removed, and the change against the ten seeds of GRAFT',
          ['Part removed', 'Seeds', 'mAP50', 'Change'], rows)
    table_s('Table S9. AP50 of each taxon on all test frames over 10 seeds', ['Method'] + TAXA,
          [[LABEL[k]] + [f'{ms(test[k], "test_AP50_" + t)[0]:.1f}' for t in TAXA] for k in ten])
    table('Table 3. mAP50 on the animals in situ, on the darkest, the lowest-contrast and the most blurred quarter of the test frames, and on the archive test images',
          ['Method', 'In situ', 'Dark', 'Low contrast', 'Blur', 'Archive'],
          [[LABEL[k]] + [f'{ms(extra[k], c + "_mAP50")[0]:.1f}' for c in ('insitu', 'dark', 'lowcontrast', 'blur')]
           + [f'{ms(test[k], "oc_mAP50")[0]:.1f}'] for k in ten])

    before = read(R, 'test_boot0_before_label_check.csv')
    table_s('Table S6. Test results over ten seeds on the original and on the checked labels',
            ['Method', 'mAP50, original', 'mAP50, checked', 'Rare AP50, original', 'Rare AP50, checked'],
            [[LABEL[k], pm(ms(before[k], 'test_mAP50')), pm(ms(test[k], 'test_mAP50')), f'{ms(before[k], "test_rare_AP50")[0]:.1f}',
              f'{ms(test[k], "test_rare_AP50")[0]:.1f}'] for k in ten if len(before.get(k, {})) == 10])

    eff = {}
    for r in csv.DictReader(open(os.path.join(R, 'review_effort.csv'))):
        eff.setdefault(r['method'], {}).setdefault(float(r['boxes_per_frame']), {})[int(r['seed'])] = {k: float(v) for k, v in r.items() if k not in ('method', 'seed')}
    loads = sorted(eff['B0_base'])

    def boxes(k, share):              # boxes per frame at which the mean curve of a method reaches the share
        c = [mean(x['any_taxon'] for x in eff[k][q].values()) for q in loads]
        i = next(i for i, v in enumerate(c) if v >= share)
        return loads[i] if c[i] == share else loads[i - 1] + (share - c[i - 1]) / (c[i] - c[i - 1]) * (loads[i] - loads[i - 1])

    ref = mean(x['any_taxon'] for x in eff['B0_base'][1.0].values())
    order = ['B0_base', 'B11_rfs_paste', 'B10_context_collage', 'B3_naive_paste', 'B2_mixup', 'B6_photo', 'B8_ampmix', 'B9_lumiaug', 'B5_poisson_paste',
             'GRAFT_s', 'GRAFT_s_photo']
    table('Fig. 8 and Table S14. Share of the 640 animals in situ found at a mean of one candidate box per frame, and the boxes per frame needed for a fixed share',
          ['Method', 'Seeds', 'Any taxon', 'Right taxon', 'Rare taxa', 'T1', 'T2', 'T3', 'T4', 'T5', f'Boxes for {100 * ref:.1f}%', 'Boxes for half'],
          [[LABEL[k], len(eff[k][1.0]), pm(ms(eff[k][1.0], 'any_taxon')), pm(ms(eff[k][1.0], 'right_taxon')), pm(ms(eff[k][1.0], 'rare_taxa'))]
           + [f'{ms(eff[k][1.0], c)[0]:.1f}' for c in ('T1', 'T2', 'T3', 'T4', 'T5')] + [f'{boxes(k, ref):.2f}', f'{boxes(k, 0.5):.2f}'] for k in order])

    e4, e5 = read(R, 'e4_boot0.csv'), read(R, 'e5_boot0.csv')
    e4.update(test)
    e5.update(test)
    three = ['B0_base', 'GRAFT_s', 'GRAFT_s_photo']
    head = [f'{q}, {LABEL[k]}' for q in ('mAP50', 'Rare AP50') for k in three]
    rows, s = [], set(range(5))
    for name, suf in (('10% (177)', '_p10'), ('25% (446)', '_p25'), ('50% (892)', '_p50'), ('100% (1785)', '')):
        rows.append([name] + [pm(ms(e4[k + suf], c, s)) for c in ('test_mAP50', 'test_rare_AP50') for k in three])
    table('Fig. 9(a). Annotation effort: test results of YOLO26n over five seeds', ['Cruise training frames'] + head, rows)
    lat = json.load(open(os.path.join(R, 'latency.json')))['detectors']
    size = json.load(open(os.path.join(R, 'detector_size.json')))
    rows, s = [], {0, 1, 2}
    for name, d in DETECTORS:
        v = [e5[k + ('' if d == 'yolo26n' else '_' + d)] for k in three]
        rows.append([name, f'{size[d]["params_M"]:.1f}', f'{size[d]["gflops"]:.1f}', f'{lat[d]["total_ms"]:.1f}'] + [pm(ms(x, 'test_mAP50', s)) for x in v]
                    + [f'{ms(x, "test_rare_AP50", s)[0]:.1f}' for x in v] + [f'{ms(v[2], "test_mAP50", s)[0] - ms(v[0], "test_mAP50", s)[0]:+.1f}'])
    table('Fig. 9(b). Other detectors: test results over seeds 0 to 2',
          ['Detector', 'Params (M)', 'FLOPs (G)', 'Time (ms)'] + head + ['Gain of GRAFT'], rows)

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
    table_s('Table S16. YOLO26n on three public test sets over three seeds (DUO as the target survey, RUOD as the archive)',
          ['Method', 'DUO AP50', 'DUO AP', 'RUOD AP50', 'RUOD AP', 'UDD AP50', 'UDD AP'], rows)

    # Fig. 10: AP50 of the class left with about ten boxes, five seeds; and the descriptive runs on the starfish of DUO
    classes = ('starfish', 'echinus', 'holothurian')
    SC = {}
    for f, target in (('scarce_boot0.csv', 'DUO'), ('scarce_ruod_boot0.csv', 'RUOD')):
        if not os.path.exists(os.path.join(R, f)):
            continue
        SC[target] = {}
        for r in csv.DictReader(open(os.path.join(R, f))):
            SC[target].setdefault((r['method'], r['scarce_class'], int(r['boxes'])), {})[int(r['seed'])] = {'AP50_scarce': float(r['AP50_scarce'])}
    sc_duo = SC.get('DUO', {})
    viii = [('Default', 'B0_base'), ('Photometric', 'B6_photo'), ('Copy-paste', 'B3_naive_paste'), (NP, 'GRAFT_s'), ('GRAFT', 'GRAFT_s_photo')]
    rows = []
    for target, sc in SC.items():
        for n, (name, k) in enumerate(viii):
            assert all(len(sc[(k, c, 10)]) == 5 for c in classes), (target, k)
            rows.append([target if n == 0 else '', name] + [pm(ms(sc[(k, c, 10)], 'AP50_scarce')) for c in classes])
    if rows:
        table('Fig. 10(b, c). AP50 of the scarce class of each column on the test set of the target data set, with J-EDI as the archive (YOLO26n, five seeds)',
              ['Target', 'Method', 'Starfish', 'Echinus', 'Holothurian'], rows)
    more = [('Default, 30 starfish boxes', 'B0_base', 30), (NP + ', 30 starfish boxes', 'GRAFT_s', 30), ('Default, 100 starfish boxes', 'B0_base', 100),
            (NP + ', 100 starfish boxes', 'GRAFT_s', 100), (NP + ', 20 archive cut-outs of sea stars', 'GRAFT_s_a20', 10),
            (NP + ', 50 archive cut-outs of sea stars', 'GRAFT_s_a50', 10), ('RFS + paste', 'B11_rfs_paste', 10), ('Collage', 'B10_context_collage', 10),
            (NP + ', no relighting', 'GRAFT_s_norelight', 10), ('YOLO11n, Default', 'B0_base_yolo11n', 10), ('YOLO11n, ' + NP, 'GRAFT_s_yolo11n', 10),
            ('YOLOv8n, Default', 'B0_base_yolov8n', 10), ('YOLOv8n, ' + NP, 'GRAFT_s_yolov8n', 10)]
    rows = [[name, str(len(sc_duo[(k, 'starfish', n)])), pm(ms(sc_duo[(k, 'starfish', n)], 'AP50_scarce'))] for name, k, n in more if (k, 'starfish', n) in sc_duo]
    if rows:
        table_s('Fig. 10(d), Tables S18 and S22. Further runs on the starfish of DUO with J-EDI as the archive (AP50, ten starfish boxes unless stated)',
              ['Run', 'Seeds', 'AP50'], rows)
    key = lambda t: int(re.search(r'S(\d+)', t[0]).group(1))  # noqa: E731
    return out + sorted(later, key=key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, '..', 'results'))
    a = ap.parse_args()
    for t in tables(a.results):
        show(*t)


if __name__ == '__main__':
    main()
