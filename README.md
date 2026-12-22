# GRAFT: Detection of Deep-Sea Benthic Megafauna Across Dives and Vehicles by Radiometry-Aware Transplantation of Archive Animals

Code, data lists, results and model weights for the paper

> **GRAFT: Detection of Deep-Sea Benthic Megafauna Across Dives and Vehicles by Radiometry-Aware Transplantation of Archive Animals**
> Jiaqing Wang†, Ruixuan Hu†, Jie Qin†, Hexiong Zhou\*, Zheng Zeng\*
> State Key Laboratory of Submarine Geoscience; Key Laboratory of Polar Ecosystem and Climate Change, Ministry of Education; Shanghai Key Laboratory of Polar Life and Environment Sciences; and School of Oceanography, Shanghai Jiao Tong University, Shanghai, China
> †Equal contribution &nbsp; \*Corresponding authors

**Project page:** https://panzerjagerwang.github.io/GRAFT/ &nbsp;·&nbsp; **Supplementary material:** [`docs/supplementary.pdf`](docs/supplementary.pdf) &nbsp;·&nbsp; **Weights:** [`weights/`](weights)

## Abstract

Benthic megafauna are common on the deep seafloor. Detecting them is key to sampling with remotely operated and autonomous underwater vehicles, supports biodiversity surveys, and can help operators quickly identify animals of interest. Detectors trained on some dives can lose much of their accuracy under the domain shifts of new dives, sites, cameras, cruises, and vehicles, and the rare taxa provide few annotated animals. We introduce Generalized Radiometry-Aware Fauna Transplantation, which pastes real animals from image archives into cruise training frames, favours the rare taxa, and maps each animal to the intensity range of the seafloor around it. The detector keeps the size and speed of YOLO26n. We also open-source a data set of 3689 annotated frames from three cruises, whose five test sets each add one of these shifts. Over ten seeds, the pooled mean average precision at an intersection over union of 0.5 rose from 14.5% with the default augmentation to 20.0%, versus 16.7% for plain copy-paste. With a quarter of the cruise training frames, the method reached 17.8%, above the default augmentation with all frames. It also raised six of seven other YOLO detectors by 4.0 to 7.3 points and the transformer detector RT-DETR-l by 2.6 points. The gain was largest on new dives of the same cruise. Gains also appeared on the public DUO and RUOD data sets with one class reduced to about ten boxes. On DUO its average precision rose from 6.3% to 29.6% for starfish and from 11.4% to 27.6% for echinus.

![Fig. 1](docs/img/fig01_concept.jpg)

*Fig. 1. Detection of deep-sea benthic megafauna across dives and vehicles. (a) Training sources: a cruise training frame and an archive close-up of an anemone with the number of boxes of the five rare taxa in each source. (b) Problems. P1: the five test sets, each adding a new dive, site, camera, cruise, or vehicle to the training dives, with the mean average precision at an intersection over union of 0.5 (mAP50) of the default augmentation on each. P2: boxes of the rare taxa in the cruise training dives and in the archive training set on a logarithmic scale. P3: an archive crustacean in its source frame and pasted into a cruise frame with the lighting of that source frame. (c) Output of GRAFT. Top: the anemone of (a) relit and pasted into a cruise training frame. Middle: on a held-out dive, YOLO26n trained with GRAFT detects an anemone with a confidence of 0.82, which training with the default augmentation misses at a confidence threshold of 0.25. Bottom: pooled test mAP50 over 10 seeds.*

## What can be reproduced

The repository is laid out so that each result of the paper can be checked at one of three levels.

| Level | What it reproduces | What it needs |
|---|---|---|
| 1. Tables from the per-run scores | Tables II to VIII from the scores of every run in `results/` | Python only, a few seconds |
| 2. Public data sets | The public test with RUOD as the archive from the downloads of DUO, RUOD and UDD: data preparation, instance bank, 27 training runs, scoring | one GPU with 12 GB |
| 3. Cruise experiments | All other tables and figures: instance bank, training, scoring, statistics and analyses | the cruise frames and the archive set |

Level 1 needs no data and no GPU. It prints every result table of the paper from the per-run scores, which are stored for each method and seed.

```bash
git clone https://github.com/panzerjagerWang/GRAFT && cd GRAFT
python code/paper_tables.py
```

Level 2 uses only public data. The splits of the paper are in `data/public_lists`, and `code/build_public.py` builds the data folder from the three downloads. The commands are in the section on usage. The tests with a scarce class of Table VIII add the archive set and its instance bank to these downloads, so their training belongs to level 3. Their per-run scores are in `results/scarce_boot0.csv` and `results/scarce_ruod_boot0.csv`.

Level 3 needs the cruise frames. They and their annotations will be released on the project page. Until then they are available from the corresponding authors on reasonable request. The split lists, the method configurations, the commands of every run, and the per-run scores are already here.

## Method

GRAFT acts on one cruise training frame at a time before mosaic and leaves the detector and its inference unchanged.

### Instance bank

Every annotated animal of the archive training set and of the cruise training dives is segmented with SAM 2.1, prompted with its box on the full-resolution frame. An instance enters the bank when the bounding box of its mask overlaps the annotated box with an intersection over union of at least 0.6, its largest connected part holds at least 70% of the mask, the mask covers at least 8% of the box, and the box does not touch the frame border and is at least 8 pixels on each side at the training scale. The bank holds 5797 instances, of which 4975 come from the archive and 822 from the cruise frames. With all eight training dives, GRAFT samples from the 5588 instances of the 12 named taxa.

### Scarcity sampling

For each pasted animal GRAFT samples a taxon *k* with the probability of Eq. (3), where *n<sub>k</sub>* is the number of boxes of taxon *k* in the cruise training frames and α = 0.5, and then one bank instance of that taxon uniformly. The rarest cruise taxon receives 9.4 times as many pastes as the most common one.

$$p_k = \frac{(n_k+1)^{-\alpha}}{\sum_{j} (n_j+1)^{-\alpha}} \tag{3}$$

### Placement and composition

A cruise training frame receives pastes with probability 0.6, including the 1164 of the 1785 cruise training frames that contain no annotated animal. The number of animals is one plus a Poisson sample with mean one, capped at five. Each animal is placed at a uniform position with its annotated box height times a factor sampled uniformly from 0.5 to 1.5. A position is rejected when the box leaves the frame or overlaps an existing box by more than 30% of either box, and up to 30 positions are tried. The cut-out is composed with its mask, feathered by a Gaussian of 0.8 pixels. With these settings GRAFT pastes 1.18 animals per training frame against 1.01 for plain copy-paste with a paste probability of 0.5.

### Radiometric matching

Under vehicle lamps a patch the size of an animal is an affine image of its reflectance, so a cut-out carries the gain and the offset of its source frame. Each channel of the cut-out is normalized with the 5th and 95th percentiles of the animal pixels and scaled to the 5th and 95th percentiles of the target pixels in a ring around the pasted mask, Eq. (7). The strength λ is sampled uniformly from 0.5 to 1, the ring is as wide as 15% of the shorter side of the patch, and an instance range below four grey levels is raised to four. The mapping uses only the observed intensities around the paste location, so it needs neither a depth map nor calibrated lamps.

$$\hat{I}_c = \lambda \left( q^{t}_{c,5} + \left(q^{t}_{c,95}-q^{t}_{c,5}\right) \frac{I_c - q^{i}_{c,5}}{q^{i}_{c,95}-q^{i}_{c,5}} \right) + (1-\lambda) I_c \tag{7}$$

The mapping assumes that an animal spans a reflectance range similar to that of the seafloor around it. On the 751 cruise animals of the named taxa in the bank, where an animal and the seafloor around it share one camera and lamp, the median ratio of the animal range to the ring range was 1.10, with quartiles of 0.86 and 1.63. The two ranges were within a factor of two for 79% of the animals. The archive animals spanned a median range of 106 grey levels in their source frames against 70 for the cruise animals.

![Fig. 4](docs/img/fig04_method.jpg)

*Fig. 4. GRAFT on one cruise training frame. (a) The archive frame of the anemone of (d) with its annotated box and six cut-outs of the instance bank, the first three of which are pasted in (c). (b) Probability *p<sub>k</sub>* of each taxon by Eq. (3) with the number *n<sub>k</sub>* of its boxes in the cruise training frames. The thumbnails are those of Fig. 2(b). (c) The three drawn cut-outs and the anemone of (d) at the size factors 0.5, 1, and 1.5. Below them is the augmented frame with the pasted boxes, the bottom centre of a rejected try, and the square enlarged in (d). (d) The 5th and 95th percentiles of each channel inside the animal and in the ring, which Eq. (7) maps onto each other. Below them is the anemone of (a) in the dotted square of (c), pasted without relighting with its ring in cyan and after the relighting of Eq. (7). (e) The augmented frame enters the default mosaic augmentation with the next three frames of the training list and the training of YOLO26n. The red dashed frame marks the radiometric matching.*

<p align="center"><img src="docs/img/fig05_range.png" width="560" alt="Fig. 5"></p>

*Fig. 5. Check of the range assumption of the relighting on the instance bank. (a) Intensity range of each cruise animal against that of the seafloor ring around it in the same frame, with the line of equal ranges and the band within a factor of two. (b) Intensity range of the animals of the archive and of the cruise frames, with the medians as dashed lines. A range is the difference of the 95th and 5th percentiles in grey levels, averaged over the three channels.*

<p align="center"><img src="docs/img/fig06_relighting.jpg" width="560" alt="Fig. 6"></p>

*Fig. 6. Archive animals of five taxa pasted at the same position of cruise training frames. Columns: the animal in its archive frame, plain paste, a per-channel affine map of the background percentiles, a transfer of the colour cast, and the local-range mapping of GRAFT by Eq. (7). All mappings use the mean training strength λ = 0.75. Each crop is the frame region around the paste, enlarged three times. The red dashed frame marks the mapping of GRAFT, as in Fig. 4.*

## Results

All scores are in percent on the cruise test frames T1 to T5 (1904 frames) unless stated otherwise. mAP50 and mAP50-95 average the seven main taxa with at least 20 test boxes. The rare group pools the five other named taxa into one precision-recall curve. FP denotes the false positives per empty test frame. Each value is a mean over the seeds of its row.

### Comparison on the test sets

*Table IV. Test results of YOLO26n. CV is the cross-validation mAP50 on the training dives. Precision and recall refer to the named taxa at a confidence threshold of 0.25. The rows with 3 and 5 seeds use seeds 0 to 2 and 0 to 4.*

| Method | Seeds | CV | T1 | T2 | T3 | T4 | T5 | mAP50 | mAP50-95 | mAP75 | Precision | Recall | Rare AP50 | FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Default | 10 | 15.7 | 22.6 | 9.7 | 22.6 | 6.1 | 13.0 | 14.5 ± 1.9 | 7.2 | 6.5 | 42.2 | 29.4 | 9.7 | 0.14 |
| Copy-paste | 10 | 17.6 | 25.9 | 10.6 | 25.4 | 6.0 | 12.7 | 16.7 ± 2.1 | 8.4 | 7.9 | 36.2 | 33.6 | 4.7 | 0.25 |
| Collage | 10 | 17.4 | 26.5 | 10.2 | 23.7 | 4.8 | 10.9 | 16.3 ± 2.1 | 8.3 | 7.7 | 39.6 | 31.5 | 13.2 | 0.20 |
| RFS + paste | 10 | 18.0 | 25.6 | 10.6 | 23.6 | 4.4 | 12.1 | 16.4 ± 1.2 | 8.4 | 7.8 | 35.4 | 32.8 | 4.2 | 0.26 |
| **GRAFT** | 10 | 23.5 | 30.5 | 11.5 | 25.3 | 5.6 | 16.1 | 20.0 ± 2.0 | 10.2 | 9.7 | 34.7 | 35.0 | 7.2 | 0.28 |
| Default | 3 | 15.7 | 22.5 | 9.0 | 21.6 | 8.7 | 13.5 | 14.9 ± 2.5 | 7.5 | 6.9 | 42.6 | 29.5 | 8.4 | 0.13 |
| RFS | 3 | 14.4 | 22.9 | 9.0 | 21.4 | 7.6 | 10.6 | 14.1 ± 2.7 | 6.9 | 6.3 | 41.0 | 28.2 | 7.8 | 0.15 |
| MixUp | 3 | 15.9 | 25.2 | 11.6 | 24.6 | 11.3 | 15.9 | 16.7 ± 2.3 | 8.4 | 7.6 | 40.3 | 32.0 | 7.4 | 0.18 |
| Generic photometric | 3 | 15.9 | 21.8 | 9.9 | 23.5 | 19.7 | 16.0 | 16.2 ± 0.2 | 8.1 | 7.1 | 47.4 | 29.9 | 14.5 | 0.10 |
| Habitat presets | 3 | 15.5 | 23.8 | 10.0 | 17.2 | 5.7 | 11.8 | 14.0 ± 0.9 | 7.0 | 6.3 | 41.1 | 29.1 | 11.3 | 0.15 |
| AmpMix | 3 | 16.9 | 24.9 | 10.4 | 21.7 | 19.4 | 16.2 | 17.7 ± 2.2 | 9.0 | 8.2 | 42.1 | 31.2 | 13.7 | 0.16 |
| LumiAug | 3 | 16.3 | 21.4 | 9.6 | 23.4 | 15.5 | 15.0 | 15.5 ± 1.5 | 7.7 | 7.2 | 45.3 | 29.3 | 16.1 | 0.10 |
| Poisson pasting | 3 | 16.7 | 27.8 | 10.3 | 24.7 | 4.9 | 15.5 | 17.0 ± 1.2 | 8.6 | 7.9 | 36.0 | 33.8 | 10.1 | 0.24 |
| **GRAFT** | 3 | 23.5 | 31.5 | 11.1 | 27.8 | 4.2 | 16.5 | 21.0 ± 0.7 | 10.8 | 10.7 | 35.2 | 35.1 | 6.0 | 0.26 |
| &nbsp;&nbsp;with generic photometric | 3 | 20.6 | 33.5 | 10.4 | 25.6 | 18.1 | 18.3 | 22.4 ± 1.1 | 12.0 | 11.5 | 38.3 | 35.4 | 6.5 | 0.20 |
| **GRAFT** | 5 | 23.5 | 30.6 | 11.4 | 25.5 | 5.8 | 15.2 | 20.1 ± 2.2 | 10.3 | 9.9 | 35.0 | 35.2 | 7.5 | 0.27 |
| &nbsp;&nbsp;no relighting | 5 | 18.5 | 27.9 | 10.1 | 24.7 | 4.6 | 12.1 | 17.1 ± 1.6 | 8.7 | 7.9 | 33.9 | 32.3 | 2.5 | 0.27 |
| &nbsp;&nbsp;uniform taxon sampling | 5 | 19.8 | 28.6 | 11.0 | 25.6 | 6.3 | 17.8 | 18.9 ± 1.1 | 10.1 | 9.7 | 35.9 | 35.5 | 6.8 | 0.27 |
| &nbsp;&nbsp;no pasting into empty frames | 5 | 19.5 | 30.8 | 9.7 | 24.7 | 6.9 | 13.9 | 19.2 ± 1.7 | 9.9 | 9.5 | 38.9 | 32.1 | 6.0 | 0.17 |

With GRAFT, the pooled test mAP50 of YOLO26n rose from 14.5 with the default augmentation to 20.0. Plain copy-paste had the highest mean score of the existing augmentations with 16.7, 3.2 points below GRAFT. Because plain copy-paste was also the best existing augmentation, two planned comparisons remained, and both were significant at the 0.05 level after Holm correction. Over 1000 bootstrap resamples of the test images, shared by all runs, the gain over the default augmentation was 5.4 points with a 95% interval of 3.3 to 7.4, and the gain over plain copy-paste was 3.2 points with an interval of 1.6 to 4.9. At a confidence threshold of 0.25, the recall of the named taxa rose from 29.4% to 35.0% and the precision fell from 42.2% to 34.7%. On the rare group the context collage scored highest with 13.2 points, against 9.7 for the default augmentation and 7.2 for GRAFT. The most false positives on empty test frames also came with GRAFT, 0.28 per frame against 0.14 for the default augmentation.

Per test set, the highest mAP50 on T1, T2, and T5 came with GRAFT. The margin over the best other method was 4.0 points on the new dives of T1 and 3.1 points on the new vehicle of T5. None of the five methods exceeded 6.1 points on Cruise B of T4.

The middle block of Table IV lists the other seven augmentations on seeds 0 to 2. Their pooled test mAP50 lay between 14.0 and 17.7 points. On Cruise B of T4 the generic photometric augmentation, AmpMix, and LumiAug scored 19.7, 19.4, and 15.5 points. Applying the generic photometric augmentation after the pasting of GRAFT scored 22.4 points on the pooled test frames and 18.1 points on Cruise B. In Table VIII the same combination added 7.9 and 6.4 points on the scarce starfish of DUO and RUOD. For a survey whose overall colour differs from the training frames, this step can follow GRAFT.

![Fig. 7](docs/img/fig07_results.png)

*Fig. 7. Test results of YOLO26n with 10 seeds per method. (a) Pooled test mAP50 with one dot per seed and the mean as a bar. (b) Rare-group AP50 with one dot per seed. (c) mAP50 on each test set with the 95% bootstrap interval of the mean over seeds. (d) False positives per empty test frame against the pooled test mAP50, as means over seeds. RFS denotes repeat-factor sampling.*

*Table V. AP50 of each taxon on the pooled test frames over 10 seeds. The first seven taxa are the main taxa and the last five the rare taxa, which hold 5 to 13 test boxes each.*

| Method | fish | seastar | brittlestar | crinoid | coral | seapen | sponge | urchin | cucumber | anemone | crustacean | worm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Default | 0.4 | 8.5 | 12.0 | 5.4 | 44.1 | 8.7 | 22.6 | 4.3 | 0.0 | 37.9 | 14.3 | 2.6 |
| RFS + paste | 0.3 | 20.2 | 10.5 | 5.5 | 46.9 | 6.8 | 24.4 | 3.7 | 0.7 | 27.1 | 6.3 | 2.1 |
| Collage | 0.2 | 23.3 | 9.1 | 6.6 | 46.5 | 8.6 | 19.9 | 5.5 | 0.0 | 48.6 | 14.7 | 4.0 |
| Copy-paste | 0.3 | 20.6 | 11.1 | 5.7 | 47.2 | 7.1 | 25.2 | 5.5 | 0.0 | 25.5 | 5.2 | 3.3 |
| **GRAFT** | 0.6 | 32.6 | 12.3 | 10.2 | 48.5 | 8.0 | 27.6 | 6.8 | 0.0 | 38.3 | 9.8 | 0.5 |

*Table VI. Test mAP50 on the in-situ labels, the imaging-condition subsets, and the archive test set*

| Method | In situ | Dark | Low contrast | Blur | Archive |
|---|---|---|---|---|---|
| Default | 14.8 | 18.6 | 16.8 | 15.5 | 73.0 |
| RFS + paste | 15.2 | 17.2 | 19.1 | 18.7 | 72.2 |
| Collage | 15.5 | 18.8 | 17.7 | 13.6 | 71.8 |
| Copy-paste | 15.4 | 18.4 | 17.9 | 18.6 | 73.2 |
| **GRAFT** | 18.3 | 19.4 | 25.9 | 20.8 | 72.5 |

GRAFT had the highest mAP50 on all four subsets of the cruise test frames. The largest margin was on the quarter with the lowest contrast, with 25.9 against 19.1 points. With the specimens on the vehicle ignored, the scores were 18.3 for GRAFT and at most 15.5 for the other methods. On the archive test set all five methods scored between 71.8 and 73.2 points.

### Components and parameters

*Table II. Cross-validation of the components and extensions of GRAFT (mAP50 on the held-out dives)*

| Configuration | mAP50 | Change | Folds higher |
|---|---|---|---|
| **GRAFT** | 23.5 ± 2.5 |  |  |
| &nbsp;&nbsp;uniform taxon sampling | 19.8 ± 2.2 | -3.8 | 1 of 4 |
| &nbsp;&nbsp;no relighting | 18.5 ± 0.4 | -5.0 | 1 of 4 |
| &nbsp;&nbsp;no pasting into empty frames | 19.5 ± 0.1 | -4.0 | 0 of 4 |
| &nbsp;&nbsp;row-conditional placement | 20.8 ± 1.4 | -2.8 | 1 of 4 |
| &nbsp;&nbsp;real marine snow | 21.1 ± 2.1 | -2.4 | 1 of 4 |
| &nbsp;&nbsp;temporal neighbours | 14.9 ± 1.7 | -8.7 | 0 of 4 |
| &nbsp;&nbsp;equipment distractors | 22.7 ± 1.5 | -0.8 | 2 of 4 |
| &nbsp;&nbsp;with generic photometric | 20.6 ± 0.7 | -2.9 | 2 of 4 |
| &nbsp;&nbsp;denser pasting | 20.4 ± 0.9 | -3.2 | 0 of 4 |
| &nbsp;&nbsp;full-strength relighting | 19.7 ± 0.6 | -3.9 | 1 of 4 |
| &nbsp;&nbsp;wider size range | 21.2 ± 1.6 | -2.3 | 1 of 4 |
| &nbsp;&nbsp;in-plane rotation | 21.6 ± 0.8 | -2.0 | 1 of 4 |
| Copy-paste | 17.6 ± 0.8 | -5.9 | 1 of 4 |

In the cross-validation over the training dives, the full method scored 23.5 points against 17.6 for plain copy-paste. Without relighting the score fell by 5.0 points, without pasting into empty frames by 4.0 points, and with uniform taxon sampling by 3.8 points. All eight extensions and changes scored below the full method. On the test sets with seeds 0 to 4 (lower block of Table IV), removing the relighting lowered the pooled mAP50 from 20.1 to 17.1. Uniform taxon sampling lost 1.2 points and no pasting into empty frames lost 0.9 points, both within the standard deviation of the full method over seeds.

*Table III. Cross-validation of GRAFT with one parameter changed*

| Setting | mAP50 | Change | Folds higher | Folds 2 to 4 |
|---|---|---|---|---|
| **GRAFT** | 23.5 ± 2.5 |  |  | 19.9 |
| &nbsp;&nbsp;alpha = 0.25 | 20.6 ± 0.8 | -2.9 | 3 of 4 | 20.2 |
| &nbsp;&nbsp;alpha = 1.0 | 21.4 ± 1.1 | -2.1 | 2 of 4 | 19.8 |
| &nbsp;&nbsp;ring width 10% | 21.1 ± 1.6 | -2.4 | 1 of 4 | 20.1 |
| &nbsp;&nbsp;ring width 25% | 22.2 ± 2.2 | -1.3 | 1 of 4 | 20.1 |

After GRAFT had been fixed, the sampling exponent α and the ring width were changed one at a time with three seeds. All four settings scored 1.3 to 2.9 points below GRAFT. Most of this loss came from the first fold, and on the other three folds the four settings were within 0.4 points of GRAFT. The score of GRAFT comes from the runs that selected it, so this comparison favours the default values.

### Detections, precision-recall curves, confusion matrices, and heat maps

Fig. 8 shows the annotation and the detections of the five methods on one frame of each test set, chosen from the labels alone. On these frames the five methods detected nearly the same animals. Over the test frames without collected specimens, the default augmentation and GRAFT led to the same number of detected annotated animals on 340 of the 420 frames with animals, averaged over the ten seeds. On 55 frames GRAFT detected more of them and on 25 fewer.

![Fig. 8](docs/img/fig08_detections.jpg)

*Fig. 8. Annotation and detections of YOLO26n trained with the five methods on one frame of each test set, seed 0. Each frame has the smallest file-name hash among the frames of its test set with at least two annotated animals of the named taxa and no collected specimen. Boxes show the detections at a confidence threshold of 0.25. A detection is correct when it overlaps an annotated animal of its taxon with an intersection over union of at least 0.5. Below each frame are its annotated animals or its correct and false detections.*

![Fig. 9](docs/img/fig09_differences.jpg)

*Fig. 9. Test frames on which YOLO26n trained with the default augmentation and with GRAFT detected different numbers of annotated animals, seed 0. The three frames with the largest difference in each direction are shown, at most one per test set and without collected specimens. The headers give the number of such frames per seed, averaged over ten seeds. Boxes show the detections at a confidence threshold of 0.25 with taxon and confidence, and correct detections are defined as in Fig. 8.*

The precision-recall curve of GRAFT lay highest on 94% of the recall range. On the rare group the context collage had the highest precision on 71% of the recall range. With GRAFT 31.6% of the annotated animals were detected with their taxon, against 26.7% with the default augmentation.

<p align="center"><img src="docs/img/fig10_pr.png" width="560" alt="Fig. 10"></p>

*Fig. 10. Precision-recall curves of YOLO26n on the pooled test frames at an intersection over union of 0.5, averaged over ten seeds. (a) Mean over the main taxa, whose area is the pooled test mAP50. (b) Rare group, whose area is its AP50.*

<p align="center"><img src="docs/img/fig11_confusion.png" width="560" alt="Fig. 11"></p>

*Fig. 11. Confusion matrices of YOLO26n trained with (a) the default augmentation and (b) GRAFT on the pooled test frames, summed over ten seeds. Detections at a confidence threshold of 0.25 are matched to annotated animals of any taxon at an intersection over union of at least 0.5. Each row of an annotated taxon sums to 100%, and its last column holds the missed animals. The background row holds the detections that match no animal and sums to 100% over the detected taxa. The colour gives the share.*

![Fig. 12](docs/img/fig12_heatmaps.jpg)

*Fig. 12. Grad-CAM heat maps of YOLO26n trained with the default augmentation and with GRAFT on two frames of each test set, seed 0. Only test frames with at least two annotated animals of the named taxa and no collected specimen qualify. Of these, each test set contributes the two with the smallest hashes of their file names. The heat maps are overlaid with an opacity proportional to the heat and are scaled to the same range in each frame. White boxes are the annotated animals, and the tag gives the share of the heat inside them.*

### Label budget and other detectors

*Table VII, upper part. Label budget: pooled test results of YOLO26n over five seeds*

| Cruise training frames | mAP50, Default | mAP50, GRAFT | Rare AP50, Default | Rare AP50, GRAFT |
|---|---|---|---|---|
| 10% (177) | 8.2 ± 1.0 | 12.6 ± 1.8 | 3.9 ± 1.3 | 4.8 ± 1.8 |
| 25% (446) | 11.4 ± 2.0 | 17.8 ± 1.4 | 6.5 ± 2.5 | 6.1 ± 1.5 |
| 50% (892) | 13.7 ± 1.5 | 18.5 ± 1.6 | 8.2 ± 3.0 | 8.2 ± 3.2 |
| 100% (1785) | 14.4 ± 1.9 | 20.1 ± 2.2 | 10.0 ± 2.3 | 7.5 ± 2.5 |

The pooled test mAP50 rose with GRAFT at each label budget. With 25% of the cruise training frames it was 17.8 points, above the 14.4 points of the default augmentation with all cruise training frames over the same five seeds.

*Table VII, lower part. Other detectors: pooled test results over seeds 0 to 2. Time is the time for one 640-pixel frame on an RTX 5070 with preprocessing and post-processing. RT-DETR-l was trained with a batch size of 8 on frames stretched to 640 by 640 pixels.*

| Detector | Params (M) | FLOPs (G) | Time (ms) | mAP50, Default | mAP50, GRAFT | Rare AP50, Default | Rare AP50, GRAFT | Gain |
|---|---|---|---|---|---|---|---|---|
| YOLO26n | 2.5 | 5.9 | 2.3 | 14.9 ± 2.5 | 21.0 ± 0.7 | 8.4 | 6.0 | +6.0 |
| YOLO26s | 10.0 | 22.8 | 2.4 | 13.9 ± 0.2 | 19.3 ± 1.2 | 5.3 | 7.4 | +5.3 |
| YOLO11n | 2.6 | 6.5 | 2.0 | 15.0 ± 1.2 | 19.5 ± 1.5 | 6.5 | 4.8 | +4.5 |
| YOLOv8n | 3.0 | 8.2 | 1.6 | 14.9 ± 1.6 | 18.9 ± 0.5 | 6.7 | 4.5 | +4.0 |
| YOLOv10n | 2.7 | 8.5 | 1.9 | 14.0 ± 0.4 | 20.0 ± 0.5 | 6.0 | 3.9 | +6.0 |
| YOLO12n | 2.6 | 7.5 | 2.9 | 14.8 ± 1.7 | 22.0 ± 0.6 | 3.9 | 5.6 | +7.3 |
| YOLOv9t | 2.0 | 7.9 | 3.6 | 15.8 ± 1.2 | 20.8 ± 2.0 | 4.3 | 2.4 | +5.1 |
| YOLOv5nu | 2.5 | 7.2 | 1.8 | 16.0 ± 2.2 | 16.2 ± 1.4 | 7.0 | 4.8 | +0.3 |
| RT-DETR-l | 32.8 | 109.9 | 13.5 | 22.7 ± 1.7 | 25.3 ± 1.9 | 15.9 | 16.1 | +2.6 |

With GRAFT, six of the seven other YOLO detectors gained between 4.0 points with YOLOv8n and 7.3 points with YOLO12n. RT-DETR-l scored 25.3 points against 22.7 with the default augmentation, above every YOLO detector with either augmentation.

### Public data sets

*Table VIII. AP50 of the scarce class of each column on the test set of the target data set, with J-EDI as the archive (YOLO26n, five seeds)*

| Target | Method | Starfish | Echinus | Holothurian |
|---|---|---|---|---|
| DUO | Default | 6.3 ± 1.0 | 11.4 ± 1.9 | 1.6 ± 0.3 |
|  | Generic photometric | 7.7 ± 1.9 | 11.3 ± 1.2 | 1.2 ± 0.5 |
|  | Copy-paste | 10.1 ± 1.5 | 20.7 ± 2.4 | 2.5 ± 1.0 |
|  | GRAFT | 29.6 ± 1.0 | 27.6 ± 1.8 | 2.1 ± 0.2 |
|  | GRAFT + photometric | 37.5 ± 1.0 | 30.5 ± 0.5 | 3.0 ± 0.5 |
| RUOD | Default | 8.2 ± 2.3 | 18.2 ± 1.8 | 13.2 ± 1.0 |
|  | Generic photometric | 9.4 ± 2.9 | 20.9 ± 3.8 | 14.7 ± 1.0 |
|  | Copy-paste | 12.5 ± 2.5 | 26.7 ± 3.0 | 13.3 ± 0.8 |
|  | GRAFT | 35.1 ± 1.5 | 25.9 ± 2.6 | 20.6 ± 0.5 |
|  | GRAFT + photometric | 41.5 ± 2.0 | 29.0 ± 1.7 | 24.3 ± 0.7 |

The comparison was repeated on public data. DUO and RUOD took the role of the target survey in turn, with the classes holothurian, echinus, scallop, and starfish. The archive was the J-EDI archive of the cruise experiments, so it came from other cameras than the target images. It holds 172 cut-outs of sea stars, 103 of sea urchins, and 134 of sea cucumbers. One class at a time was made scarce in the target survey, as the sea stars were in the cruise frames: every training image that shows the class was removed, and images were returned until the class had ten boxes. The training recipe and the parameters of GRAFT were those of the cruise experiments.

With ten starfish boxes in DUO the default augmentation reached 6.3%, plain copy-paste 10.1%, and GRAFT 29.6%. With ten echinus boxes they reached 11.4%, 20.7%, and 27.6%. On both classes GRAFT exceeded the other two methods in Welch tests with the Holm correction (p < 0.01). RUOD then took the role of the target survey to test this result on a second data set, where the same rule left 11 starfish, 11 echinus, or 17 holothurian boxes. The expected gains were written down before these runs, and no parameter was changed. On the RUOD test set GRAFT raised the AP50 of starfish from 8.2% to 35.1% and that of echinus from 18.2% to 25.9%. For holothurian no gain had been expected, yet the AP50 rose from 13.2% to 20.6%. GRAFT exceeded the default augmentation on all three classes and plain copy-paste on starfish and holothurian (p < 0.01). In all six cases the AP50 of the other two classes did not fall. The two photometric rows of Table VIII were added after these runs, with their tests fixed before their own runs. Alone, the generic photometric augmentation reached 7.7% and 9.4% on the starfish of DUO and RUOD. Applied after GRAFT it reached 37.5% and 41.5%. Both GRAFT and the combination exceeded the photometric augmentation alone on the starfish of both data sets (p < 0.001).

*Further runs on the starfish of DUO with J-EDI as the archive: AP50 of starfish on the DUO test set, with ten starfish boxes unless stated.*

| Run | Seeds | AP50 |
|---|---|---|
| Default, 30 starfish boxes | 3 | 20.6 ± 1.1 |
| GRAFT, 30 starfish boxes | 3 | 47.0 ± 0.2 |
| Default, 100 starfish boxes | 3 | 41.6 ± 1.4 |
| GRAFT, 100 starfish boxes | 3 | 60.2 ± 0.7 |
| GRAFT with 20 archive cut-outs of sea stars | 3 | 28.5 ± 0.3 |
| GRAFT with 50 archive cut-outs of sea stars | 3 | 31.1 ± 0.4 |
| RFS + paste | 3 | 10.7 ± 1.9 |
| Collage | 3 | 11.4 ± 0.6 |
| GRAFT without relighting | 3 | 22.0 ± 0.3 |
| YOLO11n, Default | 3 | 6.6 ± 2.5 |
| YOLO11n, GRAFT | 3 | 32.9 ± 1.0 |
| YOLOv8n, Default | 3 | 1.7 ± 0.5 |
| YOLOv8n, GRAFT | 3 | 32.1 ± 1.0 |

With 30 and 100 starfish boxes GRAFT reached 47.0% and 60.2%, against 20.6% and 41.6% with the default augmentation. With only 20 and 50 of the 172 archive cut-outs of sea stars it reached 28.5% and 31.1%. RFS with copy-paste and the context collage reached 10.7% and 11.4%, and GRAFT without its relighting 22.0%. YOLO11n and YOLOv8n gained with GRAFT as YOLO26n did.

*Influence of the archive: YOLO26n on three public test sets over three seeds, with DUO as the target survey with all its classes and RUOD as the archive.*

| Method | DUO AP50 | DUO AP | RUOD AP50 | RUOD AP | UDD AP50 | UDD AP |
|---|---|---|---|---|---|---|
| 10% of the DUO training images (547) |  |  |  |  |  |  |
| &nbsp;&nbsp;Default | 74.3 ± 0.6 | 50.5 | 84.6 ± 0.3 | 51.4 | 57.4 ± 0.7 | 25.6 |
| &nbsp;&nbsp;Copy-paste | 73.9 ± 0.4 | 50.0 | 84.6 ± 0.3 | 51.5 | 54.1 ± 1.3 | 24.5 |
| &nbsp;&nbsp;GRAFT | 73.9 ± 0.6 | 50.6 | 84.7 ± 0.1 | 51.5 | 53.0 ± 0.7 | 23.7 |
| 25% (1368) |  |  |  |  |  |  |
| &nbsp;&nbsp;Default | 76.4 ± 0.1 | 54.7 | 84.7 ± 0.2 | 51.1 | 55.8 ± 1.1 | 25.1 |
| &nbsp;&nbsp;Copy-paste | 76.7 ± 0.2 | 54.7 | 84.6 ± 0.2 | 51.3 | 56.6 ± 1.2 | 25.6 |
| &nbsp;&nbsp;GRAFT | 76.7 ± 0.3 | 54.6 | 84.9 ± 0.2 | 51.3 | 54.5 ± 0.3 | 25.1 |
| All DUO training images (5474) |  |  |  |  |  |  |
| &nbsp;&nbsp;Default | 81.9 ± 0.6 | 62.3 | 84.7 ± 0.2 | 49.7 | 57.1 ± 1.6 | 25.8 |
| &nbsp;&nbsp;Copy-paste | 82.2 ± 0.1 | 62.6 | 84.9 ± 0.0 | 50.1 | 56.7 ± 2.3 | 25.6 |
| &nbsp;&nbsp;GRAFT | 81.5 ± 0.4 | 62.0 | 85.2 ± 0.2 | 50.1 | 55.2 ± 0.1 | 25.1 |

The first public test used an archive from the same kind of seabed as the target survey. DUO was the target survey with all its classes, and the RUOD training images were the archive. The public sets share images, so a difference hash removed 1197 DUO and 352 RUOD training images that matched a test image. Over three seeds GRAFT stayed within 0.4 points of the default augmentation in mAP50 on the DUO test set, with all DUO training images and with nested subsets of 10% and 25%. The archive frames in the training set already showed every class under the lighting of the target images. With the same archive and ten starfish boxes the default augmentation reached 75.0% and GRAFT 78.7% over three seeds, and with the J-EDI archive the same ten boxes gave 6.3% and 29.6%. The pasted animals thus matter most where the archive frames alone cannot teach the class. On UDD, which shares footage with DUO, GRAFT scored 4.4 points below the default augmentation with 10% of the DUO training images, because the scallop received half of all pasted animals.

### Changes of GRAFT that were tested

*Changes of GRAFT that were tested, each added alone, with the difference to GRAFT in points of mAP50 in the cruise cross-validation and of the AP50 of the scarce class on 600 held-out DUO training images (seeds in parentheses).*

| Change | What it does | Cross-validation | Held-out DUO |
|---|---|---|---|
| Sampling cap | no taxon above twice the uniform share of the pasted animals | -2.4 (3) | -0.1 (3) |
| Target size prior | height of a pasted animal drawn from the box heights of the target frames | -1.7 (3) | -0.1 (3) |
| Preference for target animals | annotated animals of the target frames pasted with a probability of 0.5 | -3.0 (3) | -- |
| Blur and noise matching | blur and sensor noise of the paste location added to the animal | -3.4 (3) | +0.3 (3) |
| Context band | band of source background of 10% of the box side kept around the animal | -3.7 (3) | -0.3 (3) |
| Bound on the contrast change | ratio of the ring range to the animal range limited to between 0.5 and 2 | +1.5 (1) | -1.3 (1) |
| Calibrated relighting | relation between the ranges of animal and ring fitted on annotated target animals | -2.9 (3) | -1.0 (1) |

Seven changes of GRAFT were tested on development data without any test set. A change would have been adopted with a gain of at least 1.0 points on one development set and no loss above 0.5 points on the other. No change met this rule, so GRAFT contains none of them.

### Training cost

At its training probability GRAFT added 3.1 ms of processor time to a training frame on average, measured in one process over 400 cruise frames. The other augmentations added between 0.8 ms for plain copy-paste and 10.2 ms for AmpMix. An epoch of YOLO26n on the RTX 5070 took 14.7 s with the default augmentation and 14.8 s with GRAFT.

## Planned and later experiments

The methods were compared first by cross-validation over the eight training dives and then on the test sets. The training and test dives were fixed before any annotation. Rules fixed before the cross-validation decided which components and extensions stayed in GRAFT and which three existing augmentations went on to the test sets with the default augmentation. The planned comparisons set GRAFT against the default augmentation, against the existing augmentation with the highest mean test score, and against plain copy-paste, each with a Welch *t*-test over the 10 seeds and Holm correction. No checkpoint was selected on any test set.

The label budget and the detectors YOLO26s, YOLO11n, YOLOv8n and YOLOv10n are descriptive experiments. After the test comparison, further runs were scored on the test sets. They cover the other seven augmentations, GRAFT with one component changed, the detectors YOLO12n, YOLOv9t, YOLOv5nu and RT-DETR-l, and the public data sets. GRAFT followed by the generic photometric augmentation was added once the first of these scores were known. The 10% and 25% budgets of the public test with RUOD as the archive were added after the first seed with all DUO training images was scored. These additions are descriptive and carry no significance test.

The public tests with a scarce class were defined after the test with RUOD as the archive had been scored. Their classes, three methods, and tests were written down before their runs: for each scarce class GRAFT against the default augmentation and against plain copy-paste, by Welch *t*-tests over five seeds with Holm correction over the six tests of each target data set. For RUOD as the target the expected gains were written down as well: at least 10 points over the default augmentation and 5 points over plain copy-paste for starfish, at least 5 points over the default augmentation for echinus, and no gain for holothurian. The further runs on the starfish of DUO and the tested changes are descriptive. The generic photometric augmentation alone and after GRAFT was added to both targets after these runs. Before the added runs it was written down that on starfish the photometric augmentation alone would score at least 5 points below GRAFT and at least 10 points below the combination, with four Welch *t*-tests under one Holm correction.

## Data

**Cruise frames.** 3689 frames from the video of three cruises to seamounts and abyssal plains of the western Pacific Ocean, with 2493 annotated animals. The animals are labelled with 12 named taxa and an other-animal class, the 13 taxa of the detector, or as animals of unknown taxon, which are ignore regions in evaluation. Cruise A comprises 12 dives of a work-class ROV at four seamount sites. Cruise B comprises one dive of the same vehicle on another seamount, recorded by one high-definition camera and six standard-definition cameras. Cruise C comprises two dives of a second deep-sea vehicle, recorded by its pan-tilt camera and its manipulator camera. The frames were sampled from the video every 6 s, de-duplicated by perceptual hashing, and distributed over dives and cameras by quotas fixed before any annotation. The eight training dives of Cruise A (1785 frames) come from three seamount sites, and each test set adds one source of shift.

*Table I. Training dives and test sets of the cruise frames*

| Set | Frames from | New with respect to training | Frames |
|---|---|---|---|
| Training | Cruise A, eight dives at three sites, main camera |  | 1785 |
| T1 | Cruise A, one held-out dive at each of the three sites, main camera | dive | 523 |
| T2 | Cruise A, the dive at a fourth site, main camera | site | 349 |
| T3 | Cruise A, T1 dives, second camera | camera | 223 |
| T4 | Cruise B, high-definition and standard-definition cameras | cruise, cameras | 406 |
| T5 | Cruise C, pan-tilt and manipulator cameras | vehicle, cruise | 403 |

![Fig. 2](docs/img/fig02_dataset.jpg)

*Fig. 2. The annotated cruise data set from three of our own cruises. (a) One frame of each camera group with its annotated animals and the set that the frame belongs to. Box colours mark the main taxa, the rare taxa, and other animals. Below each frame are the numbers of frames and annotated animals of its camera group. (b) An animal of each of the 12 named taxa from the full-resolution frame, with the number of its boxes in all cruise frames. Names of the rare taxa are in gold. A fixed rule chose the frame with the most annotated animals of each camera group and the largest box of each taxon, except for the anemone, where a typical animal was chosen.*

<p align="center"><img src="docs/img/fig03_sources.png" width="560" alt="Fig. 3"></p>

*Fig. 3. Training sources and test sets. (a) Boxes per taxon in the cruise training dives and in the archive training set on a logarithmic scale. (b) Square root of the box area as a fraction of the frame, with the medians as dashed lines. (c) Box height against the bottom row of the box in the cruise training frames, with the median height of each octile band of bottom rows. (d) Boxes of the main and the rare taxa in each cruise test set.*

**Archive set.** Close-up frames from the JAMSTEC E-library of Deep-sea Images ([J-EDI](https://www.godac.jamstec.go.jp/jedi/)), whose classes are mapped onto the same taxa (supplementary material, Section S1). The use of J-EDI images is subject to the J-EDI terms of use.

**Public data sets.** [DUO](https://github.com/chongweiliu/DUO), [RUOD](https://github.com/dlut-dimt/RUOD) and [UDD](https://github.com/chongweiliu/UDD_Official) are downloaded from their authors. The lists in `data/public_lists` name the images of each split of the paper, and `removed_duplicates.json` names the training images that were removed as duplicates of test images.

**Availability.** The cruise frames and their annotations will be released on the project page. Until then they are available from the corresponding authors on reasonable request. The repository holds the split lists as frame names and the main and rare taxa of the evaluation.

This repository holds the split lists in `data/lists`, one frame name per line, and the main and rare taxa of the evaluation in `data/eval_classes.json`. Cruise frames are named `<cruise>_<dive>_<camera>_<id>.jpg` and archive frames `S_<archive class>_<index>.jpg`.

| List | Frames | Content |
|---|---|---|
| `cruise_trainval` | 1785 | eight training dives of Cruise A, training set of all test runs |
| `cruise_train`, `cruise_val` | 1516, 269 | a split of `cruise_trainval`; `cruise_val` is only predicted |
| `cruise_trainval_p10`, `_p25`, `_p50` | 177, 446, 892 | nested subsets for the label budget, with the same share of every dive |
| `fold{0..3}_train`, `fold{0..3}_heldout` |  | four cross-validation folds, each holding out two training dives |
| `temporal_fold{0..3}_train`, `temporal_cruise_trainval` |  | neighbour frames of the temporal-neighbour extension (Table II) |
| `test_T1` to `test_T5`, `test_cruise` | 523, 349, 223, 406, 403; 1904 | test sets and their union |
| `cond_dark`, `cond_lowcontrast`, `cond_blur` | 476 each | darkest quarter, quarter with the lowest RMS contrast and quarter with the lowest variance of the Laplacian of the pooled test frames |
| `oc_train`, `oc_val`, `oc_test` | 4050, 507, 505 | archive set |
| `data/public_lists/*` |  | splits of DUO, RUOD and UDD for the public tests; `duo_rare_*` and `ruod_rare_*` are the training lists with a scarce class (Table VIII) |

## Per-run scores

Every table of the paper is a mean over the runs listed in [results/](results). Scores are fractions. The method names are those of `code/methods.json`: `B0_base` (Default), `B1_rfs` (RFS), `B2_mixup` (MixUp), `B3_naive_paste` (Copy-paste), `B5_poisson_paste` (Poisson pasting), `B6_photo` (Generic photometric), `B7_ocenv` (Habitat presets), `B8_ampmix` (AmpMix), `B9_lumiaug` (LumiAug), `B10_context_collage` (Collage), `B11_rfs_paste` (RFS + paste) and `GRAFT_s` (GRAFT). The suffixes `_p10`, `_p25`, `_p50` mark the label budget and `_yolo26s` to `_rtdetr-l` the detector.

| File | Runs | Content |
|---|---|---|
| `test_boot0.csv` | five methods, seeds 0 to 9 | for the pooled test frames (`test`), each test set (`T1` to `T5`) and the archive test set (`oc`): mAP50, mAP50-95, rare-group AP50, class-agnostic AP50, false positives per empty frame and the AP50 of each taxon; `train_min` is the training time in minutes |
| `e6_boot0.csv` | seven other augmentations, seeds 0 to 2 | same columns |
| `e7_boot0.csv` | GRAFT with one component changed, seeds 0 to 4; GRAFT + generic photometric, seeds 0 to 2 | same columns |
| `e4_boot0.csv` | label budget, seeds 0 to 4 | same columns |
| `e5_boot0.csv` | eight other detectors, seeds 0 to 2 | same columns |
| `test_extra_boot0.csv` | all test runs of YOLO26n | mAP75, precision and recall at a confidence threshold of 0.25; for the five methods also the mAP50 on the in-situ labels and on the dark, low-contrast and blurred quarters |
| `cv_boot0.csv` | cross-validation, seeds 0 to 2 or seed 0 | mAP50 of each fold model on its held-out dives |
| `pub_boot0.csv` | public test with RUOD as the archive, seeds 0 to 2 | one row per run and test list: AP50 and AP of each class, their means, precision and recall |
| `scarce_boot0.csv`, `scarce_ruod_boot0.csv` | public tests with a scarce class and the J-EDI archive, DUO and RUOD as the target, seeds 0 to 4; further runs on DUO, seeds 0 to 2 | one row per run: AP50 of the scarce class, of starfish, echinus and holothurian, and the mean of the two other classes on the test set of the target |
| `e2_stats.json` | five methods, seeds 0 to 9 | planned comparisons (Welch *t*-test, Holm correction) and 95% bootstrap intervals |
| `latency.json`, `detector_size.json`, `training_cost.json` |  | time per frame, parameters and FLOPs of each detector; epoch time and processor time of each augmentation |
| `pr_confusion.json`, `frame_diff.json`, `cam_energy.json`, `range_check.json` |  | values behind Figs. 10 and 11, the per-frame comparison of Fig. 9, the heat shares of Fig. 12 and the range check of Fig. 5 |

## Repository layout

| Path | Content |
|---|---|
| `code/paper_tables.py` | prints Tables II to VIII and the tables of the public tests from `results/` |
| `code/methods.json`, `code/jobs.py` | configuration of every method, and the training commands of every experiment |
| `code/train.py`, `code/train_rtdetr.py` | training with one augmentation and prediction of the evaluation lists, for the YOLO detectors and for RT-DETR-l |
| `code/augment.py`, `code/aug_methods.py` | GRAFT and the compared augmentations, inserted into the Ultralytics data pipeline before mosaic |
| `code/build_bank.py`, `code/shrink_bank.py` | instance bank: SAM 2.1 cut-outs with quality rules, then a copy at the training scale |
| `code/evaluate.py`, `code/aggregate.py`, `code/cv_folds.py`, `code/extra_metrics.py` | COCO matching with ignore regions and the metrics of the paper; one csv row per method and seed |
| `code/test_stats.py` | planned comparisons, bootstrap intervals, in-situ labels and imaging-condition subsets |
| `code/pr_confusion.py`, `code/frame_diff.py`, `code/gradcam.py`, `code/range_check.py` | analyses behind Figs. 5 and 9 to 12 |
| `code/latency.py`, `code/aug_timing.py` | time per frame of each detector, processor time of each augmentation |
| `code/build_public.py`, `code/pub_bank.py`, `code/pub_cap.py`, `code/pub_train.py`, `code/pub_eval.py` | the public test on DUO, RUOD and UDD with RUOD as the archive |
| `code/build_scarce.py`, `code/scarce_train.py`, `code/scarce_eval.py` | the public tests with a scarce class and the J-EDI archive (Table VIII) |
| `code/aug_samples.py` | sample sheets of an augmentation |
| `data/` | split lists and evaluation classes |
| `results/` | per-run scores |
| `weights/` | YOLO26n trained with GRAFT and with the default augmentation, seed 0 |
| `docs/` | project page and supplementary material |

## Usage

**Environment.** Tested with Python 3.12, PyTorch 2.11 and Ultralytics 8.4.158 on one NVIDIA RTX 5070 (12 GB) or RTX 4070 Ti SUPER (16 GB). One training run of YOLO26n took 45 to 60 minutes and one of RT-DETR-l about 3.2 hours on the RTX 5070.

```bash
git clone https://github.com/panzerjagerWang/GRAFT && cd GRAFT
pip install -r requirements.txt
```

### Tables from the per-run scores

```bash
python code/paper_tables.py
```

### Public data sets with RUOD as the archive

Download DUO, RUOD and UDD from their authors and arrange each as the first lines of `code/build_public.py` describe. The script writes the data folder with the splits of the paper. With `--check-duplicates` it also recomputes the duplicate images from the downloads.

```bash
python code/build_public.py --duo <DUO> --ruod <RUOD> --udd <UDD> --out data_pub --check-duplicates
python code/pub_bank.py --mix data_pub --fullres data_pub/fullres --out bank_pub_full --lists duo_bank,oc_ruod_bank
python code/shrink_bank.py --src bank_pub_full --dst bank_pub
python code/pub_cap.py --bank bank_pub --mix data_pub
python code/jobs.py --experiment public --root data_pub --bank bank_pub > jobs_public.sh
bash jobs_public.sh
python code/pub_eval.py --root data_pub --runs runs/public --out results/my_pub_boot0.csv
```

`pub_cap.py` keeps at most 3000 instances per source and class. In the paper the bank held 21 968 instances, with 3000 of each class from RUOD and 3000, 3000, 968 and 3000 holothurians, echini, scallops and starfish from DUO. A run with all DUO training images took about 45 minutes on the RTX 5070.

### Public data sets with a scarce class (Table VIII)

These tests need the folders of the public test above (`data_pub`, `bank_pub`) and those of the cruise experiments with the archive set (`data`, `bank`). `code/build_scarce.py` writes the data folder and one instance bank for each target data set. The training lists with a scarce class are in `data/public_lists`.

```bash
python code/build_scarce.py --pub data_pub --base data --pub-bank bank_pub --base-bank bank --out data_scarce --bank bank_scarce --bank-ruod bank_scarce_ruod
python code/jobs.py --experiment scarce --root data_scarce --bank bank_scarce > jobs_scarce.sh
python code/jobs.py --experiment scarce_ruod --root data_scarce --bank bank_scarce_ruod > jobs_scarce_ruod.sh
bash jobs_scarce.sh && bash jobs_scarce_ruod.sh
python code/scarce_eval.py --root data_scarce --runs runs/scarce --out results/my_scarce_boot0.csv
python code/scarce_eval.py --root data_scarce --runs runs/scarce_ruod --target ruod --out results/my_scarce_ruod_boot0.csv
```

Table VIII needs the default augmentation, the generic photometric augmentation, copy-paste, GRAFT, and GRAFT followed by the photometric augmentation with five seeds for each scarce class and target. A run took about 30 minutes on the RTX 5070.

### Cruise experiments

The scripts read a data folder (`--root`) with the following content. `lists/` and `eval_classes.json` are part of this repository, so the frames and labels can be added to `data/`.

```
data/
  lists/<list>.txt        frame names (this repository)
  eval_classes.json       main and rare taxa (this repository)
  images/<name>.jpg       frames resized to a long side of 640 pixels
  labels/<name>.txt       training boxes in YOLO format, classes 0-12 (an animal of unknown taxon is trained as otherbio)
  labels14/<name>.txt     evaluation boxes, class 13 for an animal of unknown taxon (ignore region)
  labels14_insitu/        as labels14, with the specimens on the vehicle as ignore regions (in-situ column of Table VI)
  images.csv              one row per frame: name, source (cruise or oc), split (train, val, T1-T5, oc_*), dive, camera
```

The classes are `fish, seastar, brittlestar, urchin, cucumber, crinoid, coral, anemone, seapen, sponge, crustacean, worm, otherbio`. In the code the archive set is called `oc`.

**Instance bank.** SAM 2.1 is prompted with each box on the full-resolution frame (a folder with `images/<name>.jpg` at the original resolution). The cut-outs are then copied at the training scale.

```bash
python code/build_bank.py --mix data --fullres <full-resolution folder> --out bank_full --lists oc_train,cruise_trainval
python code/shrink_bank.py --src bank_full --dst bank
python code/aug_samples.py --root data --list cruise_trainval --aug graft --out sheet.jpg \
  --aug-args '{"bank":"bank","sampling":"scarcity","placement":"uniform","degrade":false,"max_tries":30,"p":0.6,"relight":"local_range"}'
```

**Training.** Every run starts from the COCO weights of the detector (downloaded by Ultralytics, or read from `--weights-dir`) and uses 640 pixels, batch 32, MuSGD with learning rate 0.01 and momentum 0.9, 100 epochs with mosaic closed in the last 10, the default augmentation of Ultralytics and the weights of the last epoch. `code/jobs.py` prints the commands of each experiment. GRAFT with the configuration of the paper and seed 0 is

```bash
python code/train.py --root data --train cruise_trainval,oc_train --val oc_val \
  --predict test_cruise,oc_test,cruise_val --model yolo26n --epochs 100 --seed 0 \
  --project runs/test --name t_GRAFT_s --aug graft \
  --aug-args '{"bank":"bank","sampling":"scarcity","placement":"uniform","degrade":false,"max_tries":30,"p":0.6,"relight":"local_range"}'
```

| Experiment | Command | Runs | Tables |
|---|---|---|---|
| Cross-validation | `python code/jobs.py --experiment cv` | 288 | II, III, CV column of IV |
| Planned test comparison | `--experiment test` | 50 | IV to VI |
| Other seven augmentations | `--experiment test_more` | 21 | IV |
| Components and GRAFT + photometric | `--experiment components` | 18 | IV |
| Label budget | `--experiment budget` | 30 | VII |
| Other detectors | `--experiment detectors` | 48 | VII |
| Public data sets, RUOD as the archive | `--experiment public --root data_pub --bank bank_pub` | 27 | Section VI-C |
| Public data sets, scarce class, DUO as the target | `--experiment scarce --root data_scarce --bank bank_scarce` | 132 | VIII |
| Public data sets, scarce class, RUOD as the target | `--experiment scarce_ruod --root data_scarce --bank bank_scarce_ruod` | 75 | VIII |

Each run writes `runs/<experiment>/<name>_s<seed>/` with the weights of the last epoch, `pred_<list>.json` for each predicted list and `done.json`. A run with a `done.json` is skipped. The extensions with real marine snow and with equipment distractors read the folders `snow/` and `gear/` of the instance bank, and the temporal-neighbour extension reads the neighbour frames. These files are derived from the cruise video and are not in this repository.

**Scoring.** The scripts below write the csv and json formats of `results/`.

```bash
python code/aggregate.py --root data --runs runs/test --test --out results/my_test_boot0.csv
python code/aggregate.py --root data --runs runs/test_more --test --out results/my_e6_boot0.csv
python code/aggregate.py --root data --runs runs/components --test --out results/my_e7_boot0.csv
python code/aggregate.py --root data --runs runs/budget --test --out results/my_e4_boot0.csv
python code/aggregate.py --root data --runs runs/detectors --test --out results/my_e5_boot0.csv
python code/cv_folds.py --root data --runs runs/cv --out results/my_cv_boot0.csv
python code/extra_metrics.py --root data --runs runs/test,runs/test_more,runs/components --out results/my_test_extra.csv
python code/test_stats.py --root data --runs runs/test --graft GRAFT_s --b0 B0_base --b3 B3_naive_paste \
  --existing B3_naive_paste,B10_context_collage,B11_rfs_paste --boot 1000 --out results/my_stats.json
python code/evaluate.py --root data --pred runs/test/t_GRAFT_s_s0/pred_test_cruise.json --list test_cruise --by-split
```

**Analyses.**

```bash
python code/pr_confusion.py --root data --runs runs/test --stats results/e2_stats.json --out results/my_pr_confusion.json
python code/frame_diff.py data results/my_frame_diff.json runs/test
python code/gradcam.py energy --root data --runs runs/test --out results/my_cam_energy.json
python code/range_check.py --bank bank --out results/my_range_check.json
python code/latency.py --root data --test runs/test --detectors runs/detectors --out results/my_latency.json
python code/aug_timing.py --root data --bank bank --out results/my_aug_timing.json
```

**Weights.** `weights/graft_yolo26n_seed0.pt` and `weights/default_yolo26n_seed0.pt` are YOLO26n trained with GRAFT and with the default augmentation on the cruise training dives and the archive training set, seed 0, weights of the last epoch (pooled test mAP50 20.2 and 17.1). They are the models of Figs. 8, 9 and 12.

```python
from ultralytics import YOLO
model = YOLO("weights/graft_yolo26n_seed0.pt")
model.predict("frame.jpg", imgsz=640, conf=0.25, save=True)
```

## Limitations

* The quality rules of the instance bank let some poor masks through, such as brittle stars segmented together with sediment.
* The cruise experiments covered three cruises to the western Pacific Ocean, and the public tests covered two shallow-water data sets with three scarce classes.
* Relighting assumes that an animal spans a reflectance range similar to that of the seafloor around it. On a low-contrast seafloor this mapping can fade an animal almost into the background.
* Onboard inference on vehicle hardware, abundance estimation, and tracking of animals along the video were not evaluated.

## License

The code is released under the GNU AGPL-3.0, because it builds on Ultralytics, which is released under the AGPL-3.0. The model weights are provided for research use.

## Citation

```bibtex
@article{wang2026graft,
  title  = {{GRAFT}: Detection of Deep-Sea Benthic Megafauna Across Dives and Vehicles by Radiometry-Aware Transplantation of Archive Animals},
  author = {Wang, Jiaqing and Hu, Ruixuan and Qin, Jie and Zhou, Hexiong and Zeng, Zheng},
  note   = {Manuscript},
  year   = {2026}
}
```

Contact: zhou_hexiong@sjtu.edu.cn, zheng.zeng@sjtu.edu.cn
