# GRAFT: Detection of deep-sea benthic megafauna across dives and vehicles by radiometry-aware transplantation of archive animals

Code, data lists, results and model weights for the paper

> **GRAFT: Detection of deep-sea benthic megafauna across dives and vehicles by radiometry-aware transplantation of archive animals**
> Jiaqing Wang†, Ruixuan Hu†, Jie Qin†, Hexiong Zhou\*, Zheng Zeng\*
> State Key Laboratory of Submarine Geoscience; Key Laboratory of Polar Ecosystem and Climate Change, Ministry of Education; Shanghai Key Laboratory of Polar Life and Environment Sciences; and School of Oceanography, Shanghai Jiao Tong University, Shanghai, China
> †Equal contribution &nbsp; \*Corresponding authors

**Project page:** https://panzerjagerwang.github.io/GRAFT/ &nbsp;·&nbsp; **Supplementary material:** [`docs/supplementary.pdf`](docs/supplementary.pdf) &nbsp;·&nbsp; **Weights:** [`weights/`](weights)

## Abstract

Underwater vehicles record more video of the deep seafloor than biologists can annotate by hand. Object detectors could screen this video, but they lose accuracy on dives, cameras, and vehicles that are absent from their training data. Rare taxa provide too few animals to train on. We asked whether animals from an image archive can fill these gaps when they are placed into cruise frames under the light of the cruise. Generalized Radiometry-Aware Fauna Transplantation (GRAFT) cuts animals out of archive images, favours the taxa that are rare in the cruise, and maps each pasted animal to the intensity range of the seafloor around it. A random photometric change of the frame then prepares the detector for other surveys. We tested it on 3689 annotated frames from three cruises to the western Pacific Ocean with 12 named taxa. Five test sets bring in new dives and a new site, camera, cruise, and vehicle. The mean average precision of a compact detector rose over ten seeds from 15.8% with the default augmentation to 24.3%, against 18.2% for plain copy-paste. A tenth of the annotated frames was enough to match the default augmentation with all of them. At one candidate box per frame a biologist would find 67.0% of the animals instead of 60.5%. On two public data sets a starfish class with about ten training boxes gained more than 30 points of average precision. Image archives can supply training animals for taxa with few annotations in a survey.

![Fig. 1](docs/img/fig01.jpg)

*Fig. 1. Approach of the study. (a) The two image sources for the five rare taxa, with the numbers of annotated boxes in the archive training images and in the cruise training dives. (b) An archive anemone pasted into a cruise training frame with the light of its source image and after the relighting of GRAFT. (c) The five test sets and the share of the annotated animals in situ that a biologist finds at one candidate box per frame, as means over ten training seeds. Archive images are from J-EDI, JAMSTEC.*

## What can be reproduced

The repository is laid out so that each result of the paper can be checked at one of three levels.

| Level | What it reproduces | What it needs |
|---|---|---|
| 1. Tables from the per-run scores | Tables 2 and 3, the values of Figs. 5(c) and 8 to 10, and the result tables of the supplement from the scores of every run in `results/` | Python only, a few seconds |
| 2. Public data sets | The public test with RUOD as the archive (Table S16) from the downloads of DUO, RUOD and UDD: data preparation, instance bank, 27 training runs, scoring | one GPU with 12 GB |
| 3. Cruise experiments | All other results: instance bank, training, scoring, statistics and analyses | the cruise frames and the archive set |

Level 1 needs no data and no GPU. It prints the result tables from the per-run scores, which are stored for each method and seed.

```bash
git clone https://github.com/panzerjagerWang/GRAFT && cd GRAFT
python code/paper_tables.py
```

Level 2 uses only public data. The splits of the paper are in `data/public_lists`, and `code/build_public.py` builds the data folder from the three downloads. The commands are in the section on usage. The tests with a scarce class (Fig. 10) add the archive set and its instance bank to these downloads, so their training belongs to level 3. Their per-run scores are in `results/scarce_boot0.csv` and `results/scarce_ruod_boot0.csv`.

Level 3 needs the cruise frames. They and their annotations will be released on the project page. Until then they are available from the corresponding authors on reasonable request. The split lists, the method configurations, the commands of every run, and the per-run scores are already here.

## Method

GRAFT acts on the training frames before mosaic and leaves the detector and its inference unchanged. It first pastes animals into a cruise training frame and then changes the light, the colour, the sharpness, and the noise of every training frame.

### Instance bank

Every annotated animal of the archive training set and of the cruise training dives is segmented with SAM 2.1, prompted with its box on the full-resolution frame. An instance enters the bank when the bounding box of its mask overlaps the annotated box with an intersection over union of at least 0.6, its largest connected part holds at least 70% of the mask, the mask covers at least 8% of the box, and the box does not touch the frame border and is at least 8 pixels on each side at the training scale. The bank holds 5797 instances, of which 4975 come from the archive and 822 from the cruise frames. With all eight training dives, GRAFT samples from the 5588 instances of the 12 named taxa.

### Scarcity sampling

For each pasted animal GRAFT samples a taxon *k* with the probability of Eq. (1), where *n<sub>k</sub>* is the number of boxes of taxon *k* in the cruise training frames and α = 0.5, and then one bank instance of that taxon uniformly. The rarest cruise taxon receives 9.4 times as many pastes as the most common one.

$$p_k = \frac{(n_k+1)^{-\alpha}}{\sum_{j} (n_j+1)^{-\alpha}} \tag{1}$$

### Placement and composition

A cruise training frame receives pastes with probability 0.6, including the 1164 of the 1785 cruise training frames that contain no annotated animal. The number of animals is one plus a Poisson sample with mean one, capped at five. Each animal is placed at a uniform position with its annotated box height times a factor sampled uniformly from 0.5 to 1.5. A position is rejected when the box leaves the frame or overlaps an existing box by more than 30% of either box, and up to 30 positions are tried. The cut-out is composed with its mask, feathered by a Gaussian of 0.8 pixels. With these settings GRAFT pastes 1.18 animals per training frame against 1.01 for plain copy-paste with a paste probability of 0.5.

### Relighting

Under vehicle lamps a patch the size of an animal is an affine image of its reflectance, so a cut-out carries the gain and the offset of its source frame. Each channel of the cut-out is normalized with the 5th and 95th percentiles of the animal pixels and scaled to the 5th and 95th percentiles of the target pixels in a ring around the pasted mask, Eq. (6). The strength λ is sampled uniformly from 0.5 to 1, the ring is as wide as 15% of the shorter side of the patch, and an instance range below four grey levels is raised to four. The mapping uses only the observed intensities around the paste location, so it needs neither a depth map nor calibrated lamps.

$$\hat{I}_c = \lambda \left( q^{t}_{c,5} + \left(q^{t}_{c,95}-q^{t}_{c,5}\right) \frac{I_c - q^{i}_{c,5}}{q^{i}_{c,95}-q^{i}_{c,5}} \right) + (1-\lambda) I_c \tag{6}$$

The mapping assumes that an animal spans a reflectance range similar to that of the seafloor around it. On the 751 cruise animals of the named taxa in the bank, where an animal and the seafloor around it share one camera and lamp, the median ratio of the animal range to the ring range was 1.10, with quartiles of 0.86 and 1.63. The two ranges were within a factor of two for 79% of the animals. The archive animals spanned a median range of 106 grey levels in their source frames against 70 for the cruise animals.

### Photometric step

The last step changes the whole frame. It acts with probability 0.8 on every training image, including the archive images, and comes after the transplantation, so pasted animals and seafloor change together. Each colour channel is multiplied by a gain sampled uniformly from 0.7 to 1.3 and shifted by up to 25 grey levels, Eq. (7). Contrast-limited adaptive histogram equalization, a gamma from 0.7 to 1.4, a Gaussian blur of 0.5 to 1.5 pixels, and Gaussian noise of 2 to 8 grey levels follow with probabilities of 0.3, 0.5, 0.3, and 0.3.

$$I'_c = g_c I_c + b, \quad g_c \sim U(0.7, 1.3), \quad b \sim U(-25, 25) \tag{7}$$

The step had been screened in the cross-validation after the transplantation, where it lowered the mean score by 2.9 points, and it was not part of GRAFT at first. On the test sets it raised the score, so it was added after these scores were known, on the evidence of a comparison over ten seeds.

![Fig. 3](docs/img/fig03.jpg)

*Fig. 3. GRAFT on one cruise training frame. (a) An archive frame with its annotated anemone and six cut-outs of the instance bank. (b) Probability *p<sub>k</sub>* of each taxon by Eq. (1) and the number *n<sub>k</sub>* of its boxes in the cruise training frames, with the rare taxa in bold. (c) The anemone of (a) at the size factors 0.5, 1, and 1.5, and the augmented frame with three pasted animals. The cross marks a rejected position. (d) The anemone of (a) in the frame of (c), pasted with its ring in cyan and after the relighting, and the intensity ranges of the animal and of the ring that Eq. (6) maps onto each other. (e) The augmented frame under three samples of the photometric step, which then enters the mosaic augmentation and the training of YOLO26n. The tinted panels mark the two steps that set the light.*

![Fig. 4](docs/img/fig04.jpg)

*Fig. 4. Relighting of archive animals. (a) Animals of five taxa in their archive frame and pasted at the same position of a cruise training frame by a plain paste, a per-channel affine map of the background percentiles, a transfer of the colour cast, and GRAFT. All mappings use the mean training strength λ = 0.75. (b) Intensity range of each cruise animal in the bank against that of the seafloor ring around it in the same frame, with the line of equal ranges and the band within a factor of two. Darker points lie in denser regions. (c) Distribution of the intensity range of the animals of each source, with the quartiles as a bar and the median as a circle. A range is the difference of the 95th and 5th percentiles in grey levels, averaged over the three channels. Archive images are from J-EDI, JAMSTEC.*

## Results

All scores are in percent on the cruise test frames T1 to T5 (1904 frames) unless stated otherwise, and they use the checked labels (see Data). mAP50 averages the AP50 of the seven main taxa. The rare group pools the five other named taxa into one precision-recall curve. Tables whose number starts with S are in the [supplementary material](docs/supplementary.pdf).

### Accuracy across dives, sites, cameras, cruises, and vehicles

![Fig. 5](docs/img/fig05.jpg)

*Fig. 5. Accuracy of YOLO26n on the test sets. (a) mAP50 on all test frames with one dot per training seed, the quartiles as a box for ten seeds, and the mean as a line and a number. (b) mAP50 on each test set as mean and standard deviation over the seeds. (c) Change of the mAP50 on all test frames when one part of GRAFT is removed, with its 95% interval over the seeds. Scarcity sampling is replaced by uniform sampling of the taxa, and no animals are pasted into empty frames. RFS denotes repeat-factor sampling, Photometric denotes the photometric step alone, and no photom. denotes GRAFT without this step.*

*Fig. 5(c). mAP50 on all test frames when one part of GRAFT is removed, and the change against the ten seeds of GRAFT*

| Part removed | Seeds | mAP50 | Change |
|---|---|---|---|
| Photometric step | 10 | 21.5 ± 2.1 | -2.8 |
| Relighting | 5 | 22.3 ± 1.0 | -2.0 |
| Scarcity sampling | 5 | 23.2 ± 1.5 | -1.1 |
| Pasting into empty frames | 5 | 22.8 ± 2.1 | -1.5 |

*Table 2. Test results of YOLO26n. T1 to T5 give the mAP50 on each test set, and the other columns refer to all test frames. FP denotes the false positives per empty frame. All other values are in percent. The upper block holds ten seeds, and the lower block holds seeds 0 to 2.*

| Method | Seeds | T1 | T2 | T3 | T4 | T5 | mAP50 | mAP50-95 | Precision | Recall | Rare AP50 | FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Default | 10 | 24.7 | 10.7 | 23.6 | 6.6 | 14.1 | 15.8 ± 2.1 | 8.0 | 42.0 | 33.5 | 13.7 | 0.14 |
| Photometric | 10 | 23.3 | 12.0 | 28.0 | 22.0 | 16.6 | 17.3 ± 1.0 | 8.9 | 45.2 | 33.7 | 21.3 | 0.12 |
| RFS + paste | 10 | 28.3 | 11.8 | 24.8 | 4.4 | 13.1 | 17.8 ± 1.3 | 9.2 | 35.3 | 37.5 | 6.0 | 0.26 |
| Collage | 10 | 28.9 | 11.1 | 24.3 | 5.3 | 11.6 | 17.4 ± 2.1 | 8.9 | 39.4 | 35.8 | 18.6 | 0.19 |
| Copy-paste | 10 | 28.6 | 11.6 | 26.9 | 6.3 | 13.7 | 18.2 ± 2.1 | 9.3 | 36.0 | 38.3 | 6.6 | 0.25 |
| GRAFT, no photometric step | 10 | 33.3 | 12.8 | 26.5 | 5.8 | 17.1 | 21.5 ± 2.1 | 11.2 | 34.5 | 39.8 | 10.1 | 0.28 |
| **GRAFT** | 10 | 36.0 | 11.0 | 25.9 | 17.9 | 22.0 | 24.3 ± 0.8 | 13.1 | 37.3 | 39.6 | 11.7 | 0.21 |
| Default | 3 | 24.7 | 10.1 | 22.4 | 9.1 | 14.9 | 16.4 ± 2.6 | 8.3 | 42.4 | 33.7 | 11.8 | 0.13 |
| RFS | 3 | 24.8 | 10.1 | 22.2 | 8.3 | 11.4 | 15.1 ± 2.8 | 7.4 | 40.7 | 32.0 | 10.9 | 0.15 |
| MixUp | 3 | 27.6 | 12.7 | 25.7 | 12.2 | 17.4 | 18.2 ± 2.6 | 9.4 | 40.1 | 36.5 | 10.3 | 0.18 |
| Habitat presets | 3 | 25.9 | 11.2 | 18.0 | 6.0 | 12.5 | 15.1 ± 0.8 | 7.6 | 40.8 | 33.1 | 15.9 | 0.15 |
| AmpMix | 3 | 27.2 | 11.3 | 22.5 | 20.2 | 17.9 | 19.3 ± 2.3 | 10.0 | 41.9 | 35.5 | 19.0 | 0.16 |
| LumiAug | 3 | 23.6 | 10.5 | 24.7 | 15.6 | 16.6 | 17.1 ± 1.5 | 8.7 | 45.1 | 33.4 | 22.7 | 0.10 |
| Poisson pasting | 3 | 30.6 | 11.5 | 26.1 | 5.0 | 16.4 | 18.3 ± 1.4 | 9.3 | 35.9 | 38.6 | 14.4 | 0.23 |
| **GRAFT** | 3 | 36.5 | 11.4 | 27.4 | 18.6 | 19.8 | 24.3 ± 1.1 | 13.1 | 38.2 | 40.4 | 8.9 | 0.20 |

With GRAFT the mAP50 on all test frames rose from 15.8 with the default augmentation to 24.3, as shown in Fig. 5(a) and listed in Table 2. Plain copy-paste had the highest mean of the four existing methods that were tested with ten seeds, with 18.2. The gain over the default augmentation was 8.5 points with a 95% interval of 6.0 to 11.0. The gain over plain copy-paste was 6.2 points with an interval of 4.1 to 8.5. Both comparisons were significant after the Holm correction (*p* &lt; 0.001). The other six augmentations scored between 15.1 and 19.3 on seeds 0 to 2, on which GRAFT scored 24.3. The standard deviation over the seeds was 0.8 with GRAFT against 2.1 with the default augmentation and plain copy-paste. The gain did not depend on one dive. When one test dive at a time was left out, it lay between 4.2 and 10.1 points over the default augmentation and between 2.6 and 8.1 points over plain copy-paste.

Both halves of GRAFT contributed to this score. The transplantation alone reached 21.5, which is 5.7 points above the default augmentation and 3.4 points above plain copy-paste (*p* &lt; 0.001 and *p* = 0.002). The photometric augmentation reached 17.3. GRAFT exceeded the transplantation alone by 2.8 points (*p* = 0.002) and the photometric augmentation by 7.0 points (*p* &lt; 0.001). The photometric step also raised plain copy-paste, from 18.2 to 22.4 ± 2.3 over five seeds. This score was 1.9 points below GRAFT, and the difference was not significant (*p* = 0.14).

GRAFT had a higher mean than the default augmentation on all five test sets, as shown in Fig. 5(b). The gain was 11.3 points on the new dives of T1 and on the new cruise of T4, 7.9 on the new vehicle of T5, 2.3 on the second camera of T3, and 0.3 on the new site of T2. On T4 the transplantation alone did not help, with 5.8 against 6.6 for the default augmentation. There the methods that change the whole frame were better, with 22.0 for the photometric augmentation, 20.2 for AmpMix, and 15.6 for LumiAug. The photometric step brought this effect to GRAFT, which scored 17.9 on T4. On T1 and T5 GRAFT exceeded both of its halves. On T2 and T3 the score with the photometric step was 1.7 and 0.6 points below that of the transplantation alone.

At a confidence threshold of 0.25 the recall rose from 33.5% with the default augmentation to 39.6% with GRAFT, and the precision fell from 42.0% to 37.3%. GRAFT gave 0.21 false positives per empty frame against 0.14 for the default augmentation.

*Table 3. mAP50 on the animals in situ, on the darkest quarter of the test frames, the quarter with the lowest contrast, and the most blurred quarter, and on the archive test images, over ten seeds and in percent*

| Method | In situ | Dark | Low contrast | Blur | Archive |
|---|---|---|---|---|---|
| Default | 16.0 | 19.3 | 17.5 | 16.2 | 73.0 |
| Photometric | 17.7 | 28.5 | 18.7 | 18.1 | 71.5 |
| RFS + paste | 16.5 | 18.1 | 19.8 | 19.3 | 72.2 |
| Collage | 16.5 | 19.4 | 18.3 | 14.2 | 71.8 |
| Copy-paste | 16.8 | 19.2 | 18.6 | 19.3 | 73.2 |
| GRAFT, no photometric step | 19.7 | 20.5 | 26.7 | 21.5 | 72.5 |
| **GRAFT** | 21.6 | 26.8 | 29.6 | 32.5 | 72.4 |

On the animals in situ GRAFT scored 21.6 ± 0.8 against 16.0 ± 1.7 for the default augmentation and 16.8 ± 1.4 for plain copy-paste, as listed in Table 3 (*p* &lt; 0.001 for both). It also exceeded both on the dark, the low-contrast, and the blurred frames (*p* &lt; 0.001 for each). The margin was largest on the most blurred quarter, with 32.5 against 19.3 for the best existing method. On the quarter with the lowest contrast the scores were 29.6 and 19.8. On the darkest quarter the photometric augmentation had the highest mean with 28.5 against 26.8 for GRAFT. On the archive test images all seven methods scored between 71.5 and 73.2.

The relighting had the largest effect of the three parts, as shown in Fig. 5(c). Without it the score fell by 2.0 points to 22.3 ± 1.0 (*p* = 0.026). The score fell by 1.1 points with uniform sampling of the taxa and by 1.5 points without pasting into empty frames. Neither of these two differences was significant (*p* = 0.38 for both). The same three parts had been chosen on the training dives, where their removal from the transplantation alone cost 5.4, 4.0, and 4.0 points in the cross-validation. With the percentiles of the whole frame as the target of the relighting the transplantation alone scored 22.3 ± 0.9, and with the colour transfer in Lab 20.6 ± 1.8. Neither differed significantly from the 21.5 ± 2.1 with the ring (*p* = 0.69 for both).

### Taxa that gained

![Fig. 6](docs/img/fig06.jpg)

*Fig. 6. Results per taxon on all test frames over ten seeds, with the number of test boxes of each taxon in parentheses. (a) AP50 of YOLO26n with three augmentations. (b) Share of the annotated animals that were detected with their own taxon, detected with another taxon, or missed at a confidence threshold of 0.25. The upper bar of each taxon is the default augmentation, and the lower bar is GRAFT.*

*Table S9. AP50 of each taxon on all test frames over 10 seeds*

| Method | fish | seastar | brittlestar | crinoid | coral | seapen | sponge | urchin | cucumber | anemone | crustacean | worm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Default | 0.8 | 8.5 | 12.0 | 5.5 | 44.6 | 8.8 | 30.7 | 5.0 | 0.0 | 37.9 | 28.6 | 9.1 |
| Photometric | 0.4 | 14.1 | 8.7 | 6.5 | 46.1 | 7.7 | 37.9 | 11.4 | 1.6 | 48.4 | 23.8 | 11.1 |
| RFS + paste | 0.4 | 20.2 | 10.5 | 5.6 | 47.4 | 6.9 | 33.7 | 4.3 | 0.7 | 27.1 | 12.5 | 7.1 |
| Collage | 0.3 | 23.3 | 9.1 | 6.7 | 47.0 | 8.7 | 26.9 | 6.4 | 0.0 | 48.6 | 29.3 | 13.9 |
| Copy-paste | 0.4 | 20.6 | 11.1 | 5.8 | 47.7 | 7.1 | 34.5 | 6.4 | 0.0 | 25.5 | 10.4 | 11.4 |
| GRAFT, no photometric step | 1.0 | 32.6 | 12.3 | 10.4 | 49.0 | 8.1 | 37.4 | 7.8 | 0.0 | 38.3 | 19.5 | 1.7 |
| **GRAFT** | 1.4 | 45.1 | 9.9 | 12.7 | 49.7 | 6.0 | 45.4 | 6.8 | 0.1 | 47.3 | 19.4 | 1.0 |

GRAFT had a higher AP50 than the default augmentation and plain copy-paste on five of the seven main taxa, as shown in Fig. 6(a). Sea stars gained most, from 8.5% with the default augmentation to 45.1%. Sponges rose from 30.7% to 45.4%, crinoids from 5.5% to 12.7%, and corals from 44.6% to 49.7%. Sea stars and crinoids are the main taxa with the fewest training boxes after fish, with 48 and 78 boxes. Sea pens and brittle stars fell by 2.8 and 2.1 points. Without the sea stars the mean over the other six main taxa was 20.9 with GRAFT, 17.1 with the default augmentation, and 17.8 with plain copy-paste (*p* &lt; 0.001 for both). On the animals in situ these means were 20.9, 18.1, and 17.8 (*p* &lt; 0.001 for both).

Over the 12 named taxa the share of missed animals fell from 57.4% to 48.0%, and the share detected with their own taxon rose from 32.9% to 38.4%, as shown in Fig. 6(b). A further 13.6% were detected with another taxon, which a biologist can correct.

The rare group has only 32 test boxes. GRAFT detected 8.9 of them per seed with their own taxon against 8.0 for the default augmentation. The average precision of the pooled group was highest with the photometric augmentation at 21.3%, against 13.7% for the default augmentation and 11.7% for GRAFT. The difference between GRAFT and the default augmentation was not significant (*p* = 0.31). The group reached 16.0% with uniform sampling of the taxa and 17.7% without pasting into empty frames. The gain on the test frames thus came from the main taxa. The public data below test scarce classes that have many test animals.

Fig. 7 shows the frames on which the two augmentations differ most. Both found the same number of animals on 294 of the 378 test frames that show animals and no collected specimen. GRAFT found more on 58 frames and fewer on 25, averaged over the seeds.

![Fig. 7](docs/img/fig07.jpg)

*Fig. 7. Test frames on which YOLO26n with the default augmentation and with GRAFT differ most in the number of correctly detected animals, seed 0. (a) The three frames with the largest advantage of GRAFT. (b) The three frames with the largest advantage of the default augmentation. Each side shows at most one frame per test set and no collected specimens. The titles give the number of such frames per seed, averaged over ten seeds. Boxes show the detections at a confidence threshold of 0.25.*

### Review effort

![Fig. 8](docs/img/fig08.jpg)

*Fig. 8. Effort to find the animals in situ on the 1904 test frames. (a) Share of the 640 annotated animals found against the mean number of candidate boxes to inspect per frame, with the standard deviation over the seeds as a band. (b) The same for the 24 animals of the rare taxa. (c) Mean number of candidate boxes per frame at which each method finds the 60.5% that the default augmentation finds at one box, from the curves of (a). Photometric denotes the photometric step alone, and no photom. denotes GRAFT without this step. AmpMix has three seeds, and the other methods have ten.*

*Fig. 8 and Table S14. Share of the 640 animals in situ found at a mean of one candidate box per frame, and the boxes per frame needed for a fixed share*

| Method | Seeds | Any taxon | Right taxon | Rare taxa | T1 | T2 | T3 | T4 | T5 | Boxes for 60.5% | Boxes for half |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Default | 10 | 60.5 ± 1.7 | 43.6 ± 1.4 | 44.6 ± 5.2 | 63.2 | 57.3 | 69.3 | 39.7 | 42.7 | 1.00 | 0.43 |
| RFS + paste | 10 | 60.9 ± 1.3 | 44.8 ± 0.8 | 54.6 ± 3.6 | 65.6 | 56.9 | 66.8 | 37.8 | 45.8 | 0.97 | 0.44 |
| Collage | 10 | 59.9 ± 1.3 | 44.3 ± 1.2 | 47.5 ± 4.0 | 63.7 | 55.0 | 67.8 | 38.4 | 44.2 | 1.07 | 0.46 |
| Copy-paste | 10 | 61.5 ± 1.5 | 45.8 ± 1.0 | 55.4 ± 3.4 | 67.4 | 58.3 | 65.7 | 34.7 | 45.8 | 0.92 | 0.42 |
| MixUp | 3 | 61.4 ± 1.4 | 45.6 ± 1.3 | 41.7 ± 8.3 | 64.0 | 56.7 | 69.2 | 45.8 | 46.1 | 0.89 | 0.43 |
| Photometric | 10 | 64.1 ± 1.3 | 46.1 ± 1.1 | 47.5 ± 5.3 | 65.6 | 59.8 | 72.6 | 43.8 | 54.0 | 0.72 | 0.37 |
| AmpMix | 3 | 63.8 ± 1.5 | 46.9 ± 1.2 | 47.2 ± 2.4 | 64.8 | 60.4 | 70.4 | 53.1 | 53.9 | 0.77 | 0.38 |
| LumiAug | 3 | 62.3 ± 0.9 | 45.8 ± 1.9 | 45.8 ± 0.0 | 64.2 | 60.4 | 68.8 | 40.6 | 51.7 | 0.84 | 0.37 |
| Poisson pasting | 3 | 59.4 ± 1.2 | 44.3 ± 1.2 | 43.1 ± 2.4 | 62.4 | 58.5 | 61.5 | 43.8 | 51.1 | 1.15 | 0.45 |
| GRAFT, no photometric step | 10 | 63.6 ± 1.8 | 46.2 ± 1.4 | 54.6 ± 3.6 | 67.1 | 60.6 | 67.3 | 44.1 | 54.7 | 0.79 | 0.41 |
| **GRAFT** | 10 | 67.0 ± 0.7 | 47.1 ± 0.9 | 54.6 ± 5.7 | 70.7 | 63.4 | 69.5 | 52.8 | 59.3 | 0.61 | 0.35 |

At a mean of one candidate box per frame a biologist would find 67.0 ± 0.7% of the 640 animals with GRAFT, as shown in Fig. 8(a). The share was 60.5 ± 1.7% with the default augmentation and 61.5 ± 1.5% with plain copy-paste (*p* &lt; 0.001 for both). The transplantation alone, the photometric augmentation, and AmpMix reached 63.6% to 64.1%. The default augmentation needed 2.5 candidate boxes per frame to find the share that GRAFT found at one. GRAFT exceeded the default augmentation on all five test sets, as shown in Fig. 1(c). The largest rises were on the new vehicle of T5, from 42.7% to 59.3%, and on the new cruise of T4, from 39.7% to 52.8%. On the rare taxa the share rose from 44.6% with the default augmentation to 54.6%, close to the 55.4% of plain copy-paste, as shown in Fig. 8(b).

Read the other way, the curves give the effort for a fixed share of the animals. The share that the default augmentation found at one box per frame needed 0.61 boxes with GRAFT, as shown in Fig. 8(c). This is 39% less review. The photometric augmentation needed 0.72 boxes, and the transplantation alone needed 0.79. For the first half of the animals the methods were closer, with 0.43 boxes for the default augmentation and 0.35 for GRAFT.

### Annotation effort and other detectors

![Fig. 9](docs/img/fig09.jpg)

*Fig. 9. Annotation effort and detectors. (a) mAP50 of YOLO26n on all test frames against the share of the cruise training frames, as mean and standard deviation over five seeds. The dashed line marks the default augmentation with all frames. (b) mAP50 of nine detectors with the default augmentation and with GRAFT over three seeds, with the standard deviation as a band and the gain on the right.*

*Fig. 9(a). Annotation effort: test results of YOLO26n over five seeds*

| Cruise training frames | mAP50, Default | mAP50, GRAFT, no photometric step | mAP50, GRAFT | Rare AP50, Default | Rare AP50, GRAFT, no photometric step | Rare AP50, GRAFT |
|---|---|---|---|---|---|---|
| 10% (177) | 9.1 ± 1.1 | 13.7 ± 1.8 | 16.1 ± 0.9 | 5.5 ± 1.8 | 6.7 ± 2.5 | 9.1 ± 4.4 |
| 25% (446) | 12.2 ± 2.1 | 19.2 ± 1.4 | 19.8 ± 1.2 | 9.2 ± 3.5 | 8.5 ± 2.2 | 15.6 ± 6.3 |
| 50% (892) | 15.0 ± 1.5 | 20.1 ± 1.5 | 22.2 ± 1.3 | 11.7 ± 4.3 | 11.5 ± 4.6 | 9.9 ± 3.3 |
| 100% (1785) | 15.8 ± 2.0 | 21.6 ± 2.3 | 24.1 ± 0.9 | 13.9 ± 3.2 | 10.5 ± 3.5 | 9.8 ± 3.4 |

*Fig. 9(b). Other detectors: test results over seeds 0 to 2*

| Detector | Params (M) | FLOPs (G) | Time (ms) | mAP50, Default | mAP50, GRAFT, no photometric step | mAP50, GRAFT | Rare AP50, Default | Rare AP50, GRAFT, no photometric step | Rare AP50, GRAFT | Gain of GRAFT |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO26n | 2.5 | 5.9 | 2.3 | 16.4 ± 2.6 | 22.6 ± 0.7 | 24.3 ± 1.1 | 11.8 | 8.4 | 8.9 | +7.9 |
| YOLO26s | 10.0 | 22.8 | 2.4 | 15.1 ± 0.1 | 20.4 ± 1.2 | 25.9 ± 1.9 | 7.5 | 10.5 | 12.8 | +10.8 |
| YOLO11n | 2.6 | 6.5 | 2.0 | 16.1 ± 1.1 | 21.1 ± 1.7 | 24.5 ± 1.8 | 9.1 | 6.8 | 12.6 | +8.4 |
| YOLOv8n | 3.0 | 8.2 | 1.6 | 16.2 ± 1.6 | 20.5 ± 0.4 | 22.0 ± 1.1 | 9.4 | 6.3 | 7.1 | +5.9 |
| YOLOv10n | 2.7 | 8.5 | 1.9 | 15.1 ± 0.5 | 21.6 ± 0.5 | 21.7 ± 1.2 | 8.4 | 5.4 | 13.6 | +6.6 |
| YOLO12n | 2.6 | 7.5 | 2.9 | 15.9 ± 1.8 | 23.3 ± 0.9 | 25.2 ± 0.6 | 5.5 | 7.9 | 12.7 | +9.3 |
| YOLOv9t | 2.0 | 7.9 | 3.6 | 17.1 ± 1.3 | 22.1 ± 1.9 | 23.5 ± 1.5 | 5.9 | 3.3 | 7.9 | +6.4 |
| YOLOv5nu | 2.5 | 7.2 | 1.8 | 17.2 ± 2.3 | 17.3 ± 1.4 | 20.8 ± 0.5 | 9.9 | 5.7 | 10.5 | +3.6 |
| RT-DETR-l | 32.8 | 109.9 | 13.5 | 24.0 ± 1.9 | 26.6 ± 1.8 | 28.9 ± 1.2 | 22.3 | 22.7 | 21.7 | +4.9 |

GRAFT exceeded the default augmentation by 7.1 to 8.3 points at every number of annotated cruise frames, as shown in Fig. 9(a). With a tenth of the cruise training frames it scored 16.1, close to the 15.8 of the default augmentation with all of them. With a quarter of the frames it scored 19.8. All nine detectors gained from GRAFT, by 3.6 to 10.8 points, as shown in Fig. 9(b). RT-DETR-l had the highest score with 28.9 against 24.0, at 13 times the parameters of YOLO26n. On the RTX 5070 it took 13.5 ms per frame against 2.3 ms for YOLO26n.

GRAFT added 6.7 ms of processor time to a training image, of which the photometric step took about half. An epoch of YOLO26n took 16.6 s with it and 14.8 s with the default augmentation. The trained detector keeps its size and speed.

### Scarce classes in public data

![Fig. 10](docs/img/fig10.jpg)

*Fig. 10. A class reduced to about ten boxes in public shallow-water data, with the deep-sea archive as the source of animals. (a) Cut-outs of archive sea stars and a test frame of each data set with its annotated starfish. (b) AP50 of the scarce class on the DUO test images as mean and standard deviation over five seeds, for each class made scarce in turn. (c) The same on RUOD. (d) AP50 of starfish on DUO against the number of starfish boxes in the training images, with the default augmentation and with GRAFT without the photometric step. Archive images are from J-EDI, JAMSTEC.*

*Fig. 10(b, c). AP50 of the scarce class of each column on the test set of the target data set, with J-EDI as the archive (YOLO26n, five seeds)*

| Target | Method | Starfish | Echinus | Holothurian |
|---|---|---|---|---|
| DUO | Default | 6.3 ± 1.0 | 11.4 ± 1.9 | 1.6 ± 0.3 |
|  | Photometric | 7.7 ± 1.9 | 11.3 ± 1.2 | 1.2 ± 0.5 |
|  | Copy-paste | 10.1 ± 1.5 | 20.7 ± 2.4 | 2.5 ± 1.0 |
|  | GRAFT, no photometric step | 29.6 ± 1.0 | 27.6 ± 1.8 | 2.1 ± 0.2 |
|  | GRAFT | 37.5 ± 1.0 | 30.5 ± 0.5 | 3.0 ± 0.5 |
| RUOD | Default | 8.2 ± 2.3 | 18.2 ± 1.8 | 13.2 ± 1.0 |
|  | Photometric | 9.4 ± 2.9 | 20.9 ± 3.8 | 14.7 ± 1.0 |
|  | Copy-paste | 12.5 ± 2.5 | 26.7 ± 3.0 | 13.3 ± 0.8 |
|  | GRAFT, no photometric step | 35.1 ± 1.5 | 25.9 ± 2.6 | 20.6 ± 0.5 |
|  | GRAFT | 41.5 ± 2.0 | 29.0 ± 1.7 | 24.3 ± 0.7 |

*Fig. 10(d), Tables S18 and S22. Further runs on the starfish of DUO with J-EDI as the archive (AP50, ten starfish boxes unless stated)*

| Run | Seeds | AP50 |
|---|---|---|
| Default, 30 starfish boxes | 3 | 20.6 ± 1.1 |
| GRAFT, no photometric step, 30 starfish boxes | 3 | 47.0 ± 0.2 |
| Default, 100 starfish boxes | 3 | 41.6 ± 1.4 |
| GRAFT, no photometric step, 100 starfish boxes | 3 | 60.2 ± 0.7 |
| GRAFT, no photometric step, 20 archive cut-outs of sea stars | 3 | 28.5 ± 0.3 |
| GRAFT, no photometric step, 50 archive cut-outs of sea stars | 3 | 31.1 ± 0.4 |
| RFS + paste | 3 | 10.7 ± 1.9 |
| Collage | 3 | 11.4 ± 0.6 |
| GRAFT, no photometric step, no relighting | 3 | 22.0 ± 0.3 |
| YOLO11n, Default | 3 | 6.6 ± 2.5 |
| YOLO11n, GRAFT, no photometric step | 3 | 32.9 ± 1.0 |
| YOLOv8n, Default | 3 | 1.7 ± 0.5 |
| YOLOv8n, GRAFT, no photometric step | 3 | 32.1 ± 1.0 |

With ten starfish boxes in DUO the default augmentation reached an AP50 of 6.3%, plain copy-paste 10.1%, and GRAFT 37.5%, as shown in Fig. 10(b). With ten echinus boxes the values were 11.4%, 20.7%, and 30.5%. On both classes GRAFT exceeded the other two methods (*p* &lt; 0.01). For holothurian all methods stayed at or below 3.0%.

RUOD confirmed the result without a change of any parameter, as shown in Fig. 10(c). The AP50 rose from 8.2% to 41.5% for starfish, from 18.2% to 29.0% for echinus, and from 13.2% to 24.3% for holothurian. GRAFT exceeded the default augmentation on all three classes and plain copy-paste on starfish and holothurian (*p* &lt; 0.001). In all six cases the mean AP50 of the two scored classes that were not made scarce did not fall.

The transplantation carried most of this gain. Alone it reached 29.6% and 35.1% on the starfish of DUO and RUOD, and the photometric augmentation reached 7.7% and 9.4%. The photometric step added 0.8 to 7.9 points to the transplantation in the six cases, and five of these differences were significant after the Holm correction (*p* &lt; 0.05). The gain of the transplantation alone persisted with more annotated animals, with 60.2% against 41.6% at 100 starfish boxes, as shown in Fig. 10(d). With only 20 and 50 of the 172 archive sea stars it reached 28.5% and 31.1%.

### All scores of the test comparison

*Table S13. All scores of the test comparison (10 seeds, seeds 0 to 2, seeds 0 to 4)*

| Method | Seeds | CV | T1 | T2 | T3 | T4 | T5 | mAP50 | mAP50-95 | mAP75 | Precision | Recall | Rare AP50 | FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Default | 10 | 16.1 | 24.7 | 10.7 | 23.6 | 6.6 | 14.1 | 15.8 ± 2.1 | 8.0 | 7.3 | 42.0 | 33.5 | 13.7 | 0.14 |
| Photometric | 10 | 16.5 | 23.3 | 12.0 | 28.0 | 22.0 | 16.6 | 17.3 ± 1.0 | 8.9 | 8.2 | 45.2 | 33.7 | 21.3 | 0.12 |
| RFS + paste | 10 | 18.6 | 28.3 | 11.8 | 24.8 | 4.4 | 13.1 | 17.8 ± 1.3 | 9.2 | 8.8 | 35.3 | 37.5 | 6.0 | 0.26 |
| Collage | 10 | 18.0 | 28.9 | 11.1 | 24.3 | 5.3 | 11.6 | 17.4 ± 2.1 | 8.9 | 8.3 | 39.4 | 35.8 | 18.6 | 0.19 |
| Copy-paste | 10 | 18.2 | 28.6 | 11.6 | 26.9 | 6.3 | 13.7 | 18.2 ± 2.1 | 9.3 | 8.8 | 36.0 | 38.3 | 6.6 | 0.25 |
| GRAFT, no photometric step | 10 | 24.4 | 33.3 | 12.8 | 26.5 | 5.8 | 17.1 | 21.5 ± 2.1 | 11.2 | 10.7 | 34.5 | 39.8 | 10.1 | 0.28 |
| **GRAFT** | 10 | 21.5 | 36.0 | 11.0 | 25.9 | 17.9 | 22.0 | 24.3 ± 0.8 | 13.1 | 12.8 | 37.3 | 39.6 | 11.7 | 0.21 |
| Default | 3 | 16.1 | 24.7 | 10.1 | 22.4 | 9.1 | 14.9 | 16.4 ± 2.6 | 8.3 | 7.8 | 42.4 | 33.7 | 11.8 | 0.13 |
| RFS | 3 | 14.9 | 24.8 | 10.1 | 22.2 | 8.3 | 11.4 | 15.1 ± 2.8 | 7.4 | 6.9 | 40.7 | 32.0 | 10.9 | 0.15 |
| MixUp | 3 | 16.3 | 27.6 | 12.7 | 25.7 | 12.2 | 17.4 | 18.2 ± 2.6 | 9.4 | 8.6 | 40.1 | 36.5 | 10.3 | 0.18 |
| Photometric | 3 | 16.5 | 24.0 | 11.0 | 24.3 | 20.0 | 17.4 | 17.7 ± 0.2 | 9.0 | 8.0 | 47.1 | 34.0 | 20.2 | 0.10 |
| Habitat presets | 3 | 15.9 | 25.9 | 11.2 | 18.0 | 6.0 | 12.5 | 15.1 ± 0.8 | 7.6 | 6.9 | 40.8 | 33.1 | 15.9 | 0.15 |
| AmpMix | 3 | 17.8 | 27.2 | 11.3 | 22.5 | 20.2 | 17.9 | 19.3 ± 2.3 | 10.0 | 9.1 | 41.9 | 35.5 | 19.0 | 0.16 |
| LumiAug | 3 | 17.0 | 23.6 | 10.5 | 24.7 | 15.6 | 16.6 | 17.1 ± 1.5 | 8.7 | 8.2 | 45.1 | 33.4 | 22.7 | 0.10 |
| Poisson pasting | 3 | 17.4 | 30.6 | 11.5 | 26.1 | 5.0 | 16.4 | 18.3 ± 1.4 | 9.3 | 8.7 | 35.9 | 38.6 | 14.4 | 0.23 |
| GRAFT, no photometric step | 3 | 24.4 | 34.3 | 12.6 | 29.4 | 4.3 | 17.6 | 22.6 ± 0.7 | 11.8 | 11.7 | 35.0 | 40.0 | 8.4 | 0.26 |
| **GRAFT** | 3 | 21.5 | 36.5 | 11.4 | 27.4 | 18.6 | 19.8 | 24.3 ± 1.1 | 13.1 | 12.7 | 38.2 | 40.4 | 8.9 | 0.20 |
| Copy-paste + photometric | 5 |  | 31.9 | 12.0 | 28.4 | 17.6 | 19.0 | 22.4 ± 2.3 | 12.1 | 12.4 | 38.0 | 39.4 | 14.9 | 0.23 |
| **GRAFT** | 5 | 21.5 | 35.9 | 11.1 | 27.3 | 17.0 | 21.4 | 24.1 ± 0.9 | 13.0 | 12.7 | 37.6 | 39.8 | 9.8 | 0.21 |
| &nbsp;&nbsp;no relighting | 5 |  | 32.8 | 11.5 | 28.2 | 14.5 | 17.3 | 22.3 ± 1.0 | 12.0 | 12.0 | 37.1 | 38.0 | 9.0 | 0.22 |
| &nbsp;&nbsp;uniform taxon sampling | 5 |  | 35.1 | 11.2 | 28.9 | 17.9 | 19.4 | 23.2 ± 1.5 | 13.0 | 13.6 | 37.6 | 42.3 | 16.0 | 0.23 |
| &nbsp;&nbsp;no pasting into empty frames | 5 |  | 32.5 | 11.7 | 23.1 | 20.7 | 21.7 | 22.8 ± 2.1 | 12.0 | 12.0 | 43.1 | 37.4 | 17.7 | 0.12 |
| GRAFT, no photometric step | 5 | 24.4 | 33.4 | 12.8 | 26.9 | 6.0 | 16.2 | 21.6 ± 2.3 | 11.2 | 10.9 | 34.7 | 40.0 | 10.5 | 0.27 |
| &nbsp;&nbsp;no relighting | 5 | 19.1 | 30.6 | 11.0 | 25.6 | 4.7 | 13.0 | 18.4 ± 1.5 | 9.5 | 8.7 | 33.8 | 36.8 | 3.5 | 0.27 |
| &nbsp;&nbsp;percentiles of the whole frame | 5 |  | 35.7 | 12.3 | 27.1 | 4.8 | 15.0 | 22.3 ± 0.9 | 11.5 | 11.1 | 33.8 | 39.3 | 8.3 | 0.31 |
| &nbsp;&nbsp;colour transfer in Lab | 5 |  | 34.8 | 11.1 | 25.6 | 4.9 | 14.5 | 20.6 ± 1.8 | 10.6 | 9.7 | 34.4 | 38.1 | 11.2 | 0.28 |
| &nbsp;&nbsp;uniform taxon sampling | 5 | 20.5 | 31.3 | 12.2 | 26.9 | 6.6 | 19.2 | 20.6 ± 1.3 | 11.1 | 10.8 | 35.6 | 40.4 | 9.6 | 0.27 |
| &nbsp;&nbsp;no pasting into empty frames | 5 | 20.5 | 33.6 | 10.6 | 25.7 | 7.4 | 15.0 | 20.8 ± 1.9 | 10.8 | 10.4 | 38.8 | 36.6 | 8.5 | 0.17 |

### Cross-validation of the components and parameters

*Table S7, extract. Cross-validation of the components and extensions of the transplantation (mAP50 on the held-out dives)*

| Configuration | mAP50 | Change | Folds higher |
|---|---|---|---|
| Transplantation of GRAFT | 24.4 ± 2.5 |  |  |
| &nbsp;&nbsp;uniform taxon sampling | 20.5 ± 2.2 | -4.0 | 1 of 4 |
| &nbsp;&nbsp;no relighting | 19.1 ± 0.4 | -5.4 | 1 of 4 |
| &nbsp;&nbsp;no pasting into empty frames | 20.5 ± 0.1 | -4.0 | 1 of 4 |
| &nbsp;&nbsp;row-conditional placement | 20.1 ± 0.0 | -4.3 | 0 of 4 |
| &nbsp;&nbsp;real marine snow | 21.9 ± 2.0 | -2.5 | 1 of 4 |
| &nbsp;&nbsp;temporal neighbours | 15.3 ± 1.8 | -9.1 | 0 of 4 |
| &nbsp;&nbsp;equipment distractors | 23.9 ± 1.7 | -0.5 | 2 of 4 |
| &nbsp;&nbsp;photometric step added (GRAFT) | 21.5 ± 0.9 | -2.9 | 2 of 4 |
| &nbsp;&nbsp;denser pasting | 21.3 ± 1.2 | -3.1 | 2 of 4 |
| &nbsp;&nbsp;full-strength relighting | 20.3 ± 0.8 | -4.1 | 1 of 4 |
| &nbsp;&nbsp;wider size range | 22.1 ± 1.6 | -2.4 | 1 of 4 |
| &nbsp;&nbsp;in-plane rotation | 22.5 ± 0.7 | -1.9 | 1 of 4 |
| Copy-paste | 18.2 ± 0.9 | -6.3 | 1 of 4 |

*Table S8. Cross-validation of GRAFT without the photometric step and with one parameter changed*

| Setting | mAP50 | Change | Folds higher | Folds 2 to 4 |
|---|---|---|---|---|
| Transplantation of GRAFT | 24.4 ± 2.5 |  |  | 20.7 |
| &nbsp;&nbsp;alpha = 0.25 | 21.5 ± 0.8 | -2.9 | 3 of 4 | 21.1 |
| &nbsp;&nbsp;alpha = 1.0 | 22.1 ± 1.0 | -2.3 | 2 of 4 | 20.3 |
| &nbsp;&nbsp;ring width 10% | 21.8 ± 1.7 | -2.7 | 1 of 4 | 20.8 |
| &nbsp;&nbsp;ring width 25% | 23.2 ± 2.7 | -1.3 | 1 of 4 | 21.1 |

The components and extensions were chosen by a cross-validation over the eight training dives. All extensions scored below the transplantation, also the photometric step, which was added later on the evidence of the test sets. After the transplantation had been fixed, the sampling exponent α and the ring width were changed one at a time. Most of the difference between these settings and the default values came from the first fold. The score of the default values comes from the runs that selected them, so this comparison favours them.

### Influence of the archive in the public test

*Table S16. YOLO26n on three public test sets over three seeds (DUO as the target survey, RUOD as the archive)*

| Method | DUO AP50 | DUO AP | RUOD AP50 | RUOD AP | UDD AP50 | UDD AP |
|---|---|---|---|---|---|---|
| 10% of the DUO training images (547) |  |  |  |  |  |  |
| &nbsp;&nbsp;Default | 74.3 ± 0.6 | 50.5 | 84.6 ± 0.3 | 51.4 | 57.4 ± 0.7 | 25.6 |
| &nbsp;&nbsp;Copy-paste | 73.9 ± 0.4 | 50.0 | 84.6 ± 0.3 | 51.5 | 54.1 ± 1.3 | 24.5 |
| &nbsp;&nbsp;GRAFT, no photometric step | 73.9 ± 0.6 | 50.6 | 84.7 ± 0.1 | 51.5 | 53.0 ± 0.7 | 23.7 |
| 25% (1368) |  |  |  |  |  |  |
| &nbsp;&nbsp;Default | 76.4 ± 0.1 | 54.7 | 84.7 ± 0.2 | 51.1 | 55.8 ± 1.1 | 25.1 |
| &nbsp;&nbsp;Copy-paste | 76.7 ± 0.2 | 54.7 | 84.6 ± 0.2 | 51.3 | 56.6 ± 1.2 | 25.6 |
| &nbsp;&nbsp;GRAFT, no photometric step | 76.7 ± 0.3 | 54.6 | 84.9 ± 0.2 | 51.3 | 54.5 ± 0.3 | 25.1 |
| All DUO training images (5474) |  |  |  |  |  |  |
| &nbsp;&nbsp;Default | 81.9 ± 0.6 | 62.3 | 84.7 ± 0.2 | 49.7 | 57.1 ± 1.6 | 25.8 |
| &nbsp;&nbsp;Copy-paste | 82.2 ± 0.1 | 62.6 | 84.9 ± 0.0 | 50.1 | 56.7 ± 2.3 | 25.6 |
| &nbsp;&nbsp;GRAFT, no photometric step | 81.5 ± 0.4 | 62.0 | 85.2 ± 0.2 | 50.1 | 55.2 ± 0.1 | 25.1 |

In the first public test DUO was the target survey with all its classes, and the RUOD training images were the archive. The archive images already showed every class under the light of the target images, and GRAFT without the photometric step stayed within 0.4 points of the default augmentation on the DUO test set. The pasted animals matter most where a class is scarce in the survey and the archive shows it under other light, as in Fig. 10.

### Changes of GRAFT that were tested

*Changes of GRAFT that were tested, each added alone to GRAFT without the photometric step, with the difference to this form in points of mAP50 in the cruise cross-validation and of the AP50 of the scarce class on 600 held-out DUO training images (seeds in parentheses).*

| Change | What it does | Cross-validation | Held-out DUO |
|---|---|---|---|
| Sampling cap | no taxon above twice the uniform share of the pasted animals | -2.6 (3) | -0.1 (3) |
| Target size prior | height of a pasted animal drawn from the box heights of the target frames | -1.1 (3) | -0.1 (3) |
| Preference for target animals | annotated animals of the target frames pasted with a probability of 0.5 | -3.0 (3) | – |
| Blur and noise matching | blur and sensor noise of the paste location added to the animal | -3.6 (3) | +0.3 (3) |
| Context band | band of source background of 10% of the box side kept around the animal | -3.9 (3) | -0.3 (3) |
| Bound on the contrast change | ratio of the ring range to the animal range limited to between 0.5 and 2 | +1.2 (1) | -1.3 (1) |
| Calibrated relighting | relation between the ranges of animal and ring fitted on annotated target animals | -3.0 (3) | -1.0 (1) |

Seven changes of GRAFT were tested on development data without any test set. A change would have been adopted with a gain of at least 1.0 points on one development set and no loss above 0.5 points on the other. No change met this rule, so GRAFT contains none of them.

## Planned and later experiments

The training and test dives were fixed before any annotation. The methods were compared first by cross-validation over the eight training dives and then on the test sets. Rules fixed before the cross-validation decided which components stayed in the transplantation and which three existing augmentations went on to the test sets with the default augmentation. The planned comparisons set GRAFT without the photometric step against the default augmentation, against the existing augmentation with the highest mean test score, and against plain copy-paste, each with a Welch *t*-test over the 10 seeds and Holm correction. No checkpoint was selected on any test set.

The labels were checked once more after the first scores were known, as described in the section on data. The models were not trained again. `results/test_boot0_before_label_check.csv` holds the scores on the labels before the check, and Table S6 compares both. Every planned test had the same outcome.

The photometric step had been screened in the cross-validation, where it lowered the score, and was not part of GRAFT at first. It raised the score on the test sets with three seeds. We then planned a comparison over ten seeds against the transplantation alone and the photometric augmentation alone. When five of the ten seeds were known, we wrote down that the step would join GRAFT if both differences were positive and significant after the Holm correction with all ten seeds. Both were (`results/test_stats.json`). The comparisons of the paper were then repeated for the full method.

*Table S6. Test results over ten seeds on the original and on the checked labels*

| Method | mAP50, original | mAP50, checked | Rare AP50, original | Rare AP50, checked |
|---|---|---|---|---|
| Default | 14.5 ± 1.9 | 15.8 ± 2.1 | 9.7 | 13.7 |
| Photometric | 15.8 ± 0.9 | 17.3 ± 1.0 | 15.2 | 21.3 |
| RFS + paste | 16.4 ± 1.2 | 17.8 ± 1.3 | 4.2 | 6.0 |
| Collage | 16.3 ± 2.1 | 17.4 ± 2.1 | 13.2 | 18.6 |
| Copy-paste | 16.7 ± 2.1 | 18.2 ± 2.1 | 4.7 | 6.6 |
| GRAFT, no photometric step | 20.0 ± 2.0 | 21.5 ± 2.1 | 7.2 | 10.1 |
| **GRAFT** | 22.4 ± 0.8 | 24.3 ± 0.8 | 8.5 | 11.7 |

The experiments with fewer cruise frames and with other detectors are descriptive. After the planned comparison, further runs were scored on the test sets: the other six augmentations, the photometric augmentation alone, GRAFT with one component removed or changed, a relighting to the whole frame instead of the ring, and plain copy-paste with the photometric step. The review effort was added after the detection scores were known, and its main value was fixed before it was computed. The comparisons of the parts of the full method were written down before their runs.

The public tests with a scarce class were defined after the test with RUOD as the archive had been scored. Their classes, methods, and tests were written down before their runs. For RUOD as the target the expected gains were written down as well: at least 10 points over the default augmentation and 5 points over plain copy-paste for starfish, at least 5 points over the default augmentation for echinus, and no gain for holothurian. These expectations were for GRAFT without the photometric step. The photometric augmentation alone and the full method were added to both targets later.

## Data

**Cruise frames.** 3689 frames from the video of three cruises to seamounts and abyssal plains of the western Pacific Ocean, with 1980 annotated animals of the 12 named taxa in the checked labels. The animals are labelled with 12 named taxa and an other-animal class, the 13 taxa of the detector, or as animals of unknown taxon, which are ignore regions in evaluation. Cruise A comprises 12 dives of a work-class ROV at four seamount sites. Cruise B comprises one dive of the same vehicle on another seamount, recorded by one high-definition camera and six standard-definition cameras. Cruise C comprises two dives of a second deep-sea vehicle, recorded by its pan-tilt camera and its manipulator camera. The frames were sampled from the video every 6 s, de-duplicated by perceptual hashing, and distributed over dives and cameras by quotas fixed before any annotation. The eight training dives of Cruise A (1785 frames) come from three seamount sites, and each test set adds one source of shift.

*Table 1. Training dives and test sets of the cruise imagery with the numbers of frames and of annotated animals of the named taxa. The training labels include 42 boxes that the later check removed.*

| Set | Frames from | New | Frames | Animals |
|---|---|---|---|---|
| Training | Cruise A, eight dives at three sites, main camera |  | 1785 | 1052 |
| T1 | Cruise A, one held-out dive at each of the three sites, main camera | dive | 523 | 374 |
| T2 | Cruise A, the dive at a fourth site, main camera | site | 349 | 277 |
| T3 | Cruise A, T1 dives, second camera | camera | 223 | 188 |
| T4 | Cruise B, high-definition and standard-definition cameras | cruise, cameras | 406 | 51 |
| T5 | Cruise C, pan-tilt and manipulator cameras | vehicle, cruise | 403 | 80 |

**Label check.** We checked every box of a named taxon and of the other-animal class once more after the detectors had been scored. The check showed only the annotated boxes and no detections. Boxes without an animal were removed, which were 156 of 1202 boxes in the test sets and 53 of 1155 in the training dives. Most of them were labelled as sponges and lay on nodules, rocks, or sediment. All test scores and cross-validation scores in this paper use the checked labels. The detectors had been trained before the check, so the numbers of training boxes refer to the labels used in training.

![Fig. 2](docs/img/fig02.jpg)

*Fig. 2. Annotated imagery. (a) One frame of each camera group with its annotated animals, the number of frames, and the sets that use them. (b) An animal of each named taxon from the full-resolution frames, with the numbers of its boxes in the cruise training dives, in the archive training images, and in the test sets.*

**Archive set.** Close-up frames from the JAMSTEC E-library of Deep-sea Images ([J-EDI](https://www.godac.jamstec.go.jp/jedi/)), whose classes are mapped onto the same taxa (supplementary material, Table S1). The use of J-EDI images is subject to the J-EDI terms of use.

**Public data sets.** [DUO](https://github.com/chongweiliu/DUO), [RUOD](https://github.com/dlut-dimt/RUOD) and [UDD](https://github.com/chongweiliu/UDD_Official) are downloaded from their authors. The lists in `data/public_lists` name the images of each split of the paper, and `removed_duplicates.json` names the training images that were removed as duplicates of test images.

**Availability.** The cruise frames and their annotations will be released on the project page. Until then they are available from the corresponding authors on reasonable request. The repository holds the split lists as frame names and the main and rare taxa of the evaluation.

This repository holds the split lists in `data/lists`, one frame name per line, and the main and rare taxa of the evaluation in `data/eval_classes.json`. Cruise frames are named `<cruise>_<dive>_<camera>_<id>.jpg` and archive frames `S_<archive class>_<index>.jpg`.

| List | Frames | Content |
|---|---|---|
| `cruise_trainval` | 1785 | eight training dives of Cruise A, training set of all test runs |
| `cruise_train`, `cruise_val` | 1516, 269 | a split of `cruise_trainval`; `cruise_val` is only predicted |
| `cruise_trainval_p10`, `_p25`, `_p50` | 177, 446, 892 | nested subsets for the annotation effort, with the same share of every dive |
| `fold{0..3}_train`, `fold{0..3}_heldout` |  | four cross-validation folds, each holding out two training dives |
| `temporal_fold{0..3}_train`, `temporal_cruise_trainval` |  | neighbour frames of the temporal-neighbour extension |
| `test_T1` to `test_T5`, `test_cruise` | 523, 349, 223, 406, 403; 1904 | test sets and their union |
| `cond_dark`, `cond_lowcontrast`, `cond_blur` | 476 each | darkest quarter, quarter with the lowest RMS contrast and quarter with the lowest variance of the Laplacian of the pooled test frames |
| `oc_train`, `oc_val`, `oc_test` | 4050, 507, 505 | archive set |
| `data/public_lists/*` |  | splits of DUO, RUOD and UDD for the public tests; `duo_rare_*` and `ruod_rare_*` are the training lists with a scarce class (Fig. 10) |

## Per-run scores

Every table of the paper is a mean over the runs listed in [results/](results). Scores are fractions. The method names are those of `code/methods.json`: `B0_base` (Default), `B1_rfs` (RFS), `B2_mixup` (MixUp), `B3_naive_paste` (Copy-paste), `B5_poisson_paste` (Poisson pasting), `B6_photo` (Photometric), `B7_ocenv` (Habitat presets), `B8_ampmix` (AmpMix), `B9_lumiaug` (LumiAug), `B10_context_collage` (Collage), `B11_rfs_paste` (RFS + paste), `GRAFT_s_photo` (GRAFT) and `GRAFT_s` (GRAFT without the photometric step). The suffixes `_p10`, `_p25`, `_p50` mark the share of the cruise training frames and `_yolo26s` to `_rtdetr-l` the detector.

| File | Runs | Content |
|---|---|---|
| `test_boot0.csv` | default augmentation, three existing pasting methods and GRAFT without the photometric step, seeds 0 to 9 | for the pooled test frames (`test`), each test set (`T1` to `T5`) and the archive test set (`oc`): mAP50, mAP50-95, rare-group AP50, class-agnostic AP50, false positives per empty frame and the AP50 of each taxon; `train_min` is the training time in minutes |
| `e6_boot0.csv` | seven other augmentations, seeds 0 to 2, and seeds 3 to 9 of the photometric augmentation | same columns |
| `e7_boot0.csv` | GRAFT, seeds 0 to 9; GRAFT without the photometric step and with one component changed, seeds 0 to 4 | same columns |
| `e8_boot0.csv` | GRAFT without the photometric step, relit with the statistics of the whole frame, seeds 0 to 4 | same columns |
| `e9_boot0.csv` | GRAFT with one component removed, with part of the cruise training frames, and with the other detectors; copy-paste with the photometric step | same columns |
| `test_boot0_before_label_check.csv` | seven methods, seeds 0 to 9 | the columns of `test_boot0.csv` on the labels before the check |
| `review_effort.csv` | eleven methods and GRAFT without relighting and photometric step | share of the animals in situ found for 0.1 to 3 candidate boxes per frame (Fig. 8) |
| `e4_boot0.csv` | part of the cruise training frames, default augmentation and GRAFT without the photometric step, seeds 0 to 4 | same columns |
| `e5_boot0.csv` | eight other detectors, the same two augmentations, seeds 0 to 2 | same columns |
| `test_extra_boot0.csv` | all test runs of YOLO26n | mAP75, precision and recall at a confidence threshold of 0.25, mAP50 on the in-situ labels and on the dark, low-contrast and blurred quarters |
| `cv_boot0.csv` | cross-validation, seeds 0 to 2 or seed 0 | mAP50 of each fold model on its held-out dives |
| `pub_boot0.csv` | public test with RUOD as the archive, seeds 0 to 2 | one row per run and test list: AP50 and AP of each class, their means, precision and recall |
| `scarce_boot0.csv`, `scarce_ruod_boot0.csv` | public tests with a scarce class and the J-EDI archive, DUO and RUOD as the target, seeds 0 to 4; further runs on DUO, seeds 0 to 2 | one row per run: AP50 of the scarce class, of starfish, echinus and holothurian, and the mean of the two other classes on the test set of the target |
| `test_stats.json` |  | comparisons of the paper (Welch *t*-test, Holm correction), 95% bootstrap intervals, and the tests on subsets of the test data |
| `latency.json`, `detector_size.json`, `training_cost.json` |  | time per frame, parameters and FLOPs of each detector; epoch time and processor time of each augmentation |
| `pr_confusion.json`, `frame_diff.json`, `range_check.json` |  | values behind Fig. 6(b) and Figs. S2 and S3, the per-frame comparison of Fig. 7, and the range check of Fig. 4 |

## Repository layout

| Path | Content |
|---|---|
| `code/paper_tables.py` | prints Tables 2 and 3, the values behind Figs. 8 to 10, and tables of the supplement from `results/` |
| `code/methods.json`, `code/jobs.py` | configuration of every method, and the training commands of every experiment |
| `code/train.py`, `code/train_rtdetr.py` | training with one augmentation and prediction of the evaluation lists, for the YOLO detectors and for RT-DETR-l |
| `code/augment.py`, `code/aug_methods.py` | GRAFT and the compared augmentations, inserted into the Ultralytics data pipeline before mosaic |
| `code/build_bank.py`, `code/shrink_bank.py` | instance bank: SAM 2.1 cut-outs with quality rules, then a copy at the training scale |
| `code/evaluate.py`, `code/aggregate.py`, `code/cv_folds.py`, `code/extra_metrics.py` | COCO matching with ignore regions and the metrics of the paper; one csv row per method and seed |
| `code/test_stats.py` | planned comparisons, bootstrap intervals, in-situ labels and imaging-condition subsets |
| `code/review_effort.py` | share of the animals found for a number of candidate boxes per frame (Fig. 8) |
| `code/pr_confusion.py`, `code/frame_diff.py`, `code/gradcam.py`, `code/range_check.py` | analyses behind Figs. 4, 6(b) and 7 and Figs. S2, S3 and S5 |
| `code/latency.py`, `code/aug_timing.py` | time per frame of each detector, processor time of each augmentation |
| `code/build_public.py`, `code/pub_bank.py`, `code/pub_cap.py`, `code/pub_train.py`, `code/pub_eval.py` | the public test on DUO, RUOD and UDD with RUOD as the archive |
| `code/build_scarce.py`, `code/scarce_train.py`, `code/scarce_eval.py` | the public tests with a scarce class and the J-EDI archive (Fig. 10) |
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

### Public data sets with a scarce class (Fig. 10)

These tests need the folders of the public test above (`data_pub`, `bank_pub`) and those of the cruise experiments with the archive set (`data`, `bank`). `code/build_scarce.py` writes the data folder and one instance bank for each target data set. The training lists with a scarce class are in `data/public_lists`.

```bash
python code/build_scarce.py --pub data_pub --base data --pub-bank bank_pub --base-bank bank --out data_scarce --bank bank_scarce --bank-ruod bank_scarce_ruod
python code/jobs.py --experiment scarce --root data_scarce --bank bank_scarce > jobs_scarce.sh
python code/jobs.py --experiment scarce_ruod --root data_scarce --bank bank_scarce_ruod > jobs_scarce_ruod.sh
bash jobs_scarce.sh && bash jobs_scarce_ruod.sh
python code/scarce_eval.py --root data_scarce --runs runs/scarce --out results/my_scarce_boot0.csv
python code/scarce_eval.py --root data_scarce --runs runs/scarce_ruod --target ruod --out results/my_scarce_ruod_boot0.csv
```

Fig. 10 needs the default augmentation, the generic photometric augmentation, copy-paste, and GRAFT with and without the photometric step with five seeds for each scarce class and target. A run took about 30 minutes on the RTX 5070.

### Cruise experiments

The scripts read a data folder (`--root`) with the following content. `lists/` and `eval_classes.json` are part of this repository, so the frames and labels can be added to `data/`.

```
data/
  lists/<list>.txt        frame names (this repository)
  eval_classes.json       main and rare taxa (this repository)
  images/<name>.jpg       frames resized to a long side of 640 pixels
  labels/<name>.txt       training boxes in YOLO format, classes 0-12 (an animal of unknown taxon is trained as otherbio)
  labels14/<name>.txt     evaluation boxes, class 13 for an animal of unknown taxon (ignore region)
  labels14_insitu/        as labels14, with the specimens on the vehicle as ignore regions (in-situ column of Table 3)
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

This sheet shows the transplantation without the photometric step, so that the pasted animals are easy to check.

**Training.** Every run starts from the COCO weights of the detector (downloaded by Ultralytics, or read from `--weights-dir`) and uses 640 pixels, batch 32, MuSGD with learning rate 0.01 and momentum 0.9, 100 epochs with mosaic closed in the last 10, the default augmentation of Ultralytics and the weights of the last epoch. `code/jobs.py` prints the commands of each experiment. GRAFT with the configuration of the paper and seed 0 is

```bash
python code/train.py --root data --train cruise_trainval,oc_train --val oc_val \
  --predict test_cruise,oc_test,cruise_val --model yolo26n --epochs 100 --seed 0 \
  --project runs/test --name t_GRAFT_s_photo --aug graft+photo \
  --aug-args '{"bank":"bank","graft":{"sampling":"scarcity","placement":"uniform","degrade":false,"max_tries":30,"p":0.6,"relight":"local_range"}}'
```

| Experiment | Command | Runs | Tables |
|---|---|---|---|
| Cross-validation | `python code/jobs.py --experiment cv` | 288 | S7, S8, CV column of S13 |
| Seven methods with ten seeds | `--experiment test` | 70 | 2, 3, S9 |
| Other six augmentations | `--experiment test_more` | 18 | 2, S13 |
| Components, whole-frame relighting, copy-paste with the photometric step | `--experiment components` | 45 | Fig. 5(c), S13 |
| Annotation effort | `--experiment budget` | 45 | Fig. 9 |
| Other detectors | `--experiment detectors` | 72 | Fig. 9 |
| Public data sets, RUOD as the archive | `--experiment public --root data_pub --bank bank_pub` | 27 | S16 |
| Public data sets, scarce class, DUO as the target | `--experiment scarce --root data_scarce --bank bank_scarce` | 132 | Fig. 10 |
| Public data sets, scarce class, RUOD as the target | `--experiment scarce_ruod --root data_scarce --bank bank_scarce_ruod` | 75 | Fig. 10 |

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
python code/test_stats.py --root data --runs runs/test --graft GRAFT_s_photo --b0 B0_base --b3 B3_naive_paste \
  --existing B3_naive_paste,B10_context_collage,B11_rfs_paste --boot 1000 --out results/my_stats.json
python code/evaluate.py --root data --pred runs/test/t_GRAFT_s_photo_s0/pred_test_cruise.json --list test_cruise --by-split
```

**Analyses.**

```bash
python code/pr_confusion.py --root data --runs runs/test --stats results/my_stats.json --out results/my_pr_confusion.json
python code/review_effort.py --root data --runs runs/test,runs/test_more,runs/components --out results/my_review_effort.csv
python code/frame_diff.py data results/my_frame_diff.json runs/test
python code/gradcam.py energy --root data --runs runs/test --out results/my_cam_energy.json
python code/range_check.py --bank bank --out results/my_range_check.json
python code/latency.py --root data --test runs/test --detectors runs/detectors --out results/my_latency.json
python code/aug_timing.py --root data --bank bank --out results/my_aug_timing.json
```

**Weights.** `weights/graft_yolo26n_seed0.pt` and `weights/default_yolo26n_seed0.pt` are YOLO26n trained with GRAFT and with the default augmentation on the cruise training dives and the archive training set, seed 0, weights of the last epoch (test mAP50 23.7 and 18.7). They are the models of Fig. 7.

```python
from ultralytics import YOLO
model = YOLO("weights/graft_yolo26n_seed0.pt")
model.predict("frame.jpg", imgsz=640, conf=0.25, save=True)
```

## Limitations

The cruise experiments covered three cruises to the western Pacific Ocean, and the rare taxa had 32 test boxes. The public tests covered two shallow-water data sets with three scarce classes. When one class is far scarcer than the others, the scarcity sampler spends many pastes on it. In the earlier public test half of all pastes were scallops, and the mAP50 of the transplantation alone on a third test set was 4.4 points below that of the default augmentation with 10% of the DUO training images. The relighting assumes that an animal spans a reflectance range similar to that of the seafloor around it, and on a low-contrast seafloor it can fade an animal almost into the background. The quality rules of the instance bank let some poor masks through, such as brittle stars segmented together with sediment. The photometric step was added after the first test scores were known, and only T4 and T5 come from other cruises. With the same step plain copy-paste came within 1.9 points of GRAFT on the cruise frames, and five seeds could not separate the two. The last check of the labels was also made after the first scores. Counts taken directly from the detections were closer to the annotated counts with GRAFT than with the default augmentation, but their taxon composition was farther from it. Estimates of abundance thus still need the review of the candidates. The review effort was computed from the annotation and not timed with biologists. The speed was measured on a desktop graphics card and not on the computer of a vehicle. A taxon that no archive holds cannot be supplied in this way.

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
