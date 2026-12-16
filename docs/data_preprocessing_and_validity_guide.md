# Data, preprocessing and validity notes

Condensed from the project's internal data guide. The study is **exploratory**: no group difference in EEG survives
multiple-comparison correction, and every claim below should be read that way.

## 1. The dataset

BALLADEER (Generalitat Valenciana project PROMETEO/2021/088; open dataset v1.0, README dated 20 March 2025) holds recordings from
158 participants aged 6-18 who each did up to three game-based activities.

| Diagnosis field (`diagnosed`) | n | Mean age (range) | Male : female |
|---|---|---|---|
| yes (ADHD) | 88 | 11.5 (6-18) | 61 : 27 |
| no (neurotypical) | 50 | 13.7 (6-18) | 28 : 22 |
| undetermined (suspected) | 20 | 12.9 (6-18) | 7 : 13 |

Groups are defined from `diagnosed`, **not** from the metadata `group` field, which disagrees with the diagnosis for 26 people.
The undetermined group is excluded because its label is an expert suspicion, not a diagnosis.

| Activity | Sensors | Used here |
|---|---|---|
| Slackline (levels 1, 6, 11) | CGX 29-channel EEG, 500 Hz, plus an event-tag file | Levels 1 and 6 |
| Attention Robots | Emotiv EPOC X/EPOC+ (14 ch), gaze tracking, game scores | Yes |
| Cognifit | Emotiv, one long recording | No |
| EmbracePlus wristband | EDA, pulse, temperature | Not in the copy of the data used |

## 2. Sample analysed

| | ADHD | NT |
|---|---|---|
| In demographics file | 88 | 50 |
| Slackline EEG + tags processed | 20 | 21 |
| ... with usable Robots gaze file | 18 | 19 |
| ... with Robots game scores | 19 | 20 |
| ... with Robots Emotiv EEG | 15 | 17 |

Participants were age- and sex-matched among those with intact files; Slackline level 11 and the remaining participants were not
processed because each EEG file is about 85 MB.

## 3. Event classes (Slackline)

| Class | Rule | ADHD events | NT events |
|---|---|---|---|
| Hit | pressed, flag correct, `focus` = Target | 552 | 718 |
| Gaze-off hit | pressed, flag correct, `focus` = non_focusable | 257 | 163 |
| Commission | pressed, flag not correct (duplicates removed) | 135 | 165 |
| Omission | not pressed, flag correct | 64 | 84 |

Correctly ignored non-targets are **not logged**, so true error rates (errors per opportunity) cannot be computed. The
"commission rate" is a share of *recorded* events.

## 4. Pipeline (where each step lives)

| Step | Detail | Code |
|---|---|---|
| Resample | Linear interpolation to a regular 500 Hz grid, remove channel mean | `eeg.resample_uniform` |
| Filter | 1-45 Hz 4th-order Butterworth (forward-backward), 50 Hz notch (Q = 30), decimate to 250 Hz | `eeg.preprocess` |
| Bad channels | SD > 3x or < 0.2x the median SD | `eeg.find_bad_channels` |
| Reference | Common average of good channels | `eeg.common_average` |
| Spectrogram | 1-s Hann window, 0.25-s step, 1-40 Hz, dB re session mean | `eeg.spectrogram`, `eeg.to_db_relative` |
| Artefacts | 1-s frames with any good channel > 150 uV excluded | `eeg.spectrogram` |
| Bands | delta 1-4, theta 4-8, alpha 8-13, low beta 13-20, high beta 20-30 Hz; TBR = theta - low beta (dB) | `config.BANDS` |
| Regions | frontal, central, parietal, occipital, temporal, frontopolar (ocular marker) | `config.REGIONS` |
| Event maps | -4 to +4 s; windows before (-3..-1), around (-1..+1), after (+1..+3); >= 3 valid bins | `events.lock_maps`, `events.window_means` |
| Clock offset | Scan -1.5..+1.5 s in 0.25 s steps; pick the shift that centres the central beta trough on correct presses | `events.choose_offset` |
| ERPs | Fz/Cz/Pz, 20 Hz low-pass, baseline -1.0..-0.5 s, reject > 60 uV, cluster permutation | `pipeline.erp_difference`, `stats.cluster_permutation_test` |
| Gaze | Entropy, dispersion, shifts/min, median fixation, big-jump share | `gaze.gaze_features` |
| Emotiv | Median log10 band power per region, relative shares, TBR, vendor metrics | `emotiv.emotiv_features` |

## 5. Statistics

* **Difference scores.** Every EEG effect is *class minus hit* within a participant, so each child controls for their own power level,
  drift and electrode quality, and events from one child are not treated as independent.
* **Group difference.** OLS of the difference score on group and age with HC3 robust errors; effect size Hedges' *g* (ADHD - NT).
* **Shared effect.** One-sample *t*-test of the difference scores against zero across all children with both classes.
* **Multiple tests.** 6 regions x 6 measures x 3 windows = 108 tests per contrast, 324 in total; Benjamini-Hochberg FDR within each
  contrast, separately for pooled and group tests. Expect about 16 nominal *p* < 0.05 by chance; the report found 22 in the group
  comparisons and none survived correction.
* **Power.** With about 19 per group, the smallest group effect detectable with 80% power (uncorrected) is *g* of about 0.9, so
  null group results are **not** evidence of no difference.

## 6. Validity threats and assumptions

1. **Event timing is the weakest link.** There is no usable trigger, so EEG time = game time + a fitted offset (0.0 s chosen), with
   about +/-0.25 s resolution. The criterion uses only correct presses pooled over groups, so it cannot favour either group, but
   it makes the offset a fitted quantity.
2. **Small samples**: 16-20 children per group, a median of a few errors each.
3. **Confounds not controlled**: medication, ADHD subtype, severity, comorbidity, sleep and time of day were not recorded; age was
   adjusted, sex and recording date overlap were not.
4. **Artefacts**: no ICA; on average 25% of frames were flagged. Frontopolar channels are used only as an ocular marker. Delta/theta
   effects after errors cannot be separated from eye movement away from the frontopolar sites.
5. **High-beta from a consumer headset** is dominated by muscle above ~20 Hz.
6. **Theta/beta ratio** uses fixed bands and is not corrected for the aperiodic 1/f component.
7. **Gaze rows exist only while gaze is on a robot**, so gaze features depend on where robots appear.
8. **Data format assumptions in `io.py`** (see README): CSV headers were not verified against the raw files.

## 7. Glossary (short)

*Commission*: responding when one should not. *Omission*: failing to respond when one should. *ERD*: fall in alpha/beta power around a
movement. *TBR*: theta/beta power ratio, here a dB difference. *ERP*: time-locked average voltage. *Hedges' g*: small-sample corrected
standardised mean difference. *FDR / q-value*: expected share of false positives among reported effects.
