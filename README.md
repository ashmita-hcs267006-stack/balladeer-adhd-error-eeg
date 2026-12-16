# Scalp rhythms and gaze around attentional errors in children with and without ADHD

[![tests](https://github.com/ashmita-hcs267006-stack/balladeer-adhd-error-eeg/actions/workflows/ci.yml/badge.svg)](https://github.com/ashmita-hcs267006-stack/balladeer-adhd-error-eeg/actions)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

A multimodal analysis of the open **BALLADEER** ADHD dataset (Trujillo et al., 2025; doi:10.21227/nevp-3a70):
do the two kinds of attentional error, **commissions** (pressing when you should not) and **omissions**
(missing a target), go with different brain activity in children with ADHD than in neurotypical (NT) children?

Course project for *ELL8290, MSc Cognitive Science, IIT Delhi* (computational neuroscience).
Full write-up: [`docs/ADHD_attentional_errors_EEG_gaze_BALLADEER_report.pdf`](docs/ADHD_attentional_errors_EEG_gaze_BALLADEER_report.pdf).

## What this project does

| Stream | Data | Analysis |
|---|---|---|
| **Slackline EEG** | 29-channel CGX EEG at 500 Hz + event tags, 41 children (20 ADHD, 21 NT) | Zero-phase filtering, bad-channel rejection, common-average reference, 1-s Hann spectrograms, event-locked band power (delta to high beta, theta/beta ratio) for **commission − hit**, **omission − hit** and **gaze-off hit − hit**, per participant, in three windows around each event |
| **Clock alignment** | No usable hardware trigger in the files | Offset between game clock and EEG clock estimated from central beta desynchronisation on correct presses, scanned from −1.5 to +1.5 s |
| **ERPs** | Fz / Cz / Pz | Baseline-corrected error-minus-hit waveforms, cluster-based permutation tests |
| **Attention Robots gaze** | Eye-tracking grid positions | Gaze entropy, dispersion, shift rate, fixation, relation to commission errors |
| **Attention Robots Emotiv EEG** | 14-channel consumer headset band power | Relative band shares, theta/beta, group tests and Spearman links to errors |
| **Statistics** | | Difference scores (each child is their own control), age-adjusted OLS with HC3 errors, Hedges' *g*, Benjamini–Hochberg FDR within each contrast, Mann–Whitney checks |

### Main findings (from the report; exploratory, *n* = 16–20 per group)

* **Shared by both groups:** central alpha power falls before commission errors (−0.59 dB, FDR *q* = 0.022; ADHD −0.50, NT −0.69).
* **Suggestive, not significant after correction:** a post-error delta response (temporal *g* = −0.94, frontal *g* = −0.83) and a pre-error low-beta difference (*g* = +1.05) differ between groups, but no group effect survives FDR (smallest *q* = 0.195).
* **Attention Robots:** children with ADHD made more commissions (5.47 vs 2.50, *g* = 0.78, age-adjusted *p* = 0.005, *q* = 0.10); lower gaze entropy and lower frontal relative high-beta went with more commissions.
* No error-related negativity cluster was detectable (smallest cluster *p* = 0.098), which the report attributes to low power and ±0.25 s timing uncertainty.

All group findings are presented as **hypotheses for replication**, not results. Limitations (small sample, post-hoc clock alignment, no medication or subtype data, no artefact decomposition) are listed in [`docs/data_preprocessing_and_validity_guide.md`](docs/data_preprocessing_and_validity_guide.md).

## Repository layout

```
src/adhd_errors/
  config.py      all analysis constants (bands, regions, windows, thresholds) in one place
  eeg.py         resampling, filtering, bad channels, CAR, spectrogram, band/region series
  events.py      hit / gaze-off / commission / omission classes, behaviour, event-locking, clock offset
  stats.py       Hedges' g, HC3 OLS, BH-FDR, cluster permutation test, contrast tables
  gaze.py        Attention Robots gaze features
  emotiv.py      Emotiv band-power features
  pipeline.py    end-to-end analysis (Participant -> tables)
  io.py          loaders for the BALLADEER folder layout
  synthetic.py   synthetic cohort with known ground truth (demo + tests)
  plots.py       figures
  run.py         command line interface
x
```

## Install

```bash
git clone https://github.com/ashmita-hcs267006-stack/balladeer-adhd-error-eeg.git
cd balladeer-adhd-error-eeg
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Run

**1. Check the pipeline on synthetic data (no download needed).**

```bash
pytest -q
adhd-errors demo --n-per-group 8        # writes tables + figures to results/demo/
python scripts/run_synthetic_demo.py       # same thing, as a plain script
```

The synthetic cohort plants a known clock offset, a shared pre-commission alpha drop, and no group
effect in the EEG, so you can see the pipeline recover the first two and *not* invent the third.
Its numbers are **not** scientific results.

Demo output (synthetic data, true clock offset 0 s). Left: the clock-alignment scan finds the beta trough centred on the
press. Right: the group map is noise, as planted; no group effect survives FDR.

<img src="docs/figures/synthetic_demo_clock_alignment_scan.png" width="48%"> <img src="docs/figures/synthetic_demo_group_difference_hedges_g.png" width="48%">

**2. Run on the real dataset.** Get BALLADEER from the IEEE DataPort record above (check its terms of use; the
data are not redistributed here), then:

```bash
adhd-errors run --data-root /path/to/BALLADEER --out results/balladeer
# or: python scripts/run_balladeer_analysis.py --data-root /path/to/BALLADEER
```

Outputs (CSV + PNG): `slackline_contrasts.csv` (324 tests with pooled and group *p*, *q* and Hedges' *g*),
`slackline_behaviour.csv`, `clock_offset_scan.csv`, `erp_clusters.csv`, `robots_features.csv`,
`robots_group_tests.csv`, `robots_spearman.csv`, and figures for the timing check, group *g* map, pooled effects and gaze.

## Honest status

* The analysis in the report was run with the authors' original scripts. **This repository is a clean, tested
  re-implementation of the documented methods**; its 29 tests pass and the synthetic demo runs end to end (checked on Python 3.15 with numpy 2.5, scipy 1.18, pandas 3.1;
  CI targets 3.10 and 3.12), but it has **not yet been re-run on the real BALLADEER files**, so numbers it produces may differ
  slightly from the report until it has been.
* `io.py` follows the dataset layout described in the data guide, but the exact CSV column headers inside the real files were
  not available when it was written. Columns are detected heuristically and fail loudly with a clear message; expect to adjust a
  line or two on first contact with the real data.
* The Slackline loader pools levels 1 and 6 as in the report; the Attention Robots game-score and Emotiv loaders are not
  wired into `io.py` yet (the analysis functions accept them; see `Participant`).
* The report mentions MATLAB figure code; the figures here are regenerated in Python instead.

## Cite

See [`CITATION.cff`](CITATION.cff). Dataset: J. Trujillo, R. Ferrer-Cascales, M. A. Teruel, N. Ruiz-Robledillo, J. Sanchis, *et al.*,
"BALLADEER ADHD," IEEE DataPort, 2025, doi:10.21227/nevp-3a70.

## Authors

Ashmita Prasad and Priyanka Tarai, IIT Delhi. Released under the [MIT licence](LICENSE).
