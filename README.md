# Classical Statistical Detection of Epileptic EEG Recordings

Likelihood-ratio tests, held-out validation and confound analysis on whole EEG recordings.
EE-531 Estimation and Detection Theory course project, IIT Mandi (Vikrant Singh, B24296).

> **Scope.** The detector decides whether a *whole recording* belongs to the healthy or the
> epileptic group. It does not detect or localise seizures. It uses only classical estimation
> and detection theory: maximum-likelihood PDFs and likelihood-ratio tests. No machine-learning
> classifier is involved. It is a study of detection theory on real data, **not a clinical tool**.

📄 **Full report:** [`report/final_report.pdf`](report/final_report.pdf) (LaTeX source in `report/final_report.tex`)

---

## Main results

Dataset: 199 usable recordings (99 healthy, 100 epileptic), 19 channels, 178,059 ten-second epochs.

Final detector: **90th percentile of theta-band (4–8 Hz) power** with a Bayesian minimum-risk
likelihood-ratio threshold (C_FP = 0.5, C_FN = 1, equal priors, η = 0.5).

| Evaluation | AUC | P_D | P_FA |
|---|---:|---:|---:|
| In-sample (PDFs fitted on all 199 recordings) | 0.768 (95% CI 0.70–0.83) | 0.71 | 0.27 |
| Held-out, 20 × 5-fold CV, statistic fixed | **0.756** (0.739–0.767) | 0.70 | 0.29 |
| Held-out, statistic also chosen inside each training fold (nested) | **0.748** (0.724–0.764) | 0.70 | 0.33 |
| Held-out, Neyman–Pearson threshold (α = 0.10) | 0.756 | 0.48 | 0.11 |
| Held-out, 125 Hz recordings only + same 1–21 min window for everyone | 0.710 (0.701–0.718) | – | – |

Main findings:
- 111 of 160 recording-level statistics differ between the groups (Mann–Whitney, BH-FDR q < 0.05). Most of them are near-copies of signal amplitude or power, so they are not 111 independent findings.
- The most stable difference is **higher slow-wave (theta/delta) power** in the epileptic group.
- Both class PDFs of theta-power q90 are lognormal, and the epileptic one is much wider. The log-LR is therefore quadratic in ln T, and the decision region is **two-sided**: decide H1 if T < 3.4 or T > 13.6 µV².
- Two confounds appear in the data. Sampling rate (equipment) differs between the groups, and many epileptic files are long-term recordings. Removing both lowers the held-out AUC by about 0.05 but does not remove the effect.

The report keeps all original outputs of the pipeline: the five minimum-BIC PDF plots, the ROC
gallery of the 16 selected detector configurations, the final-detector ROC, the fit table with
AIC/BIC and the top-10 table of the full R2 run. It adds the held-out and confound analyses on top of them.

<p align="center">
  <img src="figures/fig_roc_cv.png" width="45%"> <img src="figures/fig_final_pdf_lr.png" width="52%">
</p>

---

## Repository structure

```text
├── README.md
├── requirements.txt
├── config.py                  # paths, the 19 standard channels, channel-name normalisation
├── report/
│   ├── final_report.pdf       # full research report
│   ├── final_report.tex
│   └── figures/               # vector figures used in the report
│       └── original/          # original pipeline outputs: 5 fitted-PDF plots, 16 candidate ROCs, final ROC
├── figures/                   # PNG versions of the report figures
├── scripts/
│   ├── audit*.py, annotation*.py, common_channels_list.py   # dataset audit
│   ├── preprocess_v2.py       # 19 ch, 50 Hz notch, 0.5–40 Hz band-pass, CAR, 125 Hz
│   ├── epoch.py               # 10 s epochs + quality flags
│   ├── validate_epochs.py     # structural checks of every epoch file
│   ├── extract_features.py    # 20 features per epoch and channel
│   ├── investigate_extremes.py, audit_features.py, eda_phase1_full_eps.py  # quality / EDA
│   ├── aggregate_features.py  # 8 epoch statistics per channel and feature
│   ├── pdf_estimation.py      # ML fits, AIC/BIC, KS distances, PDF plots
│   ├── detector_analysis.py   # simple and minimum-risk LR detectors, ROC
│   └── report/
│       ├── r01_window_features.py      # fixed 1–21 min window (duration-matched) statistics
│       ├── r02_signal_figures.py       # raw vs preprocessed traces, filter response, PSD
│       ├── r03_statistics_detection.py # group tests, cross-validation, Neyman–Pearson, confounds
│       └── style.py
└── results/                   # curated, small, de-identified outputs
    ├── pipeline_summaries/    # preprocessing settings, validation and feature summaries
    ├── pdf_estimation/        # fit comparison (AIC/BIC), selected families, KS distances
    ├── detector_runs/R1..R5/  # metrics, models and configuration of the five prior-cost runs
    └── report/                # CV summary, group comparisons, all numbers quoted in the report
```

## Reproducing the analysis

### 1. Environment

```bash
conda create -n eeg_project python=3.10
conda activate eeg_project
pip install -r requirements.txt
```

### 2. Data

The raw EDF recordings are **not included**: they are clinical data and are not mine to redistribute.
Place them as

```text
data/raw/healthy/*.edf
data/raw/epileptic/*.edf
```

or point the `EEG_RAW_DIR` environment variable to a folder with `healthy/` and `epileptic/` sub-folders.
The derived files are large (about 16 GB of preprocessed FIF and 16 GB of epochs), so check your free disk space first.

### 3. Run the pipeline (from the repository root)

```bash
python scripts/preprocess_v2.py
python scripts/epoch.py
python scripts/validate_epochs.py
python scripts/extract_features.py
python scripts/aggregate_features.py
python scripts/pdf_estimation.py
python scripts/detector_analysis.py        # set C_FP, C_FN, P_H0, P_H1 at the top for runs R1–R5

# analyses and figures added for the report
python scripts/report/r01_window_features.py
python scripts/report/r02_signal_figures.py
python scripts/report/r03_statistics_detection.py
```

Each stage reads the output of the previous one. `detector_analysis.py` creates a new
time-stamped folder in each run, so earlier runs are kept. The minimum-risk threshold is

$$\eta_{\text{risk}} = \frac{C_{FP}\,P(H_0)}{C_{FN}\,P(H_1)}.$$

| Run | C_FP | C_FN | P(H0) | P(H1) | η_risk |
|---|---:|---:|---:|---:|---:|
| R1 | 0.75 | 1 | 0.9 | 0.1 | 6.75 |
| R2 | 0.50 | 1 | 0.5 | 0.5 | 0.50 |
| R3 | 0.50 | 1 | 0.9 | 0.1 | 4.50 |
| R4 | 0.90 | 1 | 0.9 | 0.1 | 8.10 |
| R5 | 0.90 | 1 | 0.5 | 0.5 | 0.90 |

Random seeds: 2026 (cross-validation splits) and 1 (bootstrap).

## Method in one paragraph

Every recording is reduced to the 19 common 10–20 channels and filtered (50 Hz notch, 0.5–40 Hz
zero-phase FIR). It is then re-referenced to the common average, resampled to 125 Hz and cut into
non-overlapping 10 s epochs. For each epoch and channel I compute 20 features: amplitude
statistics, line length, Hjorth parameters, Welch band powers, relative band powers and spectral
entropy. Each recording becomes one number per feature–statistic pair: an epoch statistic (e.g.
the 90th percentile) per channel, followed by the median over the 19 channels. The healthy and
epileptic PDFs of that number are fitted separately by maximum likelihood, with the family chosen
by BIC. A recording is called epileptic when Λ(t) = f₁(t)/f₀(t) exceeds a threshold η. η is set by
the simple LR rule (η = 1), by Bayes minimum risk, or by Neyman–Pearson (P_FA ≤ 0.10).

## Limitations

The study uses one centre, 199 recordings and no external test set. Age, medication and
sleep–wake state are not controlled. The best features are absolute power, which also depends on
the equipment. High-amplitude epochs were flagged but not removed. All of this is discussed in
Section 12 of the report.

## References (selection)

1. H. L. Van Trees, *Detection, Estimation, and Modulation Theory, Part I*. Wiley, 1968.
2. S. M. Kay, *Fundamentals of Statistical Signal Processing, Vol. II: Detection Theory*. Prentice Hall, 1998.
3. J. Neyman and E. S. Pearson, "On the problem of the most efficient tests of statistical hypotheses," *Phil. Trans. R. Soc. A*, 231, 1933.
4. P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra," *IEEE Trans. Audio Electroacoust.*, 15(2), 1967.
5. B. Hjorth, "EEG analysis based on time domain properties," *Electroencephalogr. Clin. Neurophysiol.*, 29(3), 1970.
6. Y. Benjamini and Y. Hochberg, "Controlling the false discovery rate," *J. R. Stat. Soc. B*, 57(1), 1995.
7. A. Gramfort et al., "MEG and EEG data analysis with MNE-Python," *Front. Neurosci.*, 7, 267, 2013.
