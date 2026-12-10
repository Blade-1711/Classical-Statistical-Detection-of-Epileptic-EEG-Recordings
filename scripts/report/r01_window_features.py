"""
Report analysis 1 - fixed-window (duration-matched) recording features.

Why: epileptic recordings are often long-term (hours) while healthy
recordings are mostly 20-30 min. Whole-recording statistics such as the
90th percentile can therefore partly reflect recording length and
sleep/drowsiness. Here I recompute the same recording-level statistics
using only the same time window for every recording: 1-21 min
(epochs 6..125, i.e. 120 ten-second epochs). Recordings shorter than this
use all epochs from minute 1 onward.

Inputs : derived/epoch_features/<group>/*_features.csv.gz
Outputs: results/report/window_recording_features.csv   (channel-median, 20 features x 8 stats)
         results/report/epoch_channel_median_series.csv.gz (per-epoch channel-median of a few features)

Run from the project root:  python scripts/report/r01_window_features.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "derived" / "epoch_features"
OUT_DIR = ROOT / "results" / "report"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "mean_uV", "variance_uV2", "std_uV", "rms_uV", "skewness", "excess_kurtosis",
    "peak_to_peak_uV", "line_length_uV", "hjorth_mobility", "hjorth_complexity",
    "total_power_0p5_40_uV2", "delta_power_uV2", "delta_relative_power",
    "theta_power_uV2", "theta_relative_power", "alpha_power_uV2", "alpha_relative_power",
    "beta_power_uV2", "beta_relative_power", "spectral_entropy",
]
SERIES_FEATURES = ["theta_power_uV2", "theta_relative_power", "delta_relative_power",
                   "alpha_relative_power", "std_uV"]
FIRST_EPOCH, LAST_EPOCH = 6, 125  # 60 s .. 1260 s


def summarise(v: pd.Series) -> dict:
    return {
        "mean": v.mean(), "std": v.std(ddof=1), "median": v.median(),
        "iqr": v.quantile(.75) - v.quantile(.25), "q90": v.quantile(.90),
        "q95": v.quantile(.95), "min": v.min(), "max": v.max(),
    }


def main():
    rows, series = [], []
    for group in ("healthy", "epileptic"):
        files = sorted((IN_DIR / group).glob("*_features.csv.gz"))
        for i, f in enumerate(files, 1):
            df = pd.read_csv(f, usecols=["recording_id", "epoch_index", "channel"] + FEATURES)
            rec = str(df.recording_id.iloc[0]).replace("_preprocessed", "")
            # per-epoch channel-median series (whole recording)
            med = df.groupby("epoch_index")[SERIES_FEATURES].median().reset_index()
            med.insert(0, "recording_id", rec)
            med.insert(0, "group", group)
            series.append(med)
            w = df[(df.epoch_index >= FIRST_EPOCH) & (df.epoch_index <= LAST_EPOCH)]
            if w.epoch_index.nunique() < 12:  # fall back for very short files
                w = df
            n_ep = w.epoch_index.nunique()
            for feat in FEATURES:
                per_ch = w.groupby("channel")[feat].apply(lambda v: pd.Series(summarise(v.dropna()))).unstack()
                agg = per_ch.median(axis=0).to_dict()   # median across 19 channels
                rows.append({"group": group, "recording_id": rec, "feature": feat,
                             "n_epochs_window": n_ep, **agg})
            print(f"[{group} {i}/{len(files)}] {rec}: {n_ep} window epochs", flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "window_recording_features.csv", index=False)
    pd.concat(series).to_csv(OUT_DIR / "epoch_channel_median_series.csv.gz", index=False,
                             compression="gzip", float_format="%.6g")
    print("done")


if __name__ == "__main__":
    main()
