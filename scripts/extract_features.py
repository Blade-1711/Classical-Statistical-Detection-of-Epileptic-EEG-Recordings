"""
Epoch-wise EEG statistical feature extraction.

Input:
    derived/07_epochs/<group>/*-epo.fif

Output:
    derived/epoch_features/<group>/*_features.csv.gz
    results/feature_extraction_log.csv
    results/feature_extraction_summary.txt

Run from the project root:
    python scripts\extract_features.py

Each output row represents one epoch-channel pair.
All amplitude features are calculated in microvolts (uV).
Power features are in uV^2; PSD is in uV^2/Hz.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch
from scipy.stats import kurtosis, skew


# ---------------------------------------------------------------------
# Project paths and configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import PROJECT_DIR, STAGE_DIRS, REPORT_DIR, GROUPS  # noqa: E402


EPOCH_DIR = STAGE_DIRS["epochs"]
OUTPUT_DIR = PROJECT_DIR / "derived" / "epoch_features"
LOG_PATH = REPORT_DIR / "feature_extraction_log.csv"
SUMMARY_PATH = REPORT_DIR / "feature_extraction_summary.txt"

EXPECTED_SFREQ = 125.0
EXPECTED_CHANNELS = 19
EXPECTED_EPOCH_SAMPLES = 1250
EPOCH_DURATION = 10.0

# Welch PSD settings
WELCH_SEGMENT_SECONDS = 4.0
WELCH_OVERLAP_FRACTION = 0.50

# Frequency bands in Hz
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
TOTAL_POWER_BAND = (0.5, 40.0)

# Numerical protection for ratios and entropy
EPS = np.finfo(float).eps

# If True, skip a recording if its compressed feature file already exists.
RESUME = True


# ---------------------------------------------------------------------
# Feature calculations
# ---------------------------------------------------------------------

def calculate_psd(signal_uv: np.ndarray, sfreq: float):
    """Estimate PSD using Welch's method."""
    nperseg = min(
        int(round(WELCH_SEGMENT_SECONDS * sfreq)),
        len(signal_uv),
    )
    noverlap = int(round(nperseg * WELCH_OVERLAP_FRACTION))

    frequencies, psd = welch(
        signal_uv,
        fs=sfreq,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )
    return frequencies, psd


def integrate_band_power(
    frequencies: np.ndarray,
    psd: np.ndarray,
    low: float,
    high: float,
) -> float:
    """Integrate PSD over a frequency band."""
    mask = (frequencies >= low) & (frequencies <= high)

    if np.count_nonzero(mask) < 2:
        return np.nan

    return float(trapezoid(psd[mask], frequencies[mask]))


def calculate_channel_features(
    signal_volts: np.ndarray,
    sfreq: float,
) -> dict:
    """
    Calculate features for one channel in one epoch.

    Input signal is in volts, as stored by MNE.
    Amplitude features are converted to microvolts.
    """
    x = np.asarray(signal_volts, dtype=np.float64) * 1e6

    if x.ndim != 1:
        raise ValueError("Expected a one-dimensional channel signal.")

    if not np.all(np.isfinite(x)):
        raise ValueError("Signal contains NaN or infinite values.")

    n = len(x)
    if n < 3:
        raise ValueError("Not enough samples for feature calculation.")

    mean_value = float(np.mean(x))
    variance = float(np.var(x, ddof=0))
    std_value = float(np.sqrt(variance))
    rms_value = float(np.sqrt(np.mean(x ** 2)))
    ptp_value = float(np.ptp(x))
    line_length = float(np.sum(np.abs(np.diff(x))))

    # Skewness and excess kurtosis are undefined for a constant signal.
    if variance <= EPS:
        skewness = np.nan
        excess_kurtosis = np.nan
    else:
        skewness = float(skew(x, bias=False))
        excess_kurtosis = float(kurtosis(x, fisher=True, bias=False))

    # Hjorth parameters using the first derivative.
    # Multiplication by sfreq converts sample differences to change/second.
    dx = np.diff(x) * sfreq
    var_dx = float(np.var(dx, ddof=0))

    if variance <= EPS:
        mobility = np.nan
        complexity = np.nan
    else:
        mobility = float(np.sqrt(var_dx / variance))

        if var_dx <= EPS or len(dx) < 3:
            complexity = np.nan
        else:
            ddx = np.diff(dx) * sfreq
            var_ddx = float(np.var(ddx, ddof=0))
            mobility_derivative = np.sqrt(var_ddx / var_dx)
            complexity = float(mobility_derivative / mobility)

    # Frequency-domain features.
    frequencies, psd = calculate_psd(x, sfreq)

    total_low, total_high = TOTAL_POWER_BAND
    total_power = integrate_band_power(
        frequencies, psd, total_low, total_high
    )

    features = {
        "mean_uV": mean_value,
        "variance_uV2": variance,
        "std_uV": std_value,
        "rms_uV": rms_value,
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "peak_to_peak_uV": ptp_value,
        "line_length_uV": line_length,
        "hjorth_mobility": mobility,
        "hjorth_complexity": complexity,
        "total_power_0p5_40_uV2": total_power,
    }

    band_powers = {}
    for band_name, (low, high) in BANDS.items():
        power = integrate_band_power(frequencies, psd, low, high)
        band_powers[band_name] = power
        features[f"{band_name}_power_uV2"] = power

        if np.isfinite(total_power) and total_power > EPS:
            features[f"{band_name}_relative_power"] = float(power / total_power)
        else:
            features[f"{band_name}_relative_power"] = np.nan

    # Normalized spectral entropy over 0.5-40 Hz.
    entropy_mask = (
        (frequencies >= TOTAL_POWER_BAND[0])
        & (frequencies <= TOTAL_POWER_BAND[1])
    )
    selected_psd = psd[entropy_mask]

    if len(selected_psd) > 1 and np.sum(selected_psd) > EPS:
        probabilities = selected_psd / np.sum(selected_psd)
        probabilities = probabilities[probabilities > 0]
        entropy = -np.sum(probabilities * np.log(probabilities))
        normalized_entropy = entropy / np.log(len(selected_psd))
        features["spectral_entropy"] = float(normalized_entropy)
    else:
        features["spectral_entropy"] = np.nan

    return features


# ---------------------------------------------------------------------
# Recording processing
# ---------------------------------------------------------------------

def find_recording_id(epoch_path: Path) -> str:
    suffix = "-epo.fif"
    name = epoch_path.name
    if name.endswith(suffix):
        return name[:-len(suffix)]
    return epoch_path.stem


def process_recording(group: str, epoch_path: Path) -> dict:
    recording_id = find_recording_id(epoch_path)

    group_output_dir = OUTPUT_DIR / group
    group_output_dir.mkdir(parents=True, exist_ok=True)

    output_path = group_output_dir / f"{recording_id}_features.csv.gz"

    if RESUME and output_path.exists():
        return {
            "group": group,
            "recording_id": recording_id,
            "status": "SKIPPED_EXISTING",
            "n_epochs": np.nan,
            "n_channels": np.nan,
            "n_rows": np.nan,
            "output": str(output_path),
            "error": "",
        }

    epochs = None
    try:
        epochs = mne.read_epochs(
            str(epoch_path),
            preload=False,
            verbose="ERROR",
        )

        sfreq = float(epochs.info["sfreq"])
        n_channels = len(epochs.ch_names)
        n_epochs = len(epochs.events)

        if not np.isclose(sfreq, EXPECTED_SFREQ):
            raise ValueError(
                f"Expected {EXPECTED_SFREQ} Hz, found {sfreq} Hz."
            )

        if n_channels != EXPECTED_CHANNELS:
            raise ValueError(
                f"Expected {EXPECTED_CHANNELS} channels, found {n_channels}."
            )

        if epochs.get_data(item=0, copy=True, verbose="ERROR").shape[-1] != EXPECTED_EPOCH_SAMPLES:
            raise ValueError(
                f"Expected {EXPECTED_EPOCH_SAMPLES} samples per epoch."
            )

        rows = []

        for epoch_index in range(n_epochs):
            epoch_data = epochs.get_data(
                item=epoch_index,
                copy=True,
                verbose="ERROR",
            )

            # MNE returns (1, channels, samples) for a single indexed epoch.
            if epoch_data.ndim == 3:
                epoch_data = epoch_data[0]

            if epoch_data.shape != (n_channels, EXPECTED_EPOCH_SAMPLES):
                raise ValueError(
                    f"Unexpected epoch shape at index {epoch_index}: "
                    f"{epoch_data.shape}"
                )

            start_time = epoch_index * EPOCH_DURATION
            end_time = start_time + EPOCH_DURATION

            for channel_index, channel_name in enumerate(epochs.ch_names):
                feature_values = calculate_channel_features(
                    epoch_data[channel_index],
                    sfreq,
                )

                row = {
                    "group": group,
                    "recording_id": recording_id,
                    "epoch_index": epoch_index,
                    "epoch_start_s": start_time,
                    "epoch_end_s": end_time,
                    "channel": channel_name,
                }
                row.update(feature_values)
                rows.append(row)

        feature_df = pd.DataFrame(rows)

        # Save to a temporary file first, then replace the final output.
        temporary_path = output_path.with_name(output_path.name + ".tmp")
        feature_df.to_csv(
            temporary_path,
            index=False,
            compression="gzip",
            float_format="%.10g",
        )
        temporary_path.replace(output_path)

        return {
            "group": group,
            "recording_id": recording_id,
            "status": "SUCCESS",
            "n_epochs": n_epochs,
            "n_channels": n_channels,
            "n_rows": len(feature_df),
            "output": str(output_path),
            "error": "",
        }

    except Exception as exc:
        return {
            "group": group,
            "recording_id": recording_id,
            "status": "FAILED",
            "n_epochs": np.nan,
            "n_channels": np.nan,
            "n_rows": np.nan,
            "output": str(output_path),
            "error": f"{type(exc).__name__}: {exc}",
        }

    finally:
        if epochs is not None:
            try:
                epochs.close()
            except Exception:
                pass


# ---------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print("=" * 72)
    print("EEG EPOCH-WISE FEATURE EXTRACTION")
    print("=" * 72)
    print(f"Input directory : {EPOCH_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Sampling rate   : {EXPECTED_SFREQ} Hz")
    print(f"Epoch duration  : {EPOCH_DURATION} seconds")
    print(f"Channels        : {EXPECTED_CHANNELS}")
    print("Output format   : One compressed CSV per recording")
    print("=" * 72)

    for group in GROUPS:
        group_dir = EPOCH_DIR / group

        if not group_dir.exists():
            print(f"\nWARNING: Missing group directory: {group_dir}")
            continue

        epoch_files = sorted(group_dir.glob("*-epo.fif"))

        print(f"\nGroup: {group} | Files found: {len(epoch_files)}")
        print("-" * 72)

        for file_index, epoch_path in enumerate(epoch_files, start=1):
            print(
                f"[{file_index}/{len(epoch_files)}] "
                f"{epoch_path.name}",
                end=" ... ",
                flush=True,
            )

            result = process_recording(group, epoch_path)
            results.append(result)

            if result["status"] == "SUCCESS":
                print(
                    f"SUCCESS | {result['n_epochs']} epochs | "
                    f"{result['n_rows']} channel-epoch rows"
                )
            else:
                print(result["status"])
                if result["error"]:
                    print(f"    {result['error']}")

            # Persist progress after every recording.
            pd.DataFrame(results).to_csv(LOG_PATH, index=False)

    results_df = pd.DataFrame(results)
    results_df.to_csv(LOG_PATH, index=False)

    success_count = int((results_df["status"] == "SUCCESS").sum()) if len(results_df) else 0
    skipped_count = int((results_df["status"] == "SKIPPED_EXISTING").sum()) if len(results_df) else 0
    failed_count = int((results_df["status"] == "FAILED").sum()) if len(results_df) else 0

    successful_rows = results_df[
        results_df["status"].isin(["SUCCESS", "SKIPPED_EXISTING"])
    ] if len(results_df) else pd.DataFrame()

    total_epochs = (
        int(results_df.loc[results_df["status"] == "SUCCESS", "n_epochs"].sum())
        if success_count else 0
    )
    total_rows = (
        int(results_df.loc[results_df["status"] == "SUCCESS", "n_rows"].sum())
        if success_count else 0
    )

    summary_lines = [
        "EEG FEATURE EXTRACTION SUMMARY",
        "=" * 60,
        f"Recordings processed successfully in this run: {success_count}",
        f"Existing outputs skipped: {skipped_count}",
        f"Failed recordings: {failed_count}",
        f"Epochs processed in this run: {total_epochs}",
        f"Epoch-channel rows generated in this run: {total_rows}",
        "",
        "Feature output:",
        str(OUTPUT_DIR),
        "",
        "Log:",
        str(LOG_PATH),
        "",
        "Note: SKIPPED_EXISTING means the output file already existed;",
        "it was not re-opened or re-validated by this script.",
    ]

    if failed_count:
        summary_lines.extend(["", "FAILED RECORDINGS:"])
        for _, row in results_df[results_df["status"] == "FAILED"].iterrows():
            summary_lines.append(
                f"- {row['group']} / {row['recording_id']}: {row['error']}"
            )

    SUMMARY_PATH.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n" + "=" * 72)
    print("FEATURE EXTRACTION SUMMARY")
    print("=" * 72)
    print(f"Successful this run : {success_count}")
    print(f"Skipped existing    : {skipped_count}")
    print(f"Failed              : {failed_count}")
    print(f"Epochs processed    : {total_epochs}")
    print(f"Epoch-channel rows  : {total_rows}")
    print(f"\nLog: {LOG_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print("\nFeature extraction run completed.")


if __name__ == "__main__":
    main()
