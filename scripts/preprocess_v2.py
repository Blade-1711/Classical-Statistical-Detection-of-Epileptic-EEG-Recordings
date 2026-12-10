
import gc
import json
import traceback
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import mne

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from config import RAW_DIR, REPORT_DIR, GROUPS, load_19_channels


# ============================================================
# 1. GENERAL CONFIGURATION
# ============================================================

warnings.filterwarnings("ignore", category=RuntimeWarning)
mne.set_log_level("WARNING")

TARGET_SF = 125
NOTCH_BASE = 50
L_FREQ = 0.5
H_FREQ = 40.0
MIN_DURATION = 120

#PROJECT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_DIR / "derived" / "full_preprocessed"
TEMP_DIR = PROJECT_DIR / "derived" / "temp_memmap"

LOG_FILE = REPORT_DIR / "full_preprocessing_log.csv"
SETTINGS_FILE = REPORT_DIR / "full_preprocessing_settings.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SAVE PROCESSING SETTINGS
# ============================================================

SETTINGS = {
    "target_sampling_rate": TARGET_SF,
    "notch_frequency_base": NOTCH_BASE,
    "bandpass_low": L_FREQ,
    "bandpass_high": H_FREQ,
    "minimum_duration_seconds": MIN_DURATION,
    "number_of_channels": 19,
    "reference": "Common Average Reference",
    "cropping": False,
    "output_format": "single precision FIF",
    "annotations_preserved": True,
    "processing_date": datetime.now().isoformat(
        timespec="seconds"
    ),
}

with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
    json.dump(SETTINGS, f, indent=4)


# ============================================================
# 3. LOGGING
# ============================================================

LOG_COLUMNS = [
    "group",
    "file",
    "status",
    "original_sampling_rate",
    "output_sampling_rate",
    "original_duration_s",
    "output_duration_s",
    "original_annotations",
    "output_annotations",
    "flat_channel_candidates",
    "output_path",
    "error",
    "processed_at",
]


def load_log():

    if LOG_FILE.exists():

        df = pd.read_csv(LOG_FILE)

        for col in LOG_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan

        return df[LOG_COLUMNS]

    return pd.DataFrame(columns=LOG_COLUMNS)


log_df = load_log()


def update_log(row):

    global log_df

    log_df = log_df[
        ~(
            (log_df["group"] == row["group"])
            & (log_df["file"] == row["file"])
        )
    ]

    log_df = pd.concat(
        [log_df, pd.DataFrame([row])],
        ignore_index=True,
    )

    log_df.to_csv(LOG_FILE, index=False)


# ============================================================
# 4. FILE MANAGEMENT
# ============================================================

def get_output_path(group, filename):

    stem = Path(filename).stem

    return (
        OUTPUT_DIR
        / group
        / f"{stem}_preprocessed_raw.fif"
    )


def already_processed(group, filename):

    output_path = get_output_path(group, filename)

    previous = log_df[
        (log_df["group"] == group)
        & (log_df["file"] == filename)
    ]

    if previous.empty:
        return False

    status = previous.iloc[-1]["status"]

    if status == "SUCCESS" and output_path.exists():
        return True

    # Short recordings are intentionally excluded.
    if status == "SKIPPED_SHORT":
        return True

    return False


# ============================================================
# 5. CHUNK-WISE FLAT CHANNEL DETECTION
# ============================================================

def find_flat_channels(raw, threshold_uv=0.5):

    """
    Calculate channel standard deviation in chunks.

    This avoids loading another complete copy of a long
    recording into RAM.

    threshold_uv is expressed in microvolts.
    """

    n_channels = len(raw.ch_names)
    n_samples = raw.n_times

    chunk_size = int(raw.info["sfreq"] * 60)

    channel_sum = np.zeros(n_channels, dtype=np.float64)
    channel_sum_sq = np.zeros(n_channels, dtype=np.float64)

    total_samples = 0

    for start in range(0, n_samples, chunk_size):

        stop = min(start + chunk_size, n_samples)

        data = raw.get_data(
            start=start,
            stop=stop,
        )

        channel_sum += np.sum(data, axis=1)
        channel_sum_sq += np.sum(data ** 2, axis=1)

        total_samples += data.shape[1]

        del data

    mean = channel_sum / total_samples

    variance = (
        channel_sum_sq / total_samples
        - mean ** 2
    )

    std_uv = np.sqrt(
        np.maximum(variance, 0)
    ) * 1e6

    flat_channels = [
        ch
        for ch, std in zip(raw.ch_names, std_uv)
        if std < threshold_uv
    ]

    return flat_channels


# ============================================================
# 6. PROCESS ONE RECORDING
# ============================================================

def process_recording(group, filename):

    source_path = RAW_DIR / group / filename
    output_path = get_output_path(group, filename)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    memmap_path = (
        TEMP_DIR
        / f"{group}_{Path(filename).stem}_temp.dat"
    )

    row = {
        "group": group,
        "file": filename,
        "status": "STARTED",
        "original_sampling_rate": np.nan,
        "output_sampling_rate": np.nan,
        "original_duration_s": np.nan,
        "output_duration_s": np.nan,
        "original_annotations": np.nan,
        "output_annotations": np.nan,
        "flat_channel_candidates": "",
        "output_path": str(output_path),
        "error": "",
        "processed_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    raw = None
    check_raw = None

    try:

        print("\n" + "-" * 65)
        print(f"Processing: {group}/{filename}")
        print("-" * 65)

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        # Remove incomplete output from a previous failed attempt.
        if output_path.exists():
            output_path.unlink()

        if memmap_path.exists():
            memmap_path.unlink()

        # ----------------------------------------------------
        # STEP 1: LOAD COMMON 19 CHANNELS
        # ----------------------------------------------------

        raw = load_19_channels(
            str(source_path),
            preload=str(memmap_path),
        )

        original_sf = float(raw.info["sfreq"])
        original_duration = float(raw.times[-1])
        original_annotations = len(raw.annotations)

        row["original_sampling_rate"] = original_sf
        row["original_duration_s"] = original_duration
        row["original_annotations"] = original_annotations

        print(f"Sampling rate: {original_sf:g} Hz")
        print(f"Duration: {original_duration:.2f} seconds")
        print(f"Channels: {len(raw.ch_names)}")
        print(f"Annotations: {original_annotations}")

        if len(raw.ch_names) != 19:
            raise ValueError(
                f"Expected 19 channels, got {len(raw.ch_names)}"
            )

        # ----------------------------------------------------
        # STEP 2: CHECK RECORDING DURATION
        # ----------------------------------------------------

        if original_duration < MIN_DURATION:

            row["status"] = "SKIPPED_SHORT"
            row["error"] = (
                f"Duration below {MIN_DURATION} seconds"
            )

            print("SKIPPED: recording is too short.")
            return

        # ----------------------------------------------------
        # STEP 3: CHECK FILTERING LIMITS
        # ----------------------------------------------------

        if original_sf <= 2 * H_FREQ:
            raise ValueError(
                "Sampling rate is insufficient for "
                "the selected bandpass filter."
            )

        # ----------------------------------------------------
        # STEP 4: SET EEG MONTAGE
        # ----------------------------------------------------

        raw.set_montage(
            "standard_1020",
            on_missing="raise",
        )

        # ----------------------------------------------------
        # STEP 5: NOTCH FILTER
        # ----------------------------------------------------

        notch_freqs = np.arange(
            NOTCH_BASE,
            original_sf / 2,
            NOTCH_BASE,
        )

        if len(notch_freqs) > 0:

            print(f"Notch frequencies: {notch_freqs}")

            raw.notch_filter(
                freqs=notch_freqs,
                picks="eeg",
                verbose=False,
            )

        # ----------------------------------------------------
        # STEP 6: BANDPASS FILTER
        # ----------------------------------------------------

        print(
            f"Bandpass filtering: {L_FREQ}-{H_FREQ} Hz"
        )

        raw.filter(
            l_freq=L_FREQ,
            h_freq=H_FREQ,
            picks="eeg",
            verbose=False,
        )

        # ----------------------------------------------------
        # STEP 7: DETECT FLAT CHANNELS
        # ----------------------------------------------------

        flat_channels = find_flat_channels(raw)

        row["flat_channel_candidates"] = ";".join(
            flat_channels
        )

        if flat_channels:
            print(
                "WARNING: Flat channel candidates:",
                flat_channels,
            )
        else:
            print("Flat channel check: passed")

        # No automatic interpolation is performed here.
        # Suspicious channels are recorded for later review.

        # ----------------------------------------------------
        # STEP 8: COMMON AVERAGE REFERENCE
        # ----------------------------------------------------

        print("Applying common average reference")

        raw.set_eeg_reference(
            ref_channels="average",
            projection=False,
            verbose=False,
        )

        # ----------------------------------------------------
        # STEP 9: RESAMPLE
        # ----------------------------------------------------

        print(f"Resampling to {TARGET_SF} Hz")

        raw.resample(
            TARGET_SF,
            npad="auto",
            verbose=False,
        )

        # ----------------------------------------------------
        # STEP 10: SAVE FINAL RECORDING
        # ----------------------------------------------------

        print("Saving preprocessed recording")

        raw.save(
            str(output_path),
            overwrite=True,
            fmt="single",
            verbose=False,
        )

        # ----------------------------------------------------
        # STEP 11: REOPEN AND VALIDATE
        # ----------------------------------------------------

        print("Validating saved recording")

        check_raw = mne.io.read_raw_fif(
            str(output_path),
            preload=False,
            verbose=False,
        )

        output_sf = float(check_raw.info["sfreq"])
        output_duration = float(check_raw.times[-1])
        output_annotations = len(check_raw.annotations)

        if len(check_raw.ch_names) != 19:
            raise ValueError(
                "Output channel count is not 19."
            )

        if not np.isclose(output_sf, TARGET_SF):
            raise ValueError(
                f"Expected {TARGET_SF} Hz, got {output_sf} Hz."
            )

        if abs(output_duration - original_duration) > 0.1:
            raise ValueError(
                "Unexpected duration difference: "
                f"{original_duration:.3f} -> "
                f"{output_duration:.3f} seconds"
            )

        if output_annotations != original_annotations:
            raise ValueError(
                "Annotation count mismatch: "
                f"{original_annotations} -> "
                f"{output_annotations}"
            )

        row["output_sampling_rate"] = output_sf
        row["output_duration_s"] = output_duration
        row["output_annotations"] = output_annotations
        row["status"] = "SUCCESS"

        print("\nSUCCESS")
        print(f"Output sampling rate: {output_sf:g} Hz")
        print(f"Output duration: {output_duration:.2f} seconds")
        print(f"Output annotations: {output_annotations}")

    except Exception as exc:

        row["status"] = "FAILED"
        row["error"] = str(exc)

        print(f"\nFAILED: {exc}")
        traceback.print_exc()

        # Delete incomplete output, never the original EDF.
        if output_path.exists():
            output_path.unlink()

    finally:

        if check_raw is not None:
            check_raw.close()
            del check_raw

        if raw is not None:
            raw.close()
            del raw

        gc.collect()

        # Remove temporary memmap after closing the Raw object.
        if memmap_path.exists():

            try:
                memmap_path.unlink()

            except PermissionError:

                print(
                    "WARNING: Could not remove temporary memmap. "
                    "It can be deleted after Python exits."
                )

        row["processed_at"] = datetime.now().isoformat(
            timespec="seconds"
        )

        update_log(row)


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    total_files = 0
    skipped_files = 0

    for group in GROUPS:

        group_dir = RAW_DIR / group

        files = sorted(group_dir.glob("*.edf"))

        print("\n" + "=" * 65)
        print(f"GROUP: {group.upper()}")
        print(f"EDF files found: {len(files)}")
        print("=" * 65)

        for file_path in files:

            filename = file_path.name
            total_files += 1

            if already_processed(group, filename):

                skipped_files += 1

                print(
                    f"\nAlready completed: "
                    f"{group}/{filename}"
                )

                continue

            process_recording(group, filename)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("FULL PREPROCESSING SUMMARY")
    print("=" * 65)

    if LOG_FILE.exists():

        final_log = pd.read_csv(LOG_FILE)

        print(
            final_log.groupby(
                ["group", "status"]
            ).size().to_string()
        )

        print("\nTotal successful recordings:",
              (final_log["status"] == "SUCCESS").sum())

        print("Total failed recordings:",
              (final_log["status"] == "FAILED").sum())

        print("Total skipped short recordings:",
              (final_log["status"] == "SKIPPED_SHORT").sum())

    print(f"\nFiles encountered: {total_files}")
    print(f"Previously completed/skipped: {skipped_files}")

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Log file: {LOG_FILE}")
    print(f"Settings file: {SETTINGS_FILE}")


if __name__ == "__main__":
    main()
