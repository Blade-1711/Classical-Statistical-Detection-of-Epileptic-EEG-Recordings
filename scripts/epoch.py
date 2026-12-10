"""
epoch.py
--------
Segment full-length preprocessed EEG recordings into non-overlapping
10-second epochs.

All epochs are preserved initially. Quality metrics are calculated
to flag suspicious epochs, not to automatically discard potentially
meaningful physiological or epileptic activity.
"""

import os
import glob

import numpy as np
import pandas as pd
import mne

# Add the project root directory to Python's import path
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    PROJECT_DIR,
    STAGE_DIRS,
    REPORT_DIR,
    GROUPS,
    write_settings,
)


# ============================================================
# 1. SETTINGS
# ============================================================

EPOCH_LEN = 10.0
MIN_KEEP = 20

# Quality-control thresholds. These are flags only.
K_HIGH = 5.0
FLAT_UV = 1.0

IN_DIR = PROJECT_DIR / "derived" / "full_preprocessed"
OUT_DIR = STAGE_DIRS["epochs"]

os.makedirs(REPORT_DIR, exist_ok=True)

write_settings(
    "epochs",
    {
        "step": "10-second fixed-length segmentation",
        "source": str(IN_DIR),
        "output": str(OUT_DIR),
        "epoch_length_s": EPOCH_LEN,
        "overlap_s": 0,
        "high_amplitude_rule": (
            f"Flag if maximum channel PTP > "
            f"{K_HIGH} x median epoch maximum PTP"
        ),
        "flat_rule_uV": (
            f"Flag individual channels with PTP < {FLAT_UV} uV"
        ),
        "automatic_epoch_rejection": False,
        "clinical_annotations_preserved": True,
    },
)


# ============================================================
# 2. PROCESS RECORDINGS
# ============================================================

recording_log = []
epoch_quality_log = []

for group in GROUPS:

    input_folder = os.path.join(IN_DIR, group)
    output_folder = os.path.join(OUT_DIR, group)
    os.makedirs(output_folder, exist_ok=True)

    files = sorted(
        glob.glob(os.path.join(input_folder, "*_raw.fif"))
    )

    print(f"\n{'=' * 65}")
    print(f"Processing group: {group}")
    print(f"Number of recordings: {len(files)}")
    print(f"{'=' * 65}")

    for filepath in files:

        filename = os.path.basename(filepath)
        recording_name = filename.replace("_raw.fif", "")
        output_file = os.path.join(
            output_folder,
            recording_name + "-epo.fif"
        )

        print(f"\nProcessing: {recording_name}")

        raw = None

        try:

            # ------------------------------------------------
            # 2.1 Load preprocessed recording
            # ------------------------------------------------

            raw = mne.io.read_raw_fif(
                filepath,
                preload=False,
                verbose="ERROR"
            )

            sfreq = float(raw.info["sfreq"])
            duration = float(raw.n_times / sfreq)
            n_channels = len(raw.ch_names)

            if not np.isclose(sfreq, 125.0):
                raise ValueError(
                    f"Expected 125 Hz, found {sfreq} Hz"
                )

            # ------------------------------------------------
            # 2.2 Calculate complete 10-second segments
            # ------------------------------------------------

            samples_per_epoch = int(round(EPOCH_LEN * sfreq))
            n_samples = raw.n_times

            expected_n_epochs = n_samples // samples_per_epoch
            used_samples = expected_n_epochs * samples_per_epoch

            discarded_samples = n_samples - used_samples
            discarded_tail_s = discarded_samples / sfreq

            if expected_n_epochs == 0:

                print(
                    f"SKIPPED: recording shorter than "
                    f"{EPOCH_LEN} seconds"
                )

                recording_log.append({
                    "file": recording_name,
                    "group": group,
                    "status": "SKIPPED_TOO_SHORT",
                    "sampling_rate": sfreq,
                    "duration_s": duration,
                    "n_channels": n_channels,
                    "n_epochs": 0,
                    "n_saved": 0,
                    "n_flagged_high": 0,
                    "n_flagged_flat": 0,
                    "n_flagged_any": 0,
                    "discarded_tail_s": duration,
                    "flag": "NO COMPLETE EPOCH",
                })
                continue

            # ------------------------------------------------
            # 2.3 Create non-overlapping fixed-length epochs
            # ------------------------------------------------

            events = mne.make_fixed_length_events(
                raw,
                id=1,
                start=0.0,
                stop=used_samples / sfreq,
                duration=EPOCH_LEN,
                first_samp=True,
            )

            epochs = mne.Epochs(
                raw,
                events,
                event_id={"EEG_epoch": 1},
                tmin=0.0,
                tmax=(samples_per_epoch - 1) / sfreq,
                baseline=None,
                preload=False,
                reject_by_annotation=False,
                verbose="ERROR",
            )

            # Resolve lazy epoch selection before counting/saving.
            # No reject/flat thresholds are passed, and annotation
            # rejection is disabled, so QC flags below do not remove
            # potentially meaningful physiological activity.
            epochs.drop_bad()

            # Count retained epoch events; avoid len(epochs).
            n_epochs = len(epochs.events)

            if n_epochs == 0:
                raise RuntimeError(
                    "No epochs remained after MNE epoch selection."
                )

            print(f"Complete epochs created: {n_epochs}")

            # ------------------------------------------------
            # 2.4 Calculate quality metrics one epoch at a time
            # ------------------------------------------------

            epoch_max_ptp = []
            epoch_flat_channels = []
            epoch_start_times = []

            for epoch_index in range(n_epochs):

                epoch_data = epochs.get_data(
                    item=epoch_index,
                    copy=True,
                    verbose="ERROR"
                )[0]

                # Convert volts to microvolts.
                epoch_data_uv = epoch_data * 1e6

                # Peak-to-peak amplitude for each channel.
                channel_ptp = (
                    np.max(epoch_data_uv, axis=1)
                    - np.min(epoch_data_uv, axis=1)
                )

                max_ptp = float(np.max(channel_ptp))

                flat_channels = [
                    raw.ch_names[i]
                    for i, value in enumerate(channel_ptp)
                    if value < FLAT_UV
                ]

                start_time = epoch_index * EPOCH_LEN

                epoch_max_ptp.append(max_ptp)
                epoch_flat_channels.append(flat_channels)
                epoch_start_times.append(start_time)

            epoch_max_ptp = np.asarray(epoch_max_ptp)

            # ------------------------------------------------
            # 2.5 Flag suspicious epochs (do not discard)
            # ------------------------------------------------

            median_ptp = float(np.median(epoch_max_ptp))

            if median_ptp > 0:
                high_threshold = K_HIGH * median_ptp
            else:
                high_threshold = np.inf

            high_flags = epoch_max_ptp > high_threshold

            flat_flags = np.array([
                len(channels) > 0
                for channels in epoch_flat_channels
            ])

            any_flags = high_flags | flat_flags

            # ------------------------------------------------
            # 2.6 Save epoch-level quality information
            # ------------------------------------------------

            for i in range(n_epochs):

                epoch_quality_log.append({
                    "file": recording_name,
                    "group": group,
                    "epoch_index": i,
                    "start_time_s": round(epoch_start_times[i], 3),
                    "end_time_s": round(
                        epoch_start_times[i] + EPOCH_LEN, 3
                    ),
                    "max_channel_ptp_uV": round(epoch_max_ptp[i], 3),
                    "high_amplitude_flag": bool(high_flags[i]),
                    "flat_channel_flag": bool(flat_flags[i]),
                    "flat_channels": ",".join(epoch_flat_channels[i]),
                    "quality_flag": bool(any_flags[i]),
                })

            # ------------------------------------------------
            # 2.7 Save ALL epochs
            # ------------------------------------------------

            epochs.save(
                output_file,
                overwrite=True,
                verbose="ERROR"
            )

            # ------------------------------------------------
            # 2.8 Recording-level summary
            # ------------------------------------------------

            n_high = int(np.sum(high_flags))
            n_flat = int(np.sum(flat_flags))
            n_any = int(np.sum(any_flags))

            recording_flag = (
                "FEW EPOCHS" if n_epochs < MIN_KEEP else ""
            )

            recording_log.append({
                "file": recording_name,
                "group": group,
                "status": "SUCCESS",
                "sampling_rate": sfreq,
                "duration_s": round(duration, 3),
                "n_channels": n_channels,
                "n_epochs": n_epochs,
                "n_saved": n_epochs,
                "n_flagged_high": n_high,
                "n_flagged_flat": n_flat,
                "n_flagged_any": n_any,
                "pct_flagged": round(100 * n_any / n_epochs, 2),
                "median_epoch_ptp_uV": round(median_ptp, 3),
                "high_threshold_uV": round(high_threshold, 3),
                "discarded_tail_s": round(discarded_tail_s, 3),
                "flag": recording_flag,
            })

            print(
                f"SUCCESS: {n_epochs} epochs saved | "
                f"High amplitude flags: {n_high} | "
                f"Flat channel flags: {n_flat} | "
                f"Tail discarded: {discarded_tail_s:.2f}s"
            )

        except Exception as error:

            print(f"ERROR processing {recording_name}: {error}")

            recording_log.append({
                "file": recording_name,
                "group": group,
                "status": "FAILED",
                "sampling_rate": np.nan,
                "duration_s": np.nan,
                "n_channels": np.nan,
                "n_epochs": 0,
                "n_saved": 0,
                "n_flagged_high": 0,
                "n_flagged_flat": 0,
                "n_flagged_any": 0,
                "pct_flagged": np.nan,
                "median_epoch_ptp_uV": np.nan,
                "high_threshold_uV": np.nan,
                "discarded_tail_s": np.nan,
                "flag": str(error),
            })

        finally:
            if raw is not None:
                raw.close()


# ============================================================
# 3. SAVE LOG FILES
# ============================================================

recording_df = pd.DataFrame(recording_log)
quality_df = pd.DataFrame(epoch_quality_log)

recording_log_path = os.path.join(
    REPORT_DIR,
    "epoch_log.csv"
)

quality_log_path = os.path.join(
    REPORT_DIR,
    "epoch_quality.csv"
)

recording_df.to_csv(recording_log_path, index=False)
quality_df.to_csv(quality_log_path, index=False)


# ============================================================
# 4. PRINT SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("SEGMENTATION SUMMARY")
print("=" * 65)

if not recording_df.empty:

    print("\nRecording status:")
    print(
        recording_df.groupby(
            ["group", "status"]
        ).size()
    )

    successful = recording_df[
        recording_df["status"] == "SUCCESS"
    ]

    if not successful.empty:

        print("\nEpoch count per group:")
        print(
            successful.groupby("group")["n_epochs"].sum()
        )

        print("\nMean percentage of flagged epochs:")
        print(
            successful.groupby("group")["pct_flagged"].mean()
        )

    flagged = recording_df[
        recording_df["flag"] != ""
    ]

    if not flagged.empty:

        print("\nRecordings requiring attention:")
        print(
            flagged[
                ["file", "group", "n_epochs", "flag"]
            ].to_string(index=False)
        )

print("\nSaved files:")
print(recording_log_path)
print(quality_log_path)

print("\nSEGMENTATION COMPLETED.")
