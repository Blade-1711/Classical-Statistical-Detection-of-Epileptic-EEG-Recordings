"""
validate_epochs.py
------------------
Validate the saved 10-second EEG epoch FIF files without modifying them.

Checks:
1. Every expected recording has a saved epoch file.
2. Saved epoch count agrees with epoch_log.csv.
3. Each epoch has 19 channels and 1,250 samples (10 s at 125 Hz).
4. Sampling frequency is 125 Hz.
5. First and last epochs can be read.
6. All epoch samples are finite (full scan, one epoch at a time).
7. Compare source-recording annotation counts with the saved epoch
   file's event count. This reports annotation counts for reference;
   it does not assume that clinical annotations were copied into Epochs.

Outputs:
    results/epoch_validation.csv
    results/epoch_validation_summary.txt

Run from the project root:
    python scripts\\validate_epochs.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import mne

# Make the project root importable when this script is run from scripts/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import PROJECT_DIR, STAGE_DIRS, REPORT_DIR, GROUPS


# ============================================================
# 1. SETTINGS
# ============================================================

EPOCH_DIR = STAGE_DIRS["epochs"]
SOURCE_DIR = PROJECT_DIR / "derived" / "full_preprocessed"

LOG_FILE = REPORT_DIR / "epoch_log.csv"
VALIDATION_CSV = REPORT_DIR / "epoch_validation.csv"
SUMMARY_FILE = REPORT_DIR / "epoch_validation_summary.txt"

EXPECTED_SFREQ = 125.0
EXPECTED_CHANNELS = 19
EXPECTED_SAMPLES = 1250
EXPECTED_DURATION = 10.0

# True performs a finite-value check over every sample in every epoch.
# It reads one epoch at a time, so it does not load a whole recording.
FULL_FINITE_SCAN = True


# ============================================================
# 2. LOAD THE SEGMENTATION LOG
# ============================================================

if not LOG_FILE.exists():
    raise FileNotFoundError(
        f"Could not find {LOG_FILE}. Run scripts\\epoch.py first."
    )

log_df = pd.read_csv(LOG_FILE)

required_columns = {"file", "group", "status", "n_epochs", "n_saved"}
missing_columns = required_columns - set(log_df.columns)

if missing_columns:
    raise ValueError(
        f"epoch_log.csv is missing required columns: {sorted(missing_columns)}"
    )

successful_log = log_df[log_df["status"] == "SUCCESS"].copy()

if successful_log.empty:
    raise RuntimeError("No successful recordings found in epoch_log.csv.")


# ============================================================
# 3. VALIDATE EACH SAVED EPOCH FILE
# ============================================================

validation_rows = []

for group in GROUPS:

    group_log = successful_log[successful_log["group"] == group]

    print("\n" + "=" * 70)
    print(f"Validating group: {group}")
    print(f"Successful recordings in log: {len(group_log)}")
    print("=" * 70)

    for _, log_row in group_log.iterrows():

        recording_name = str(log_row["file"])
        expected_count = int(log_row["n_saved"])

        epoch_path = EPOCH_DIR / group / f"{recording_name}-epo.fif"
        source_path = SOURCE_DIR / group / f"{recording_name}_preprocessed_raw.fif"

        print(f"\nChecking: {recording_name}")

        row = {
            "file": recording_name,
            "group": group,
            "status": "FAILED",
            "expected_epochs_from_log": expected_count,
            "actual_epochs": np.nan,
            "sampling_rate": np.nan,
            "n_channels": np.nan,
            "n_samples_per_epoch": np.nan,
            "epoch_duration_s": np.nan,
            "first_epoch_readable": False,
            "last_epoch_readable": False,
            "finite_scan_performed": FULL_FINITE_SCAN,
            "nonfinite_epoch_count": np.nan,
            "source_annotation_count": np.nan,
            "event_count_matches_log": False,
            "dimension_check": False,
            "sampling_rate_check": False,
            "count_check": False,
            "finite_check": False,
            "notes": "",
        }

        epochs = None
        source_raw = None

        try:
            if not epoch_path.exists():
                raise FileNotFoundError(f"Missing epoch file: {epoch_path}")

            # Read epochs without preloading the entire recording.
            epochs = mne.read_epochs(
                epoch_path,
                preload=False,
                verbose="ERROR"
            )

            actual_count = len(epochs.events)
            sfreq = float(epochs.info["sfreq"])
            n_channels = len(epochs.ch_names)
            n_times = len(epochs.times)
            epoch_duration = n_times / sfreq

            row["actual_epochs"] = actual_count
            row["sampling_rate"] = sfreq
            row["n_channels"] = n_channels
            row["n_samples_per_epoch"] = n_times
            row["epoch_duration_s"] = epoch_duration

            row["count_check"] = actual_count == expected_count
            row["sampling_rate_check"] = np.isclose(
                sfreq, EXPECTED_SFREQ
            )
            row["dimension_check"] = (
                n_channels == EXPECTED_CHANNELS
                and n_times == EXPECTED_SAMPLES
                and np.isclose(epoch_duration, EXPECTED_DURATION)
            )

            if actual_count == 0:
                raise RuntimeError("Saved epoch file contains zero events.")

            # Read the first epoch.
            first_data = epochs.get_data(
                item=0,
                copy=True,
                verbose="ERROR"
            )
            row["first_epoch_readable"] = (
                first_data.shape == (1, EXPECTED_CHANNELS, EXPECTED_SAMPLES)
            )

            # Read the last epoch.
            last_data = epochs.get_data(
                item=actual_count - 1,
                copy=True,
                verbose="ERROR"
            )
            row["last_epoch_readable"] = (
                last_data.shape == (1, EXPECTED_CHANNELS, EXPECTED_SAMPLES)
            )

            # Full finite-value scan, one epoch at a time.
            nonfinite_count = 0

            if FULL_FINITE_SCAN:
                for epoch_index in range(actual_count):
                    data = epochs.get_data(
                        item=epoch_index,
                        copy=True,
                        verbose="ERROR"
                    )
                    if not np.isfinite(data).all():
                        nonfinite_count += 1

            row["nonfinite_epoch_count"] = nonfinite_count
            row["finite_check"] = (
                nonfinite_count == 0 if FULL_FINITE_SCAN else np.nan
            )

            # Read source annotations for comparison/reporting.
            # This does not assert that annotations are stored in Epochs.
            if source_path.exists():
                source_raw = mne.io.read_raw_fif(
                    source_path,
                    preload=False,
                    verbose="ERROR"
                )
                row["source_annotation_count"] = len(
                    source_raw.annotations
                )
            else:
                row["notes"] = "Source preprocessed FIF not found; annotation count unavailable."

            row["event_count_matches_log"] = row["count_check"]

            checks = [
                row["count_check"],
                row["sampling_rate_check"],
                row["dimension_check"],
                row["first_epoch_readable"],
                row["last_epoch_readable"],
            ]

            if FULL_FINITE_SCAN:
                checks.append(row["finite_check"])

            if all(checks):
                row["status"] = "PASS"
                print(
                    f"PASS: {actual_count} epochs | "
                    f"{n_channels} channels | {n_times} samples"
                )
            else:
                row["status"] = "CHECK"
                failed_checks = [
                    name for name in [
                        "count_check",
                        "sampling_rate_check",
                        "dimension_check",
                        "first_epoch_readable",
                        "last_epoch_readable",
                        "finite_check",
                    ]
                    if row[name] is False
                ]
                row["notes"] = (
                    "Failed checks: " + ", ".join(failed_checks)
                )
                print(f"CHECK REQUIRED: {row['notes']}")

        except Exception as error:
            row["notes"] = str(error)
            print(f"FAILED: {error}")

        finally:
            if source_raw is not None:
                source_raw.close()

        validation_rows.append(row)

        # Release references before moving to the next recording.
        epochs = None


# ============================================================
# 4. SAVE VALIDATION RESULTS
# ============================================================

validation_df = pd.DataFrame(validation_rows)
validation_df.to_csv(VALIDATION_CSV, index=False)

passed = int((validation_df["status"] == "PASS").sum())
checked = int((validation_df["status"] == "CHECK").sum())
failed = int((validation_df["status"] == "FAILED").sum())

summary_lines = [
    "EEG EPOCH VALIDATION SUMMARY",
    "=" * 60,
    f"Validation date/time: {pd.Timestamp.now()}",
    f"Epoch directory: {EPOCH_DIR}",
    f"Successful recordings in segmentation log: {len(successful_log)}",
    f"Files passed: {passed}",
    f"Files requiring checks: {checked}",
    f"Files failed: {failed}",
    "",
    "Expected dimensions:",
    f"  Sampling frequency: {EXPECTED_SFREQ} Hz",
    f"  Channels: {EXPECTED_CHANNELS}",
    f"  Samples per epoch: {EXPECTED_SAMPLES}",
    f"  Duration per epoch: {EXPECTED_DURATION} s",
    "",
]

for group in GROUPS:
    subset = validation_df[validation_df["group"] == group]
    summary_lines.append(
        f"{group}: {int((subset['status'] == 'PASS').sum())} PASS / "
        f"{len(subset)} checked"
    )

summary_lines.extend([
    "",
    "Important annotation note:",
    "The source_annotation_count column reports annotations in the",
    "preprocessed Raw file. It does not prove that those annotations",
    "were transferred into the saved Epochs file. Annotation handling",
    "must be checked separately before annotation-based analyses.",
    "",
    f"Detailed CSV: {VALIDATION_CSV}",
])

SUMMARY_FILE.write_text("\n".join(summary_lines), encoding="utf-8")

print("\n" + "=" * 70)
print("VALIDATION SUMMARY")
print("=" * 70)
print(f"PASS: {passed}")
print(f"CHECK: {checked}")
print(f"FAILED: {failed}")
print(f"\nDetailed results: {VALIDATION_CSV}")
print(f"Summary: {SUMMARY_FILE}")
print("\nValidation completed.")
