"""
Feature-quality audit for the EEG statistical detection project.

Run from the project root:
    python scripts\audit_features.py

Reads:
    derived/epoch_features/<group>/*_features.csv.gz

Writes:
    results/feature_quality_by_feature.csv
    results/feature_quality_by_recording.csv
    results/feature_quality_group_summary.csv
    results/feature_quality_audit_summary.txt

This script does NOT modify or delete extracted feature files.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
# Add the project root directory to Python's import path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    PROJECT_DIR,
    STAGE_DIRS,
    REPORT_DIR,
    GROUPS,
    write_settings,
)

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

FEATURE_DIR = PROJECT_DIR / "derived" / "epoch_features"

EXPECTED_CHANNELS = 19
EXPECTED_EPOCH_DURATION_S = 10.0
EXPECTED_ROWS_PER_EPOCH = EXPECTED_CHANNELS

# Columns that identify each epoch-channel observation.
ID_COLUMNS = {
    "recording_id",
    "group",
    "epoch_index",
    "epoch_start_s",
    "epoch_end_s",
    "channel",
}

# A small numerical tolerance for identifying effectively constant
# features across all observations.
CONSTANT_REL_TOL = 1e-12

# Set True only if you want to print a progress line for every file.
VERBOSE = True


def find_feature_files():
    """Find per-recording feature files under the two group directories."""
    files = []
    for group in GROUPS:
        group_dir = FEATURE_DIR / group
        if not group_dir.exists():
            warnings.warn(f"Missing group directory: {group_dir}")
            continue
        files.extend((group, path) for path in sorted(group_dir.glob("*_features.csv.gz")))
    return files


def numeric_feature_columns(df):
    """Return numeric feature columns, excluding numeric metadata columns."""
    result = []
    for col in df.columns:
        if col in ID_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            result.append(col)
    return result


def safe_percentile(values, q):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.percentile(values, q))


def audit_one_file(group, path):
    """Audit one recording and return feature-level and recording-level rows."""
    recording_id = path.name.replace("_features.csv.gz", "")

    try:
        df = pd.read_csv(path, compression="gzip")
    except Exception as exc:
        return None, {
            "group": group,
            "recording_id": recording_id,
            "file": str(path),
            "status": "READ_FAILED",
            "error": repr(exc),
        }

    required_metadata = {"epoch_index", "channel"}
    missing_metadata = sorted(required_metadata - set(df.columns))

    features = numeric_feature_columns(df)
    if not features:
        return None, {
            "group": group,
            "recording_id": recording_id,
            "file": str(path),
            "status": "NO_NUMERIC_FEATURES",
            "error": "",
            "n_rows": len(df),
        }

    # Recording-level structural checks.
    n_rows = len(df)
    n_epochs = int(df["epoch_index"].nunique()) if "epoch_index" in df else np.nan
    n_channels = int(df["channel"].nunique()) if "channel" in df else np.nan

    duplicate_epoch_channel_rows = np.nan
    if {"epoch_index", "channel"}.issubset(df.columns):
        duplicate_epoch_channel_rows = int(
            df.duplicated(subset=["epoch_index", "channel"]).sum()
        )

    expected_rows = (
        int(n_epochs * EXPECTED_ROWS_PER_EPOCH)
        if np.isfinite(n_epochs)
        else np.nan
    )

    structural_issues = []
    if missing_metadata:
        structural_issues.append("missing_metadata:" + ",".join(missing_metadata))
    if np.isfinite(n_epochs) and n_rows != expected_rows:
        structural_issues.append("row_count_not_epochs_x_19")
    if np.isfinite(n_channels) and n_channels != EXPECTED_CHANNELS:
        structural_issues.append(f"channel_count_{n_channels}_not_19")
    if np.isfinite(duplicate_epoch_channel_rows) and duplicate_epoch_channel_rows > 0:
        structural_issues.append("duplicate_epoch_channel_rows")

    recording_row = {
        "group": group,
        "recording_id": recording_id,
        "file": str(path),
        "status": "CHECK" if structural_issues else "PASS",
        "n_rows": n_rows,
        "n_epochs": n_epochs,
        "n_channels": n_channels,
        "expected_rows": expected_rows,
        "duplicate_epoch_channel_rows": duplicate_epoch_channel_rows,
        "n_features": len(features),
        "structural_issues": ";".join(structural_issues),
        "error": "",
    }

    # Per-feature quality checks.
    feature_rows = []
    for feature in features:
        values = pd.to_numeric(df[feature], errors="coerce").to_numpy(dtype=float)

        finite_mask = np.isfinite(values)
        finite_values = values[finite_mask]
        n_total = int(values.size)
        n_nan = int(np.isnan(values).sum())
        n_posinf = int(np.isposinf(values).sum())
        n_neginf = int(np.isneginf(values).sum())
        n_finite = int(finite_mask.sum())

        if n_finite:
            minimum = float(np.min(finite_values))
            maximum = float(np.max(finite_values))
            mean = float(np.mean(finite_values))
            std = float(np.std(finite_values, ddof=1)) if n_finite > 1 else 0.0
            median = float(np.median(finite_values))
            q01 = safe_percentile(finite_values, 1)
            q05 = safe_percentile(finite_values, 5)
            q95 = safe_percentile(finite_values, 95)
            q99 = safe_percentile(finite_values, 99)
            scale = max(1.0, abs(mean), abs(minimum), abs(maximum))
            effectively_constant = bool((maximum - minimum) <= CONSTANT_REL_TOL * scale)
        else:
            minimum = maximum = mean = std = median = np.nan
            q01 = q05 = q95 = q99 = np.nan
            effectively_constant = True

        feature_rows.append({
            "group": group,
            "recording_id": recording_id,
            "feature": feature,
            "n_total": n_total,
            "n_finite": n_finite,
            "n_nan": n_nan,
            "n_posinf": n_posinf,
            "n_neginf": n_neginf,
            "finite_percent": (100.0 * n_finite / n_total) if n_total else np.nan,
            "minimum": minimum,
            "q01": q01,
            "q05": q05,
            "median": median,
            "mean": mean,
            "std": std,
            "q95": q95,
            "q99": q99,
            "maximum": maximum,
            "effectively_constant": effectively_constant,
        })

    if VERBOSE:
        print(
            f"[{recording_row['status']}] {group}/{recording_id}: "
            f"{n_epochs} epochs, {n_channels} channels, "
            f"{len(features)} numeric features"
        )

    return feature_rows, recording_row


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    files = find_feature_files()
    if not files:
        raise FileNotFoundError(
            f"No *_features.csv.gz files found under {FEATURE_DIR}. "
            "Check FEATURE_DIR and run this script from the project setup."
        )

    all_feature_rows = []
    recording_rows = []
    failed_files = []

    print("=" * 72)
    print("EEG FEATURE-QUALITY AUDIT")
    print("=" * 72)
    print(f"Feature directory: {FEATURE_DIR}")
    print(f"Feature files found: {len(files)}")
    print()

    for group, path in files:
        feature_rows, recording_row = audit_one_file(group, path)
        recording_rows.append(recording_row)

        if feature_rows is not None:
            all_feature_rows.extend(feature_rows)

        if recording_row["status"] in {"READ_FAILED", "NO_NUMERIC_FEATURES"}:
            failed_files.append(recording_row)

    feature_detail = pd.DataFrame(all_feature_rows)
    recording_detail = pd.DataFrame(recording_rows)

    if feature_detail.empty:
        raise RuntimeError("No feature data could be audited.")

    # Aggregate feature quality by group and feature.
    group_summary_rows = []
    for (group, feature), subset in feature_detail.groupby(["group", "feature"]):
        total = int(subset["n_total"].sum())
        finite = int(subset["n_finite"].sum())
        nan_count = int(subset["n_nan"].sum())
        posinf_count = int(subset["n_posinf"].sum())
        neginf_count = int(subset["n_neginf"].sum())

        # These are pooled descriptive statistics over finite epoch-channel rows.
        # They are useful for audit, not inferential patient-level testing.
        finite_min = subset["minimum"].min()
        finite_max = subset["maximum"].max()

        group_summary_rows.append({
            "group": group,
            "feature": feature,
            "recordings_with_feature": int(subset["recording_id"].nunique()),
            "total_values": total,
            "finite_values": finite,
            "nan_values": nan_count,
            "positive_infinity_values": posinf_count,
            "negative_infinity_values": neginf_count,
            "finite_percent": (100.0 * finite / total) if total else np.nan,
            "recordings_constant": int(subset["effectively_constant"].sum()),
            "pooled_minimum": finite_min,
            "pooled_maximum": finite_max,
        })

    group_summary = pd.DataFrame(group_summary_rows)

    # Overall summary counts.
    n_files = len(files)
    n_pass = int((recording_detail["status"] == "PASS").sum())
    n_check = int((recording_detail["status"] == "CHECK").sum())
    n_read_failed = int((recording_detail["status"] == "READ_FAILED").sum())
    n_no_features = int((recording_detail["status"] == "NO_NUMERIC_FEATURES").sum())

    total_nan = int(feature_detail["n_nan"].sum())
    total_posinf = int(feature_detail["n_posinf"].sum())
    total_neginf = int(feature_detail["n_neginf"].sum())
    total_values = int(feature_detail["n_total"].sum())
    total_finite = int(feature_detail["n_finite"].sum())

    # Save reports.
    feature_detail.to_csv(REPORT_DIR / "feature_quality_by_recording_feature.csv", index=False)
    recording_detail.to_csv(REPORT_DIR / "feature_quality_by_recording.csv", index=False)
    group_summary.to_csv(REPORT_DIR / "feature_quality_group_summary.csv", index=False)

    # Write a compact human-readable summary.
    summary_path = REPORT_DIR / "feature_quality_audit_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("EEG FEATURE-QUALITY AUDIT SUMMARY\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Feature files found: {n_files}\n")
        f.write(f"Recordings PASS: {n_pass}\n")
        f.write(f"Recordings CHECK: {n_check}\n")
        f.write(f"Files failed to read: {n_read_failed}\n")
        f.write(f"Files with no numeric features: {n_no_features}\n\n")

        f.write("NUMERICAL VALIDITY\n")
        f.write("-" * 72 + "\n")
        f.write(f"Total feature values: {total_values:,}\n")
        f.write(f"Finite feature values: {total_finite:,}\n")
        f.write(f"NaN values: {total_nan:,}\n")
        f.write(f"+Infinity values: {total_posinf:,}\n")
        f.write(f"-Infinity values: {total_neginf:,}\n")
        f.write(
            f"Finite percentage: "
            f"{(100.0 * total_finite / total_values) if total_values else np.nan:.6f}%\n\n"
        )

        f.write("RECORDING STRUCTURE\n")
        f.write("-" * 72 + "\n")
        if "structural_issues" in recording_detail:
            checks = recording_detail[recording_detail["status"] != "PASS"]
            if checks.empty:
                f.write("No structural issues detected.\n\n")
            else:
                for _, row in checks.iterrows():
                    f.write(
                        f"{row['group']}/{row['recording_id']}: "
                        f"{row.get('structural_issues', row['status'])}\n"
                    )
                f.write("\n")

        f.write("GROUP-LEVEL FEATURE AUDIT\n")
        f.write("-" * 72 + "\n")
        if not group_summary.empty:
            for group in GROUPS:
                g = group_summary[group_summary["group"] == group]
                if g.empty:
                    continue
                f.write(f"\n[{group}]\n")
                for _, row in g.iterrows():
                    f.write(
                        f"{row['feature']}: finite={row['finite_percent']:.4f}%, "
                        f"NaN={int(row['nan_values'])}, "
                        f"+Inf={int(row['positive_infinity_values'])}, "
                        f"-Inf={int(row['negative_infinity_values'])}, "
                        f"constant recordings={int(row['recordings_constant'])}\n"
                    )

        f.write("\nIMPORTANT INTERPRETATION NOTE\n")
        f.write("-" * 72 + "\n")
        f.write(
            "Pooled feature statistics combine epoch-channel observations. "
            "They are intended for data-quality inspection only. Epochs from "
            "the same recording/patient are not independent, and longer "
            "recordings contribute more rows. Do not use pooled rows as "
            "independent samples for final statistical inference or detector "
            "validation. Later analysis must aggregate or model at recording/"
            "patient level and use patient-separated validation.\n"
        )

    print()
    print("=" * 72)
    print("AUDIT COMPLETE")
    print("=" * 72)
    print(f"Recordings: PASS={n_pass}, CHECK={n_check}, "
          f"READ_FAILED={n_read_failed}, NO_FEATURES={n_no_features}")
    print(f"Feature values: {total_values:,}")
    print(f"Finite: {total_finite:,} ({100.0 * total_finite / total_values:.4f}%)"
          if total_values else "Finite: 0")
    print(f"NaN={total_nan:,}, +Inf={total_posinf:,}, -Inf={total_neginf:,}")
    print("\nReports saved in:")
    print(REPORT_DIR)
    print(" - feature_quality_audit_summary.txt")
    print(" - feature_quality_by_recording.csv")
    print(" - feature_quality_by_recording_feature.csv")
    print(" - feature_quality_group_summary.csv")


if __name__ == "__main__":
    main()
